#!/usr/bin/env python3
"""Motion-triggered frame capture for the Raspberry Pi.

Watches the USB camera at a low frame rate and saves the frames of every
"event": a stretch of time in which the watched region differs from its idle
background (a cat at the bowl, a hand, a light switching on). The trigger is
deliberately loose; deciding what an event shows is the judge's job, not this
script's.

Needs only the Python standard library, Pillow and GStreamer, all of which are
already on the Pi. GStreamer grabs frames into a RAM disk; this script reads
them from there.

Output layout under --out:

    events/2026-12-07/193015/f_0000.jpg ...   frames at --fps
    events/2026-12-07/193015/event.json       times, scores, settings
    heartbeat/2026-12-07/193000.jpg           one frame every --heartbeat-min
    capture.log

An event directory is named "<time>.open" while it is being written and renamed
when it closes, so a sync can skip "*.open".

An event ends in one of three ways (event.json "closed_by"):

    quiet       the scene went back to its background
    static      the scene changed and then stopped moving: a light switched, the
                camera was nudged, or the background had taken in a cat that
                has now left. The still frames are dropped and what is in view
                becomes the new background.
    max_length  the hard cap, for a scene that keeps moving
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import shutil
import signal
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Iterator

from PIL import Image, ImageChops, ImageFilter, ImageStat

log = logging.getLogger("capture")


@dataclass
class Settings:
    # Region to watch, as fractions of the frame: left, top, right, bottom.
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    fps: float = 2.0
    # A pixel counts as changed when it differs from the background by more
    # than this many grey levels (0-255).
    pixel_delta: int = 25
    # An event starts when at least this fraction of the region has changed
    # for start_frames frames in a row...
    start_frac: float = 0.015
    start_frames: int = 2
    # ...and ends once the changed fraction has stayed below end_frac for
    # hold_s seconds.
    end_frac: float = 0.008
    hold_s: float = 4.0
    # Hard cap. Reaching it also resets the background, so a permanent change
    # (bowl moved, lamp left on) cannot keep one event open forever.
    max_s: float = 120.0
    # Stillness, measured between one frame and the next. A frame is still when
    # less than static_frac of the region differs from the frame before it by
    # more than static_delta grey levels. In the first week of recordings a
    # drinking cat was never still for more than 3.5 s by this measure, a cat
    # resting in view was still for 16 s, and a scene with nobody in it was
    # still throughout.
    static_delta: int = 12
    static_frac: float = 0.002
    # Once the scene has been still for static_keep_s, only one frame every
    # static_every_s is saved...
    static_keep_s: float = 2.0
    static_every_s: float = 5.0
    # ...and after static_s of stillness the event ends and the background is
    # reset to what is in view. 0 turns this off.
    static_s: float = 30.0
    # Frames from just before the trigger that are kept with the event.
    pre_roll: int = 4
    # How fast the idle background follows slow changes such as daylight.
    bg_alpha: float = 0.05
    heartbeat_min: float = 10.0
    min_free_gb: float = 2.0


class MotionDetector:
    """Scores a frame by how much of the watched region differs from the
    idle background."""

    SIZE = (160, 120)

    def __init__(self, s: Settings):
        self.s = s
        self.bg: Image.Image | None = None
        self.prev: Image.Image | None = None

    def prepare(self, frame: Image.Image) -> Image.Image:
        w, h = frame.size
        x0, y0, x1, y1 = self.s.roi
        box = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
        grey = frame.crop(box).convert("L").resize(self.SIZE, Image.BILINEAR)
        return grey.filter(ImageFilter.GaussianBlur(1))

    def _changed(self, grey: Image.Image, ref: Image.Image, delta: int) -> float:
        """Fraction of the region where `grey` differs from `ref` by more than
        `delta` grey levels."""
        # The webcam's auto-exposure shifts the whole frame up or down; remove
        # that shift so it is not counted as change.
        shift = ImageStat.Stat(ref).mean[0] - ImageStat.Stat(grey).mean[0]
        lut = [min(255, max(0, round(v + shift))) for v in range(256)]
        diff = ImageChops.difference(grey.point(lut), ref)
        return sum(diff.histogram()[delta + 1:]) / (self.SIZE[0] * self.SIZE[1])

    def score(self, grey: Image.Image) -> float:
        """How much of the region differs from the idle background."""
        if self.bg is None:
            self.bg = grey
            return 0.0
        return self._changed(grey, self.bg, self.s.pixel_delta)

    def motion(self, grey: Image.Image) -> float:
        """How much of the region differs from the frame before this one."""
        prev, self.prev = self.prev, grey
        return 0.0 if prev is None else self._changed(grey, prev, self.s.static_delta)

    def absorb(self, grey: Image.Image) -> None:
        self.bg = Image.blend(self.bg, grey, self.s.bg_alpha)

    def reset(self, grey: Image.Image) -> None:
        self.bg = grey


class EventRecorder:
    """Turns a stream of (frame file, timestamp) into saved events."""

    def __init__(self, s: Settings, out: Path):
        self.s = s
        self.out = out
        self.det = MotionDetector(s)
        self.pre: deque[tuple[Path, float, float]] = deque(maxlen=s.pre_roll)
        self.over = 0
        self.dir: Path | None = None
        self.frames: list[dict] = []
        self.start_ts = 0.0
        self.last_active = 0.0
        self.still_since: float | None = None  # time of the first frame of the still run
        self.still_from = 0                    # frames saved before that run began
        self.last_saved = 0.0
        self.next_heartbeat = 0.0
        self.disk_warned = False

    def feed(self, path: Path, ts: float) -> None:
        try:
            with Image.open(path) as im:
                grey = self.det.prepare(im)
        except (OSError, SyntaxError) as e:
            log.warning("unreadable frame %s: %s", path.name, e)
            return
        score = self.det.score(grey)
        motion = self.det.motion(grey)
        self._heartbeat(path, ts)

        if self.dir is None:
            if score >= self.s.start_frac:
                self.over += 1
            else:
                self.over = 0
                self.det.absorb(grey)
            if self.over >= self.s.start_frames and self._open(ts):
                for p, t, sc in self.pre:
                    self._save(p, t, sc)
                self.pre.clear()
                self._save(path, ts, score)
            else:
                self.pre.append((path, ts, score))
            return

        if motion >= self.s.static_frac:
            self.still_since = None
        elif self.still_since is None:
            self.still_since, self.still_from = ts, len(self.frames)
        still_for = ts - self.still_since if self.still_since is not None else 0.0
        # A still scene repeats the same picture, so most of it is not saved.
        if still_for <= self.s.static_keep_s or ts - self.last_saved >= self.s.static_every_s:
            self._save(path, ts, score)
        if score >= self.s.end_frac:
            self.last_active = ts
        if ts - self.last_active >= self.s.hold_s:
            self.close(ts, "quiet")
        elif self.s.static_s > 0 and still_for >= self.s.static_s:
            # Nothing has moved for a long time, yet the scene is not the
            # background: the scene itself changed. Keep the event up to the
            # moment it went still and take what is in view as the background.
            self._drop_still_frames()
            self.det.reset(grey)
            self.close(self.last_saved, "static")
        elif ts - self.start_ts >= self.s.max_s:
            self.det.reset(grey)
            self.close(ts, "max_length")

    def _open(self, ts: float) -> bool:
        free_gb = shutil.disk_usage(self.out).free / 1e9
        if free_gb < self.s.min_free_gb:
            if not self.disk_warned:
                log.error("only %.1f GB free; not saving events", free_gb)
                self.disk_warned = True
            self.over = 0
            return False
        self.disk_warned = False
        t = datetime.fromtimestamp(ts)
        day = self.out / "events" / t.strftime("%Y-%m-%d")
        self.dir = day / (t.strftime("%H%M%S") + ".open")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames = []
        self.start_ts = self.last_active = ts
        self.still_since = None
        self.over = 0
        log.info("event start %s", self.dir.name)
        return True

    def _save(self, path: Path, ts: float, score: float) -> None:
        name = f"f_{len(self.frames):04d}.jpg"
        try:
            shutil.copyfile(path, self.dir / name)
        except FileNotFoundError:
            return  # the RAM disk already dropped this pre-roll frame
        self.frames.append({"file": name, "time": _iso(ts), "score": round(score, 4)})
        self.last_saved = ts

    def _drop_still_frames(self) -> None:
        """Removes the frames saved during the still run that ends the event,
        apart from its first static_keep_s."""
        keep = self.still_from + int(self.s.static_keep_s * self.s.fps) + 1
        for f in self.frames[keep:]:
            (self.dir / f["file"]).unlink(missing_ok=True)
        del self.frames[keep:]
        if self.frames:
            self.last_saved = datetime.fromisoformat(self.frames[-1]["time"]).timestamp()

    def close(self, ts: float, reason: str) -> None:
        if self.dir is None:
            return
        meta = {
            "start": self.frames[0]["time"] if self.frames else _iso(self.start_ts),
            "end": _iso(ts),
            "trigger": _iso(self.start_ts),
            "closed_by": reason,
            "peak_score": max((f["score"] for f in self.frames), default=0.0),
            "settings": asdict(self.s),
            "frames": self.frames,
        }
        (self.dir / "event.json").write_text(json.dumps(meta, indent=1))
        final = self.dir.with_suffix("")
        self.dir.rename(final)
        log.info("event end %s: %d frames, %.0f s, %s", final.name, len(self.frames),
                 ts - self.start_ts, reason)
        self.dir = None
        self.frames = []

    def _heartbeat(self, path: Path, ts: float) -> None:
        if self.s.heartbeat_min <= 0 or ts < self.next_heartbeat:
            return
        self.next_heartbeat = ts + self.s.heartbeat_min * 60
        t = datetime.fromtimestamp(ts)
        dest = self.out / "heartbeat" / t.strftime("%Y-%m-%d") / (t.strftime("%H%M%S") + ".jpg")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(path, dest)
        except FileNotFoundError:
            pass


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="milliseconds")


class CameraSource:
    """Runs GStreamer, which writes numbered JPEGs into a RAM disk, and yields
    each frame once it is complete."""

    KEEP = 40  # frames GStreamer keeps on the RAM disk
    STALL_S = 15.0
    # The webcam needs a few seconds to settle its exposure after it starts.
    # Frames from that time must not become the idle background.
    WARMUP_S = 5.0

    def __init__(self, device: str, width: int, height: int, fps: float, quality: int,
                 tmp: Path):
        rate = Fraction(fps).limit_denominator(10)
        self.tmp = tmp
        self.cmd = [
            "gst-launch-1.0", "-q",
            "v4l2src", f"device={device}", "!",
            "videorate", "!",
            f"video/x-raw,width={width},height={height},"
            f"framerate={rate.numerator}/{rate.denominator}", "!",
            "videoconvert", "!",
            "jpegenc", f"quality={quality}", "!",
            "multifilesink", f"location={tmp}/f_%08d.jpg", f"max-files={self.KEEP}",
        ]
        self.proc: subprocess.Popen | None = None
        self.running = True

    def _path(self, n: int) -> Path:
        return self.tmp / f"f_{n:08d}.jpg"

    def _start(self) -> None:
        self.stop_camera()
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.tmp.mkdir(parents=True)
        log.info("starting camera: %s", " ".join(self.cmd))
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, text=True)
        self.ready_at = time.monotonic() + self.WARMUP_S

    def stop_camera(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def frames(self) -> Iterator[tuple[Path, float]]:
        self._start()
        n, last_frame = 0, time.monotonic()
        while self.running:
            if self.proc.poll() is not None:
                log.error("camera process exited (%s): %s", self.proc.returncode,
                          (self.proc.stderr.read() or "").strip()[-500:])
                time.sleep(5)
                self._start()
                n, last_frame = 0, time.monotonic()
                continue
            # Frame n is fully written once frame n+1 has been started.
            if not self._path(n + 1).exists():
                if time.monotonic() - last_frame > self.STALL_S:
                    log.error("no frames for %.0f s; restarting camera", self.STALL_S)
                    self._start()
                    n, last_frame = 0, time.monotonic()
                time.sleep(0.05)
                continue
            try:
                ts = self._path(n).stat().st_mtime
            except FileNotFoundError:
                # We fell behind and GStreamer deleted the frame: skip ahead.
                newest = max((int(p.stem[2:]) for p in self.tmp.glob("f_*.jpg")), default=0)
                n = max(newest - 1, 0)
                continue
            last_frame = time.monotonic()
            if last_frame >= self.ready_at:
                yield self._path(n), ts
            n += 1
        self.stop_camera()
        shutil.rmtree(self.tmp, ignore_errors=True)


def replay(frames_dir: Path, fps: float) -> Iterator[tuple[Path, float]]:
    """Feeds saved frames through the recorder, for testing without a camera."""
    t0 = time.time()
    for i, p in enumerate(sorted(frames_dir.glob("*.jpg"))):
        yield p, t0 + i / fps


def parse_roi(text: str) -> tuple[float, float, float, float]:
    vals = tuple(float(v) for v in text.split(","))
    if len(vals) != 4 or not (0 <= vals[0] < vals[2] <= 1 and 0 <= vals[1] < vals[3] <= 1):
        raise argparse.ArgumentTypeError("roi must be left,top,right,bottom as fractions, "
                                         "e.g. 0.2,0.1,0.9,0.8")
    return vals


def main() -> None:
    d = Settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path.home() / "polo-data")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--quality", type=int, default=85, help="JPEG quality")
    ap.add_argument("--tmp", type=Path, default=Path("/dev/shm/polo-frames"))
    ap.add_argument("--replay", type=Path, help="read frames from this folder instead of the camera")
    ap.add_argument("--roi", type=parse_roi, default=d.roi)
    ap.add_argument("--fps", type=float, default=d.fps)
    ap.add_argument("--pixel-delta", type=int, default=d.pixel_delta)
    ap.add_argument("--start-frac", type=float, default=d.start_frac)
    ap.add_argument("--start-frames", type=int, default=d.start_frames)
    ap.add_argument("--end-frac", type=float, default=d.end_frac)
    ap.add_argument("--hold-s", type=float, default=d.hold_s)
    ap.add_argument("--max-s", type=float, default=d.max_s)
    ap.add_argument("--static-s", type=float, default=d.static_s,
                    help="end an event after this many seconds without movement; 0 turns it off")
    ap.add_argument("--static-frac", type=float, default=d.static_frac)
    ap.add_argument("--static-delta", type=int, default=d.static_delta)
    ap.add_argument("--pre-roll", type=int, default=d.pre_roll)
    ap.add_argument("--bg-alpha", type=float, default=d.bg_alpha)
    ap.add_argument("--heartbeat-min", type=float, default=d.heartbeat_min,
                    help="save one frame this often; 0 turns it off")
    ap.add_argument("--min-free-gb", type=float, default=d.min_free_gb)
    a = ap.parse_args()

    s = Settings(roi=a.roi, fps=a.fps, pixel_delta=a.pixel_delta, start_frac=a.start_frac,
                 start_frames=a.start_frames, end_frac=a.end_frac, hold_s=a.hold_s,
                 max_s=a.max_s, static_s=a.static_s, static_frac=a.static_frac,
                 static_delta=a.static_delta, pre_roll=a.pre_roll, bg_alpha=a.bg_alpha,
                 heartbeat_min=a.heartbeat_min, min_free_gb=a.min_free_gb)

    a.out.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(),
              logging.handlers.RotatingFileHandler(a.out / "capture.log", maxBytes=2_000_000,
                                                   backupCount=3)):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)

    rec = EventRecorder(s, a.out)
    if a.replay:
        source, frames = None, replay(a.replay, s.fps)
    else:
        source = CameraSource(a.device, a.width, a.height, s.fps, a.quality, a.tmp)
        frames = source.frames()

        def stop(signum, _frame):
            log.info("signal %s: stopping", signum)
            source.running = False

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

    log.info("watching, saving to %s, settings %s", a.out, asdict(s))
    ts = time.time()
    try:
        for path, ts in frames:
            rec.feed(path, ts)
    finally:
        rec.close(ts, "shutdown")
        if source:
            source.stop_camera()


if __name__ == "__main__":
    main()
