"""What is happening at the bowl right now, before the event has closed.

Owned by the live feature. The worker calls `tick` at the end of every pass.

While pi/capture.py is recording, its event folder is named `<time>.open`.
`tick` looks at the newest frame of that folder with one single-frame model
call and publishes what it shows in the `status` row `live`, as JSON:

    {"state": "idle"}

    {"state": "active",
     "label": "drinking" | "sniffing" | "other" | "no_cat" | null,
     "event": "events/2026-12-15/101502.open",   (relative to DATA_DIR)
     "started_ts": 1797358502.0,                 (when the camera was triggered)
     "since_ts": 1797358506.4,                   (first frame that showed this label; null with no label)
     "device_id": 1, "camera": "Pi camera"}

`label` is null when the model has not been able to say (the PC is off, or
its answers were unusable): the camera is recording, and that is all that is
known. No row at all means idle. So does an event in which the model sees
only the empty scene (no_cat): the camera records every change of light, most
events are of that kind, and "nothing is at the bowl" is what idle says
already, so those events cost no write at all.

Rules it keeps:

- The row is written only when the state changes: a handful of writes per
  event, none while nothing is at the bowl.
- A label is shown at once when there was none. After that a different label
  has to be seen on two checks in a row before it replaces the one shown, so a
  single odd frame does not make the banner flicker. One exception: an
  event's very first label rests on a single frame too (usually the cat still
  arriving), so if the second check disagrees with it, the second one is
  shown at once; from then on the rule holds.
- Model calls: only for a frame the model has not seen yet, at most one per
  pass, CALL_GAP_S apart (CONFIRM_GAP_S while the first label or a change is
  waiting for its second sighting, STEADY_GAP_S once the label has held for
  STEADY_AFTER checks), and none while the worker says the server is in an
  outage.
- The website does not trust the row blindly: it shows "active" only while the
  folder named in it still exists (see polo.web.live_routes), so a worker that
  is busy or has died cannot leave the banner stuck.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import weakref
from datetime import datetime
from pathlib import Path, PurePosixPath

from . import judge

log = logging.getLogger("polo.live")

STATUS_KEY = "live"  # status row holding the current state as JSON
IDLE = {"state": "idle"}
OPEN_SUFFIX = ".open"
LOCAL_DEVICE_ID = 1

# With nothing at the bowl the worker is asked to pass this often, so a new
# event is noticed quickly. An idle pass lists a folder or two and runs one
# query (0.3 ms on the dev Mac with a week of events); it writes nothing.
IDLE_WAIT_S = 2.0
# While an event is open: how often to look at the folder (to notice that it
# closed), and how far apart the model calls are.
OPEN_WAIT_S = 2.0
CALL_GAP_S = 2.0
CONFIRM_GAP_S = 1.0
STEADY_GAP_S = 4.0
STEADY_AFTER = 3
# After the folder closes, the worker should pick the finished event up soon.
CLOSED_WAIT_S = 1.0
# Time allowed for one call. Short: the picture is old news after that.
CALL_TIMEOUT_S = 15.0
# Waits before the next call after the server failed one, two, ... times.
RETRY_S = (10.0, 30.0, 60.0)
# A label nobody has been able to confirm for this long is no longer shown.
LABEL_TTL_S = 20.0
# capture.py cuts a long visit into several events (its 2-minute cap, or a
# short pause). A new event that shows the same thing this soon after the last
# one keeps counting from where that one began.
CONTINUE_S = 15.0
# capture.py saves at least one frame every 5 s while an event is open. An
# open folder with nothing newer than this was left behind by a crash or a
# power cut and is not "now".
STALE_S = 45.0
# An event lasts 2 minutes at most, so only folders of today, or of yesterday
# just after midnight, can be open.
MIDNIGHT_S = 600.0
# The strategy used when production's own is not a one-frame-per-call one.
FALLBACK_PROMPT = "frame-short-v1"


# --------------------------------------------------------------------------
# THE OPEN FOLDER (also used by the website)
# --------------------------------------------------------------------------

def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def open_events(data_dir: Path | str, now: float) -> list[Path]:
    """Folders the local camera has not closed yet, newest first."""
    root = Path(data_dir) / "events"
    found: list[Path] = []
    for day in sorted({_day(now), _day(now - MIDNIGHT_S)}):
        try:
            with os.scandir(root / day) as entries:
                found += [Path(e.path) for e in entries
                          if e.name.endswith(OPEN_SUFFIX) and e.is_dir()]
        except OSError:
            continue  # no events that day
    return sorted(found, key=lambda p: (p.parent.name, p.name), reverse=True)


def complete_jpeg(data: bytes) -> bool:
    """False for a frame that is still being copied (capture.py does not write
    its frames atomically): a whole JPEG starts and ends with its markers."""
    return len(data) > 4 and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"


def newest_frame(event_dir: Path) -> tuple[Path, bytes, float] | None:
    """The newest frame of the folder that is completely on disk, as (path,
    bytes, modification time). None when there is none, or the folder is gone."""
    try:
        names = sorted(n for n in os.listdir(event_dir)
                       if n.startswith("f_") and n.endswith(".jpg"))
    except OSError:
        return None
    for name in reversed(names[-3:]):  # only the newest can be half written
        path = Path(event_dir) / name
        try:
            data = path.read_bytes()
            mtime = path.stat().st_mtime
        except OSError:
            continue  # dropped by capture.py, or the folder was just renamed
        if complete_jpeg(data):
            return path, data, mtime
    return None


def current(data_dir: Path | str, now: float) -> tuple[Path, tuple[Path, bytes, float] | None] | None:
    """The folder being recorded right now and its newest complete frame, or
    None when the camera is not recording."""
    for event_dir in open_events(data_dir, now):
        frame = newest_frame(event_dir)
        try:
            last_change = frame[2] if frame else event_dir.stat().st_mtime
        except OSError:
            continue
        if now - last_change <= STALE_S:
            return event_dir, frame
    return None


def started_ts(event_dir: Path) -> float | None:
    """When the camera was triggered: capture.py names the folder after it."""
    try:
        return datetime.strptime(
            f"{event_dir.parent.name} {event_dir.name[:-len(OPEN_SUFFIX)]}",
            "%Y-%m-%d %H%M%S").timestamp()
    except ValueError:
        return None


def parse(text: str | None) -> dict:
    """The stored state as a dict; anything unreadable is idle."""
    try:
        state = json.loads(text) if text else IDLE
    except ValueError:
        return dict(IDLE)
    if not isinstance(state, dict) or state.get("state") != "active":
        return dict(IDLE)
    return state


def event_dir_of(state: dict, data_dir: Path | str) -> Path | None:
    """The open folder an active state names, if it is still there. The path
    comes from the database, so it is checked like any other input: it must be
    events/<day>/<time>.open, with nothing leading out of the data folder."""
    rel = state.get("event")
    if state.get("state") != "active" or not isinstance(rel, str):
        return None
    parts = PurePosixPath(rel).parts
    if (len(parts) != 3 or parts[0] != "events" or ".." in parts
            or not parts[2].endswith(OPEN_SUFFIX) or "\\" in rel or "\x00" in rel):
        return None
    path = Path(data_dir).joinpath(*parts)
    return path if path.is_dir() else None


# --------------------------------------------------------------------------
# THE WORKER SIDE
# --------------------------------------------------------------------------

class Tracker:
    """What the worker knows about the event that is open now."""

    def __init__(self) -> None:
        self.event: Path | None = None
        self.started_ts = 0.0
        self.camera = ""
        self.label: str | None = None        # what is published
        self.since_ts: float | None = None   # time of the first frame that showed it
        self.pending: tuple[str, float] | None = None  # another label, seen once: (label, frame time)
        self.tentative = False   # the published label is the event's first and was seen once
        self.steady = 0          # checks in a row that agreed with the published label
        self.last_frame = ""     # name of the frame the model saw last
        self.last_answer = 0.0   # when the model last gave a usable answer
        self.next_call = 0.0
        self.fails = 0           # server failures in a row
        self.calls = 0           # model calls made for this event
        # What the event before this one showed last: (label, since, when it was seen).
        self.before: tuple[str, float, float] | None = None

    def forget(self) -> None:
        """Ends the event being tracked, remembering how it ended."""
        before = (self.label, self.since_ts, self.last_answer) if self.label is not None else None
        self.__init__()
        self.before = before

    # -- one pass -----------------------------------------------------------

    def tick(self, worker, now: float) -> None:
        found = current(worker.data_dir, now)
        if found is None:
            if self.event is not None:
                log.info("%s closed after %d live calls", self.event.name, self.calls)
                self.forget()
                worker.next_wait_s = min(worker.next_wait_s, CLOSED_WAIT_S)
            self.publish(worker, IDLE)
            worker.next_wait_s = min(worker.next_wait_s, IDLE_WAIT_S)
            return

        event_dir, frame = found
        if event_dir != self.event:
            if self.event is not None:  # straight from one event into the next
                self.forget()
            self.event = event_dir
            self.started_ts = started_ts(event_dir) or (frame[2] if frame else now)
            self.camera = _camera_name(worker.conn)
        if frame is not None and not worker.outages:
            self.look(worker, frame)
        clock = worker.clock()
        if self.label is not None and clock - self.last_answer > LABEL_TTL_S:
            self.label = self.since_ts = self.pending = None  # too old to stand behind
            self.steady, self.tentative = 0, False
        if self.label == "no_cat":
            self.publish(worker, IDLE)  # recording, but nothing is there
        else:
            self.publish(worker, {
                "state": "active", "label": self.label,
                "event": event_dir.relative_to(worker.data_dir).as_posix(),
                "started_ts": round(self.started_ts, 1),
                "since_ts": None if self.since_ts is None else round(self.since_ts, 1),
                "device_id": LOCAL_DEVICE_ID, "camera": self.camera})
        worker.next_wait_s = min(worker.next_wait_s, OPEN_WAIT_S,
                                 max(self.next_call - clock, 0.0))

    def look(self, worker, frame: tuple[Path, bytes, float]) -> None:
        """Asks the model about `frame`, if it is time and the frame is new."""
        path, _data, frame_ts = frame
        if path.name == self.last_frame or worker.clock() < self.next_call:
            return
        s = worker.settings()
        strategy = judge.PROMPTS.get(s.prompt_id)
        prompt = s.prompt_id if strategy is not None and strategy.mode == "per_frame" \
            else FALLBACK_PROMPT
        self.calls += 1
        try:
            answer = worker.frame_fn(path, model=s.model, prompt_id=prompt,
                                     ollama_url=worker.ollama_url, timeout_s=CALL_TIMEOUT_S)
            label = answer["label"]
        except judge.JudgeError as e:
            if e.kind in judge.SERVER_ERRORS:
                # The worker finds out for itself whether this is an outage;
                # here the calls are simply spaced out.
                self.fails += 1
                self.next_call = worker.clock() + RETRY_S[min(self.fails, len(RETRY_S)) - 1]
            else:
                # An answer that cannot be used, or the frame went away under
                # the call (the folder closed): the next frame gets its turn.
                self.next_call = worker.clock() + CALL_GAP_S
                if e.kind != "no_frames":
                    self.last_frame = path.name
            return
        self.fails = 0
        self.last_frame = path.name
        self.last_answer = worker.clock()
        self.observe(label, frame_ts)
        gap = CONFIRM_GAP_S if self.pending or self.tentative else \
            STEADY_GAP_S if self.steady >= STEADY_AFTER else CALL_GAP_S
        self.next_call = self.last_answer + gap

    def observe(self, label: str, frame_ts: float) -> None:
        """Takes one frame's label into account."""
        if self.label is None:                  # nothing shown yet: show it
            since = frame_ts
            if self.before is not None and self.before[0] == label \
                    and frame_ts - self.before[2] <= CONTINUE_S:
                since = self.before[1]          # the same visit, cut in two by the camera
            self.before = None
            self.label, self.since_ts, self.pending, self.steady = label, since, None, 1
            self.tentative = True
        elif label == self.label:
            self.pending, self.tentative = None, False
            self.steady += 1
        elif self.tentative:
            # The second look disagrees with the first: neither has been seen
            # twice, and the newer one is the better guess.
            self.label, self.since_ts, self.steady, self.tentative = label, frame_ts, 1, False
        elif self.pending is not None and self.pending[0] == label:
            # Seen twice in a row: it began with the first of the two frames.
            self.label, self.since_ts, self.pending, self.steady = label, self.pending[1], None, 2
        else:
            self.pending, self.steady = (label, frame_ts), 0

    def publish(self, worker, state: dict) -> None:
        text = json.dumps(state, separators=(",", ":"), sort_keys=True)
        if state == IDLE and parse(worker.status.last.get(STATUS_KEY)) == IDLE:
            return  # idle already, or never anything else: nothing to write
        worker.status.set(STATUS_KEY, text)  # writes only when the text changed


def _camera_name(conn: sqlite3.Connection) -> str:
    try:
        row = conn.execute("SELECT name FROM devices WHERE id = ?", (LOCAL_DEVICE_ID,)).fetchone()
    except sqlite3.Error:
        return ""
    return row[0] if row else ""


_trackers: "weakref.WeakKeyDictionary[object, Tracker]" = weakref.WeakKeyDictionary()


def tracker(worker) -> Tracker:
    """The worker's tracker (one per Worker object; made on first use)."""
    found = _trackers.get(worker)
    if found is None:
        found = _trackers[worker] = Tracker()
    return found


def tick(worker, now: float) -> None:
    """Looks at events still being recorded and reports their state."""
    tracker(worker).tick(worker, now)
