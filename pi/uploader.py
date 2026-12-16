#!/usr/bin/env python3
"""Sends this camera's events to the Polo Water hub.

For a Pi that only records: it runs capture.py, which saves events under
~/polo-data, and this script, which uploads every closed event to the hub
(the Pi that hosts the website) and tells the hub every few minutes that the
camera is alive. Needs only the Python standard library.

    python3 uploader.py --hub http://192.168.6.132:8000 --token-file ~/.polo-token

The hub address and the token can also come from the environment: POLO_HUB,
POLO_TOKEN or POLO_TOKEN_FILE. The token is the one the hub's Cameras page
showed when the camera was added.

How it behaves:

- Events are sent oldest first, one at a time. Folders still being written
  ("*.open") are never touched.
- The hub recognises an event it already has, so sending one twice is
  harmless. That is what makes everything else here simple: whenever it is
  unclear whether an upload arrived, it is sent again.
- While the hub cannot be reached, events wait on this Pi and the next try
  comes after 5 s, then 15 s, 30 s, 1, 2 and at most 5 minutes.
- An event the hub refuses as unusable (a broken frame, an unreadable
  event.json) is set aside and listed in the state file, so one bad event
  never holds up the rest. --retry-rejected offers those again.
- What has been sent is remembered in one small file, uploader-state.json:
  the name of the newest event that is settled. It is rewritten at most once
  every 5 minutes, and only when something was sent (the SD card has a
  limited number of writes). If the Pi loses power before it is written,
  the last few events are simply sent again.
- With --delete-after-days N, an event's folder is deleted N days after the
  hub confirmed it, and heartbeat frames older than N days go too. Without
  it nothing is ever deleted here.
"""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import logging.handlers
import os
import re
import shutil
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

log = logging.getLogger("uploader")

POLL_S = 15.0                 # how often to look for new events
RETRY_S = (5.0, 15.0, 30.0, 60.0, 120.0, 300.0)
HEARTBEAT_MIN = 5.0
SAVE_EVERY_S = 300.0          # the state file is written no more often than this
CLEAN_EVERY_S = 3600.0
TIMEOUT_S = 60.0
MAX_REPLY_BYTES = 65536
# An event that fails this many times in a row while the hub itself answers
# is set aside instead of blocking the events behind it.
MAX_STRIKES = 5
MAX_REJECTED = 200            # entries kept in the state file
CLOCK_WARN_S = 120.0
# Limits used until the hub has said what its own are.
DEFAULT_LIMITS = {"max_frames": 600, "max_frame_bytes": 1_000_000, "max_event_bytes": 64_000_000}

EVENT_NAME = re.compile(r"\d{4}-\d{2}-\d{2}/\d{6}")
FRAME_NAME = re.compile(r"f_\d{4}\.jpg")
STATE_VERSION = 1


class HubError(Exception):
    """The hub could not be asked, or cannot help right now. Try again later."""


class Refused(HubError):
    """The hub does not accept this camera: wrong token, or switched off there."""


class Unusable(Exception):
    """This event cannot be uploaded, now or later."""


class Hub:
    """The hub's API, as far as a camera needs it."""

    def __init__(self, url: str, token: str, timeout: float = TIMEOUT_S):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout
        # No proxy: the hub is on the home network.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, method: str, path: str, body: bytes | None = None,
                content_type: str | None = None) -> tuple[int, dict]:
        """(HTTP status, decoded JSON answer). Raises HubError when there was
        no answer at all."""
        req = urllib.request.Request(self.url + path, data=body, method=method)
        req.add_header("Authorization", "Bearer " + self.token)
        if body is not None:
            req.add_header("Content-Type", content_type or "application/octet-stream")
        try:
            try:
                with self._opener.open(req, timeout=self.timeout) as reply:
                    status, raw = reply.status, reply.read(MAX_REPLY_BYTES)
            except urllib.error.HTTPError as e:
                status, raw = e.code, e.read(MAX_REPLY_BYTES)
        except (OSError, http.client.HTTPException) as e:
            raise HubError(f"{type(e).__name__}: {e}") from None
        try:
            answer = json.loads(raw)
        except ValueError:
            answer = {"error": raw[:200].decode("utf-8", "replace")}
        return status, answer if isinstance(answer, dict) else {}


def multipart(fields: list[tuple[str, str]],
              files: list[tuple[str, str, bytes]]) -> tuple[bytes, str]:
    """A multipart/form-data body: text fields as (name, value), files as
    (field name, file name, content). Returns (body, Content-Type)."""
    boundary = "polo-" + uuid.uuid4().hex
    out = []
    for name, value in fields:
        out += [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                value.encode("utf-8"), b"\r\n"]
    for name, file_name, content in files:
        out += [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                f'filename="{file_name}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode(),
                content, b"\r\n"]
    out.append(f"--{boundary}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={boundary}"


class State:
    """What has been sent, kept in one small JSON file.

    target     which hub and camera this is about; a different one starts over
    through    the name ("2026-12-07/220327") of the newest settled event:
               every closed event up to it was uploaded or set aside
    confirmed  {day: time} when the hub last confirmed an event of that day
    rejected   {event name: reason} for the events that were set aside
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.target = ""
        self.through = ""
        self.confirmed: dict[str, float] = {}
        self.rejected: dict[str, str] = {}
        self.dirty_since: float | None = None
        self.writes = 0
        try:
            data = json.loads(self.path.read_text())
            if data.get("version") != STATE_VERSION:
                raise ValueError("unknown version")
            through = str(data.get("through") or "")
            if through and not EVENT_NAME.fullmatch(through):
                raise ValueError("bad 'through'")
            self.target = str(data.get("target") or "")
            self.through = through
            self.confirmed = {str(k): float(v) for k, v in dict(data.get("confirmed", {})).items()}
            self.rejected = {str(k): str(v) for k, v in dict(data.get("rejected", {})).items()}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError) as e:
            # Starting over only costs sending events the hub already has.
            log.warning("state file %s is unusable (%s); starting over", self.path, e)

    def touch(self, now: float) -> None:
        if self.dirty_since is None:
            self.dirty_since = now

    def start_over(self, target: str, now: float) -> None:
        self.target, self.through, self.confirmed, self.rejected = target, "", {}, {}
        self.touch(now)

    def settle(self, name: str, now: float, confirmed: bool, reason: str = "") -> None:
        """`name` needs no more attention: the hub has it (confirmed), or it
        was set aside for `reason`."""
        if name > self.through:
            self.through = name
        if confirmed:
            self.confirmed[name.split("/")[0]] = now
            self.rejected.pop(name, None)
        else:
            self.rejected[name] = reason[:200]
            for old in sorted(self.rejected)[:-MAX_REJECTED]:
                del self.rejected[old]
        self.touch(now)

    def save(self) -> None:
        if self.dirty_since is None:
            return
        data = {"version": STATE_VERSION, "target": self.target, "through": self.through,
                "confirmed": self.confirmed, "rejected": self.rejected}
        part = self.path.with_name(self.path.name + ".part")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            part.write_text(json.dumps(data, indent=1, sort_keys=True))
            os.replace(part, self.path)
        except OSError as e:
            log.error("cannot write %s: %s", self.path, e)
            return
        self.dirty_since = None
        self.writes += 1

    def save_if_due(self, now: float) -> None:
        if self.dirty_since is not None and now - self.dirty_since >= SAVE_EVERY_S:
            self.save()


class Uploader:
    def __init__(self, hub, data_dir: Path, state: State, heartbeat_min: float = HEARTBEAT_MIN,
                 delete_after_days: float = 0.0, poll_s: float = POLL_S, clock=time.time):
        self.hub = hub
        self.data_dir = Path(data_dir)
        self.state = state
        self.heartbeat_s = heartbeat_min * 60
        self.delete_after_s = delete_after_days * 86400
        self.poll_s = poll_s
        self.clock = clock
        self.stop = threading.Event()
        self.connected = False        # the hub answered our last request
        self.failures = 0             # tries in a row that did not reach the hub
        self.last_trouble = ""
        self.limits = dict(DEFAULT_LIMITS)
        self.strikes: dict[str, int] = {}
        self.retry: set[str] = set()  # set-aside events to offer once more (--retry-rejected)
        self.next_heartbeat = 0.0
        self.next_clean = 0.0
        self.heartbeat_sent = ""      # the heartbeat frame the hub already has
        self.clock_warned = False
        self.sent = 0                 # events the hub stored
        self.already = 0              # events the hub had already
        self.set_aside = 0

    # -- talking to the hub -------------------------------------------------

    def _ask(self, method: str, path: str, body: bytes | None = None,
             content_type: str | None = None) -> tuple[int, dict]:
        status, answer = self.hub.request(method, path, body, content_type)
        if status in (401, 403):
            reason = str(answer.get("error", "no reason given")).rstrip(".")
            raise Refused(f"the hub refuses this camera ({status}): {reason}")
        return status, answer

    def hello(self) -> None:
        """Checks the token and learns which camera the hub takes us for."""
        now = self.clock()
        status, answer = self._ask("GET", "/api/v1/ping")
        device = answer.get("device")
        if status != 200 or not isinstance(device, dict) or "id" not in device:
            raise HubError(f"unexpected answer to ping ({status}): is {self.hub.url} the hub?")
        target = f"{self.hub.url}#{device['id']}"
        if self.state.target != target:
            if self.state.target:
                log.warning("now uploading to %s (was %s): offering every event again",
                            target, self.state.target)
            self.state.start_over(target, now)
        if isinstance(answer.get("limits"), dict):
            self.limits.update({k: v for k, v in answer["limits"].items()
                                if k in DEFAULT_LIMITS and isinstance(v, int)})
        self._check_clock(answer, now)
        if not self.connected:
            log.info("connected to %s as camera %s (%s)", self.hub.url, device["id"],
                     device.get("name", "?"))
        self.connected = True

    def _check_clock(self, answer: dict, now: float) -> None:
        hub_time = answer.get("time")
        if not isinstance(hub_time, (int, float)):
            return
        off = abs(now - hub_time) > CLOCK_WARN_S
        if off and not self.clock_warned:
            log.warning("this Pi's clock differs from the hub's by %.0f s; event times will be "
                        "off by that much", now - hub_time)
        self.clock_warned = off

    # -- events -------------------------------------------------------------

    def pending(self) -> list[str]:
        """Names of the closed events that are not settled, oldest first."""
        root = self.data_dir / "events"
        through = self.state.through
        first_day = through.split("/")[0]
        names = {name for name in self.retry if (root / name).is_dir()}
        try:
            days = sorted(d for d in os.listdir(root) if d >= first_day)
        except OSError:
            return sorted(names)
        for day in days:
            try:
                entries = sorted(os.listdir(root / day))
            except OSError:
                continue          # a stray file, or the day was deleted meanwhile
            for entry in entries:
                name = f"{day}/{entry}"
                if (EVENT_NAME.fullmatch(name) and name > through
                        and name not in self.state.rejected and (root / name).is_dir()):
                    names.add(name)
        return sorted(names)

    def load(self, name: str) -> tuple[bytes, str]:
        """The upload request for one event: (body, Content-Type). Raises
        Unusable when the folder cannot be an upload."""
        folder = self.data_dir / "events" / name
        try:
            meta_text = (folder / "event.json").read_text(encoding="utf-8")
            listed = [f["file"] for f in json.loads(meta_text)["frames"]]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise Unusable(f"no usable event.json ({type(e).__name__})") from None
        if not listed or len(listed) > self.limits["max_frames"]:
            raise Unusable(f"{len(listed)} frames; the hub takes 1 to "
                           f"{self.limits['max_frames']}")
        files, total = [], len(meta_text)
        for file_name in listed:
            if not isinstance(file_name, str) or not FRAME_NAME.fullmatch(file_name):
                raise Unusable(f"frame name {str(file_name)[:40]!r} is not like f_0000.jpg")
            try:
                content = (folder / file_name).read_bytes()
            except OSError as e:
                raise Unusable(f"frame {file_name} cannot be read ({type(e).__name__})") from None
            if len(content) > self.limits["max_frame_bytes"]:
                raise Unusable(f"frame {file_name} is larger than the hub takes")
            files.append(("frames", file_name, content))
            total += len(content)
        if total > self.limits["max_event_bytes"] - 65536:   # room for the part headers
            raise Unusable("the event is larger than the hub takes")
        return multipart([("name", name), ("meta", meta_text)], files)

    def upload(self, name: str) -> None:
        """Sends one event and settles it. Raises HubError when it has to be
        tried again later."""
        now = self.clock()
        self.retry.discard(name)
        try:
            body, content_type = self.load(name)
        except Unusable as e:
            self._set_aside(name, str(e), now)
            return
        try:
            status, answer = self._ask("POST", "/api/v1/events", body, content_type)
            trouble = f"{status}: {answer.get('error', '')}"
        except Refused:
            raise
        except HubError as e:
            status, answer, trouble = 0, {}, str(e)

        if status in (200, 201) and answer.get("status") in ("stored", "already_stored"):
            self.state.settle(name, now, confirmed=True)
            self.strikes.pop(name, None)
            if status == 201:
                self.sent += 1
                log.info("sent %s (%.1f MB)", name, len(body) / 1e6)
            else:
                self.already += 1
                log.info("%s: the hub already had it", name)
        elif status in (400, 409, 413, 422):
            self._set_aside(name, trouble, now)       # the hub will never take it as it is
        else:
            # No answer, or the hub is in trouble (5xx, disk full). If the hub
            # answers a ping, the trouble is with this event: count it.
            if status != 507 and self._hub_answers():
                self.strikes[name] = self.strikes.get(name, 0) + 1
                if self.strikes[name] >= MAX_STRIKES:
                    self._set_aside(name, f"failed {MAX_STRIKES} times, last: {trouble}", now)
                    return
            if name in self.state.rejected:
                self.retry.add(name)          # still owed its second chance
            raise HubError(f"sending {name} failed: {trouble}")

    def _hub_answers(self) -> bool:
        try:
            return self._ask("GET", "/api/v1/ping")[0] == 200
        except Refused:
            raise
        except HubError:
            return False

    def _set_aside(self, name: str, reason: str, now: float) -> None:
        log.error("%s will not be uploaded: %s (it stays on this Pi; --retry-rejected "
                  "offers it again)", name, reason)
        self.state.settle(name, now, confirmed=False, reason=reason)
        self.strikes.pop(name, None)
        self.set_aside += 1

    def upload_pending(self) -> int:
        """Uploads what is waiting, oldest first. Returns how many events were settled."""
        done = 0
        for name in self.pending():
            if self.stop.is_set():
                break
            self.upload(name)
            done += 1
            self.state.save_if_due(self.clock())
        return done

    # -- heartbeat ----------------------------------------------------------

    def _newest_heartbeat(self) -> Path | None:
        root = self.data_dir / "heartbeat"
        try:
            for day in sorted(os.listdir(root), reverse=True):
                files = sorted(f for f in os.listdir(root / day) if f.endswith(".jpg"))
                if files:
                    return root / day / files[-1]
        except OSError:
            pass
        return None

    def heartbeat(self, now: float) -> None:
        """Tells the hub the camera is alive, with capture.py's newest
        heartbeat frame when the hub has not seen that one yet."""
        frame = self._newest_heartbeat()
        body = None
        if frame is not None and str(frame) != self.heartbeat_sent:
            try:
                body = frame.read_bytes()
            except OSError:
                body = None
            if body is not None and not 0 < len(body) <= self.limits["max_frame_bytes"]:
                body = None
        status, answer = self._ask("POST", "/api/v1/heartbeat", body, "image/jpeg")
        if status != 200:
            if status >= 500 or body is None:
                raise HubError(f"heartbeat failed ({status}): {answer.get('error', '')}")
            # The hub did not like the picture; it still counts as a sign of life.
            log.warning("the hub refused the heartbeat frame %s (%s): %s", frame.name, status,
                        answer.get("error", ""))
            self.heartbeat_sent = str(frame)
            status, answer = self._ask("POST", "/api/v1/heartbeat")
            if status != 200:
                raise HubError(f"heartbeat failed ({status}): {answer.get('error', '')}")
        elif body is not None and answer.get("frame_stored"):
            self.heartbeat_sent = str(frame)
        self._check_clock(answer, now)
        self.next_heartbeat = now + self.heartbeat_s

    # -- deleting what the hub has ------------------------------------------

    def clean(self, now: float) -> int:
        """Deletes event folders the hub confirmed at least delete_after_s
        ago, and heartbeat frames that old. Returns the number of event
        folders deleted."""
        if self.delete_after_s <= 0:
            return 0
        deleted = 0
        root = self.data_dir / "events"
        for day in sorted(self.state.confirmed):
            folder = root / day
            if not folder.is_dir():
                del self.state.confirmed[day]
                self.state.touch(now)
                continue
            if now - self.state.confirmed[day] < self.delete_after_s:
                continue
            for entry in sorted(os.listdir(folder)):
                name = f"{day}/{entry}"
                # Only what the hub confirmed: closed, settled and not set aside.
                if (EVENT_NAME.fullmatch(name) and name <= self.state.through
                        and name not in self.state.rejected and (folder / entry).is_dir()):
                    shutil.rmtree(folder / entry, ignore_errors=True)
                    deleted += 1
            try:
                folder.rmdir()        # only when nothing is left in it
            except OSError:
                pass
        cutoff = datetime.fromtimestamp(now) - timedelta(seconds=self.delete_after_s)
        try:
            beats = sorted(os.listdir(self.data_dir / "heartbeat"))
        except OSError:
            beats = []
        for day in beats:
            try:
                day_end = datetime.combine(date.fromisoformat(day), datetime.min.time()) \
                    + timedelta(days=1)
            except ValueError:
                continue
            if day_end <= cutoff:
                shutil.rmtree(self.data_dir / "heartbeat" / day, ignore_errors=True)
        if deleted:
            log.info("deleted %d events the hub has had for %.0f days", deleted,
                     self.delete_after_s / 86400)
        return deleted

    # -- the loop -----------------------------------------------------------

    def step(self) -> float:
        """One pass: connect if needed, upload, heartbeat, tidy. Returns the
        number of seconds to wait before the next pass."""
        now = self.clock()
        try:
            if not self.connected:
                self.hello()
            self.upload_pending()
            if self.heartbeat_s > 0 and now >= self.next_heartbeat:
                self.heartbeat(now)
            if self.failures:
                log.info("the hub is back after %d failed tries", self.failures)
            self.failures, self.last_trouble = 0, ""
            wait = self.poll_s
        except HubError as e:
            self.connected = False
            wait = RETRY_S[min(self.failures, len(RETRY_S) - 1)]
            self.failures += 1
            if str(e) != self.last_trouble:       # once per kind of trouble, not once per try
                log.warning("%s; events wait here and are sent when the hub answers", e)
                self.last_trouble = str(e)
        if now >= self.next_clean:
            self.next_clean = now + CLEAN_EVERY_S
            self.clean(now)
        self.state.save_if_due(self.clock())
        return wait

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                wait = self.step()
            except Exception:                     # cron would only restart us into the same state
                log.exception("pass failed")
                wait = RETRY_S[-1]
            self.stop.wait(wait)
        self.state.save()


def read_token(args: argparse.Namespace) -> str:
    if args.token:
        return args.token.strip()
    if args.token_file:
        try:
            return Path(args.token_file).expanduser().read_text().strip()
        except OSError as e:
            raise SystemExit(f"cannot read the token file: {e}")
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hub", default=os.environ.get("POLO_HUB", ""),
                    help="address of the hub, e.g. http://192.168.6.132:8000 (or POLO_HUB)")
    ap.add_argument("--token", default=os.environ.get("POLO_TOKEN", ""),
                    help="this camera's token (or POLO_TOKEN); prefer --token-file, which "
                         "other users of the Pi cannot see in the process list")
    ap.add_argument("--token-file", default=os.environ.get("POLO_TOKEN_FILE", ""),
                    help="file holding the token (or POLO_TOKEN_FILE)")
    ap.add_argument("--data", type=Path, default=Path.home() / "polo-data",
                    help="capture.py's --out folder")
    ap.add_argument("--state", type=Path, help="state file; default <data>/uploader-state.json")
    ap.add_argument("--heartbeat-min", type=float, default=HEARTBEAT_MIN,
                    help="tell the hub the camera is alive this often; 0 turns it off")
    ap.add_argument("--delete-after-days", type=float, default=0.0,
                    help="delete an event this many days after the hub confirmed it; "
                         "0 (the default) never deletes")
    ap.add_argument("--poll-s", type=float, default=POLL_S, help="look for new events this often")
    ap.add_argument("--once", action="store_true",
                    help="send what is waiting, then exit (status 1 if the hub was not reached)")
    ap.add_argument("--resend-all", action="store_true",
                    help="offer every event on this Pi again; the hub skips the ones it has")
    ap.add_argument("--retry-rejected", action="store_true",
                    help="offer the events that were set aside again")
    a = ap.parse_args(argv)

    token = read_token(a)
    if not a.hub.startswith(("http://", "https://")) or not token:
        ap.error("the hub address (--hub, http://...) and the camera's token "
                 "(--token-file or --token) are both needed")

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    a.data.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.handlers.RotatingFileHandler(
        a.data / "uploader.log", maxBytes=500_000, backupCount=2)]
    if sys.stderr.isatty():       # under cron, stderr would be an unbounded file or mail
        handlers.append(logging.StreamHandler())
    for h in handlers:
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)

    state = State(a.state or a.data / "uploader-state.json")
    now = time.time()
    if a.resend_all:
        state.start_over(state.target, now)

    up = Uploader(Hub(a.hub, token), a.data, state, heartbeat_min=a.heartbeat_min,
                  delete_after_days=a.delete_after_days, poll_s=a.poll_s)
    if a.retry_rejected:
        # They stay listed as set aside until the hub has taken them.
        up.retry = set(state.rejected)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: up.stop.set())
    log.info("uploader started: events from %s to %s", a.data, a.hub)
    if a.once:
        up.step()
        state.save()
        ok = up.failures == 0
    else:
        up.run()
        ok = True
    log.info("uploader stopped: %d sent, %d the hub already had, %d set aside", up.sent,
             up.already, up.set_aside)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
