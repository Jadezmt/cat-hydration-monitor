#!/usr/bin/env python3
"""Pretends to be a second camera: uploads recorded events to a running hub.

It builds a throw-away "capture node" folder from events recorded by the real
camera (data_pi/, which is only read), runs the real pi/uploader.py against
the hub, and then does on purpose what goes wrong in a home: the same event
sent twice, an upload cut off halfway, a node that forgot what it sent, a
broken frame, a hub that is unreachable. Every step says what it expected.

    # 1. a hub with scratch data, and a camera registered on its Cameras page
    POLO_DATA_DIR=/tmp/hub .venv/bin/uvicorn polo.web.app:app --port 8021 --no-access-log
    # 2. this, with the token that page showed
    python3 scripts/simulate_device.py --hub http://127.0.0.1:8021 --token polo_...

Needs only the standard library. Exit status 0 when every check passed.
Run it against a scratch hub, not the real one: the events it uploads stay.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pi"))
import uploader  # noqa: E402  (the real client, as it runs on a capture node)

# What the uploader would write to its log is not this script's output.
logging.getLogger("uploader").addHandler(logging.NullHandler())


class Report:
    def __init__(self):
        self.checks = 0
        self.failed = 0

    def section(self, title: str) -> None:
        print(f"\n{title}")

    def check(self, what: str, ok: bool, detail: str = "") -> bool:
        self.checks += 1
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'}  {what}" + (f"  [{detail}]" if detail else ""))
        return ok


def recorded_events(source: Path, limit: int, max_frames: int) -> list[Path]:
    """`limit` closed event folders from `source`/events, spread over the
    whole recording, each with a usable event.json."""
    folders = []
    for folder in sorted((source / "events").glob("*/*")):
        if not uploader.EVENT_NAME.fullmatch(f"{folder.parent.name}/{folder.name}"):
            continue
        try:
            frames = json.loads((folder / "event.json").read_text())["frames"]
        except (OSError, ValueError, KeyError):
            continue
        if 1 <= len(frames) <= max_frames:
            folders.append(folder)
    if len(folders) <= limit:
        return folders
    step = len(folders) / limit
    return [folders[int(i * step)] for i in range(limit)]


class Node:
    """The simulated capture node: a data folder like the one capture.py fills."""

    def __init__(self, work: Path, hub_url: str, token: str):
        self.data = work / "node"
        (self.data / "events").mkdir(parents=True)
        self.hub_url, self.token = hub_url, token
        self.hub = uploader.Hub(hub_url, token, timeout=30)

    def add(self, folder: Path, suffix: str = "") -> str:
        """Copies a recorded event in, as capture.py would have left it."""
        name = f"{folder.parent.name}/{folder.name}"
        shutil.copytree(folder, self.data / "events" / (name + suffix))
        return name

    def uploader(self, hub=None, **kwargs) -> uploader.Uploader:
        return uploader.Uploader(hub or self.hub, self.data,
                                 uploader.State(self.data / "uploader-state.json"), **kwargs)

    def request(self, name: str) -> tuple[bytes, str]:
        return self.uploader().load(name)

    def send(self, name: str) -> tuple[int, dict]:
        body, content_type = self.request(name)
        return self.hub.request("POST", "/api/v1/events", body, content_type)


def cut_off_upload(hub_url: str, token: str, body: bytes, content_type: str,
                   fraction: float) -> int:
    """Starts an upload and drops the connection after `fraction` of the
    body, the way a Pi does when it loses power or Wi-Fi. Returns the number
    of body bytes that were sent."""
    url = urlsplit(hub_url)
    head = (f"POST /api/v1/events HTTP/1.1\r\nHost: {url.netloc}\r\n"
            f"Authorization: Bearer {token}\r\nContent-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
    cut = int(len(body) * fraction)
    with socket.create_connection((url.hostname, url.port or 80), timeout=10) as sock:
        sock.sendall(head + body[:cut])
        time.sleep(0.3)             # let the hub start reading before the line goes dead
    time.sleep(0.5)
    return cut


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hub", required=True, help="the hub to upload to, e.g. http://127.0.0.1:8021")
    ap.add_argument("--token", required=True, help="the simulated camera's token")
    ap.add_argument("--source", type=Path, default=ROOT / "data_pi",
                    help="recorded data to take events from (read only)")
    ap.add_argument("--events", type=int, default=12, help="how many recorded events to use")
    ap.add_argument("--max-frames", type=int, default=80,
                    help="skip recorded events with more frames than this")
    ap.add_argument("--work", type=Path, help="folder for the simulated node; default: temporary")
    ap.add_argument("--keep", action="store_true", help="keep the simulated node's folder")
    a = ap.parse_args()

    picked = recorded_events(a.source, max(a.events, 8), a.max_frames)
    if len(picked) < 8:
        print(f"need at least 8 recorded events under {a.source}/events; found {len(picked)}")
        return 2
    work = a.work or Path(tempfile.mkdtemp(prefix="polo-sim-"))
    work.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work / "node", ignore_errors=True)
    node = Node(work, a.hub, a.token)
    report = Report()
    # The last five are kept back for the awkward cases; the rest is the normal run.
    normal, (twice, cut, broken, after_broken, outage) = picked[:-5], picked[-5:]
    print(f"simulated camera in {node.data}, {len(picked)} recorded events from {a.source}")

    # -- the token ----------------------------------------------------------
    report.section("Token")
    status, answer = node.hub.request("GET", "/api/v1/ping")
    if not report.check("the hub accepts the token", status == 200,
                        f"{status} {answer.get('device') or answer.get('error')}"):
        print("\nNothing else can be tested without a working token.")
        return 1
    device = answer["device"]
    status, _ = uploader.Hub(a.hub, a.token + "x").request("GET", "/api/v1/ping")
    report.check("a wrong token is refused with 401", status == 401, str(status))
    status, _ = uploader.Hub(a.hub, "").request("POST", "/api/v1/heartbeat")
    report.check("no token is refused with 401", status == 401, str(status))

    # -- a normal run -------------------------------------------------------
    report.section(f"First run: {len(normal)} closed events, one still open")
    names = [node.add(folder) for folder in normal]
    open_name = node.add(outage, suffix=".open")       # capture.py is still writing this one
    beats = sorted((a.source / "heartbeat").glob("*/*.jpg"))
    if beats:
        (node.data / "heartbeat" / beats[-1].parent.name).mkdir(parents=True)
        shutil.copy(beats[-1], node.data / "heartbeat" / beats[-1].parent.name / beats[-1].name)
    up = node.uploader()
    started = time.monotonic()
    wait = up.step()
    took = time.monotonic() - started
    up.state.save()
    report.check("every closed event was stored", (up.sent, up.already, up.set_aside)
                 == (len(names), 0, 0),
                 f"{up.sent} stored, {up.already} already there, {up.set_aside} set aside, "
                 f"{took:.1f} s")
    report.check("in order, oldest first", up.state.through == max(names), up.state.through)
    report.check("the open event was left alone",
                 (node.data / "events" / (open_name + ".open") / "event.json").exists()
                 and up.pending() == [])
    report.check("the next look is a normal poll, not a retry", wait == up.poll_s, f"{wait} s")
    report.check("a heartbeat with a picture went out" if beats else "a heartbeat went out",
                 up.next_heartbeat > 0 and (not beats or bool(up.heartbeat_sent)))

    report.section("Second run with the state file")
    counting = CountingHub(node.hub)
    up = node.uploader(hub=counting)
    up.step()
    report.check("no event is sent again", counting.uploads == 0 and up.sent == up.already == 0,
                 f"{counting.uploads} uploads")

    report.section("The node forgets what it sent (state file lost)")
    (node.data / "uploader-state.json").unlink()
    up = node.uploader()
    up.step()
    up.state.save()
    report.check("everything is offered again and the hub has it all already",
                 (up.sent, up.already, up.set_aside) == (0, len(names), 0),
                 f"{up.sent} stored, {up.already} already there")

    # -- the same event twice ----------------------------------------------
    report.section("The same event sent twice")
    name = node.add(twice)
    status1, first = node.send(name)
    status2, second = node.send(name)
    report.check("first time: 201 stored", (status1, first.get("status")) == (201, "stored"),
                 f"{status1} {first.get('status') or first.get('error')}")
    report.check("second time: 200 already_stored, the same event",
                 (status2, second.get("status")) == (200, "already_stored")
                 and second.get("event_id") == first.get("event_id"),
                 f"{status2} {second.get('status') or second.get('error')}, "
                 f"event {first.get('event_id')} / {second.get('event_id')}")

    # -- an upload cut off halfway ----------------------------------------
    report.section("An upload cut off halfway, then tried again")
    name = node.add(cut)
    body, content_type = node.request(name)
    for fraction in (0.02, 0.5, 0.98):
        sent = cut_off_upload(a.hub, a.token, body, content_type, fraction)
        status, answer = node.hub.request("GET", "/api/v1/ping")
        report.check(f"connection dropped after {sent} of {len(body)} bytes: the hub still answers",
                     status == 200, str(status))
    status1, first = node.send(name)
    report.check("the retry stores it as new (nothing was kept from the cut-off tries)",
                 (status1, first.get("status")) == (201, "stored"),
                 f"{status1} {first.get('status') or first.get('error')}")
    status2, second = node.send(name)
    report.check("and once only", (status2, second.get("status")) == (200, "already_stored")
                 and second.get("event_id") == first.get("event_id"), f"{status2}")

    # -- a broken frame -----------------------------------------------------
    report.section("An event with a broken frame, followed by a good one")
    bad = node.add(broken)
    good = node.add(after_broken)
    frame = sorted((node.data / "events" / bad).glob("f_*.jpg"))[0]
    whole = frame.read_bytes()
    frame.write_bytes(whole[:len(whole) // 3])             # the card went bad
    up = node.uploader()
    up.step()
    up.state.save()
    report.check("the broken event is set aside with the hub's reason",
                 bad in up.state.rejected and frame.name in up.state.rejected.get(bad, ""),
                 up.state.rejected.get(bad, "not set aside")[:90])
    report.check("the event after it still went through", up.sent == 1 and up.state.through == good,
                 f"{up.sent} stored")
    frame.write_bytes(whole)
    again = node.uploader()
    again.retry = set(again.state.rejected)                # --retry-rejected
    again.step()
    again.state.save()
    report.check("once repaired, --retry-rejected gets it stored (so nothing of it was kept before)",
                 again.sent == 1 and again.state.rejected == {}, f"{again.sent} stored")

    # -- requests no real node would make ---------------------------------
    report.section("Requests the hub must refuse")
    body, content_type = node.request(good)
    for what, changed in (
            ("a folder name that climbs out", body.replace(good.encode(), b"../../etc/passwd", 1)),
            ("a frame that is not listed",
             body.replace(b'filename="f_0000.jpg"', b'filename="f_9999.jpg"', 1)),
            ("a frame name with a path",
             body.replace(b'filename="f_0000.jpg"', b'filename="../f_0000.jpg"', 1))):
        status, answer = node.hub.request("POST", "/api/v1/events", changed, content_type)
        report.check(f"{what}: 400", status == 400, f"{status} {answer.get('error', '')[:70]}")

    # -- the hub is unreachable -------------------------------------------
    report.section("The hub is unreachable, then back")
    (node.data / "events" / (open_name + ".open")).rename(node.data / "events" / open_name)
    with socket.socket() as placeholder:                   # a port where nothing listens
        placeholder.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{placeholder.getsockname()[1]}"
    up = node.uploader(hub=uploader.Hub(dead, a.token, timeout=3))
    waits = [up.step() for _ in range(4)]
    report.check("it waits longer after each failed try", waits == [5.0, 15.0, 30.0, 60.0],
                 f"{waits} s")
    report.check("and marks nothing as sent", up.sent == 0 and up.pending() == [open_name]
                 and up.state.rejected == {})
    up = node.uploader()
    wait = up.step()
    up.state.save()
    report.check("when the hub answers again the waiting event is stored",
                 up.sent == 1 and up.pending() == [] and wait == up.poll_s, f"{up.sent} stored")

    # -- heartbeat ----------------------------------------------------------
    report.section("Heartbeat")
    status, answer = node.hub.request("POST", "/api/v1/heartbeat")
    report.check("an empty heartbeat is accepted", status == 200 and answer.get("ok") is True,
                 str(status))
    status, answer = node.hub.request("POST", "/api/v1/heartbeat", b"not a picture", "image/jpeg")
    report.check("a heartbeat picture that is no JPEG is refused with 400", status == 400,
                 f"{status} {answer.get('error', '')[:70]}")

    total = len(names) + 5
    print(f"\n{report.checks} checks, {report.failed} failed. Camera {device.get('id')} "
          f"({device.get('name')}) should now have exactly {total} events on the hub.")
    if a.keep or a.work:
        print(f"The simulated node is in {node.data}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if report.failed else 0


class CountingHub:
    """Passes requests on and counts the event uploads among them."""

    def __init__(self, hub):
        self.hub, self.url, self.uploads = hub, hub.url, 0

    def request(self, method, path, body=None, content_type=None):
        self.uploads += path == "/api/v1/events"
        return self.hub.request(method, path, body, content_type)


if __name__ == "__main__":
    sys.exit(main())
