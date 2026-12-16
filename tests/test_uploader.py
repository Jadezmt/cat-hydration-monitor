"""Tests for pi/uploader.py: which events it sends and in what order, what it
remembers, how it waits when the hub is away, and (against the real API, in
this process) that a camera's events arrive on the hub exactly once."""

import ast
import io
import json
import sys
import time
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pi"))
import uploader  # noqa: E402

from polo import db, devices, ingest  # noqa: E402
from polo.web import api  # noqa: E402
from polo.web.app import create_app  # noqa: E402

NOW = datetime(2026, 12, 15, 14, 0, 0).timestamp()
T0 = datetime(2026, 12, 15, 9, 0, 0).astimezone()


def jpeg(color=(90, 120, 150)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(out, "JPEG")
    return out.getvalue()


def make_event(data_dir, start=T0, n=3, suffix="", meta_text=None):
    """An event folder the way pi/capture.py writes it. Returns its name."""
    name = start.strftime("%Y-%m-%d/%H%M%S")
    folder = data_dir / "events" / (name + suffix)
    folder.mkdir(parents=True)
    frames = []
    for i in range(n):
        (folder / f"f_{i:04d}.jpg").write_bytes(jpeg((10 * i, 120, 150)))
        frames.append({"file": f"f_{i:04d}.jpg", "score": 0.02,
                       "time": (start + timedelta(seconds=i * 0.5)).isoformat(timespec="milliseconds")})
    meta = {"start": frames[0]["time"], "closed_by": "quiet", "peak_score": 0.02,
            "end": (start + timedelta(seconds=n * 0.5)).isoformat(timespec="milliseconds"),
            "frames": frames}
    (folder / "event.json").write_text(json.dumps(meta, indent=1) if meta_text is None
                                       else meta_text)
    return name


class Clock:
    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now


class FakeHub:
    """A hub that answers from a script. `events` maps an event name to the
    (status, answer) it gets; anything else is stored."""

    url = "http://hub.test"

    def __init__(self):
        self.calls = []            # (method, path, event name or None)
        self.down = False
        self.ping = (200, {"ok": True, "device": {"id": 7, "name": "Bedroom"}, "time": NOW})
        self.events = {}
        self.have = set()
        self.heartbeats = []       # the body of each heartbeat

    def request(self, method, path, body=None, content_type=None):
        if self.down:
            self.calls.append((method, path, None))
            raise uploader.HubError("ConnectionRefusedError: nobody home")
        if path == "/api/v1/ping":
            self.calls.append((method, path, None))
            return self.ping
        if path == "/api/v1/heartbeat":
            self.calls.append((method, path, None))
            self.heartbeats.append(body)
            return 200, {"ok": True, "time": NOW, "frame_stored": body is not None}
        name = body.split(b'name="name"\r\n\r\n', 1)[1].split(b"\r\n", 1)[0].decode()
        self.calls.append((method, path, name))
        answer = self.events.get(name)
        if isinstance(answer, list):                 # a different answer each time
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, Exception):
            raise answer
        if answer is not None:
            return answer
        if name in self.have:
            return 200, {"ok": True, "status": "already_stored"}
        self.have.add(name)
        return 201, {"ok": True, "status": "stored"}

    def uploads(self):
        return [name for _, path, name in self.calls if path == "/api/v1/events"]


@pytest.fixture
def node(tmp_path):
    data = tmp_path / "node"
    data.mkdir()
    return data


def make_uploader(node, hub, clock=None, **kwargs):
    return uploader.Uploader(hub, node, uploader.State(node / "uploader-state.json"),
                             clock=clock or Clock(), **kwargs)


# --- what the node needs -----------------------------------------------------

def test_the_uploader_needs_only_the_standard_library():
    """A capture node has no virtualenv: nothing but Python itself."""
    tree = ast.parse((Path(uploader.__file__)).read_text())
    modules = set()
    for node_ in ast.walk(tree):
        if isinstance(node_, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node_.names)
        elif isinstance(node_, ast.ImportFrom):
            assert node_.level == 0
            modules.add(node_.module.split(".")[0])
    assert modules - {"__future__"} <= set(sys.stdlib_module_names)
    assert not modules & {"PIL", "httpx", "requests", "polo"}


# --- which events, in what order ---------------------------------------------

def test_closed_events_are_sent_oldest_first_and_open_ones_never(node):
    third = make_event(node, T0 + timedelta(hours=3))
    first = make_event(node, T0 - timedelta(days=2))
    second = make_event(node, T0)
    make_event(node, T0 + timedelta(hours=4), suffix=".open")
    (node / "events" / "notes.txt").write_text("not a day")
    (node / "events" / "2026-12-15" / "tmp").mkdir()
    hub = FakeHub()
    up = make_uploader(node, hub)
    assert up.pending() == [first, second, third]
    assert up.step() == uploader.POLL_S
    assert hub.uploads() == [first, second, third]
    assert (up.sent, up.already, up.set_aside) == (3, 0, 0)
    assert up.state.through == third and up.pending() == []

    # The open one is sent once capture.py has closed it.
    open_dir = next((node / "events" / "2026-12-15").glob("*.open"))
    assert (open_dir / "event.json").exists()            # untouched
    open_dir.rename(open_dir.with_suffix(""))
    up.step()
    assert hub.uploads()[-1] == "2026-12-15/130000" and len(hub.uploads()) == 4


def test_the_request_is_what_the_hub_expects(node):
    name = make_event(node, n=2)
    up = make_uploader(node, FakeHub())
    body, content_type = up.load(name)
    assert content_type.startswith("multipart/form-data; boundary=")
    boundary = content_type.split("boundary=")[1].encode()
    parts = body.split(b"--" + boundary)
    assert parts[0] == b"" and parts[-1] == b"--\r\n" and len(parts) == 6
    assert parts[1] == b'\r\nContent-Disposition: form-data; name="name"\r\n\r\n' \
        + name.encode() + b"\r\n"
    meta = (node / "events" / name / "event.json").read_bytes()
    assert parts[2] == b'\r\nContent-Disposition: form-data; name="meta"\r\n\r\n' + meta + b"\r\n"
    assert parts[3] == (b'\r\nContent-Disposition: form-data; name="frames"; '
                        b'filename="f_0000.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
                        + (node / "events" / name / "f_0000.jpg").read_bytes() + b"\r\n")


def test_an_event_that_cannot_be_an_upload_is_set_aside_without_asking_the_hub(node):
    broken = make_event(node, T0, meta_text="{ not json")
    no_frames = make_event(node, T0 + timedelta(minutes=1), meta_text='{"frames": []}')
    missing = make_event(node, T0 + timedelta(minutes=2))
    (node / "events" / missing / "f_0001.jpg").unlink()
    odd = make_event(node, T0 + timedelta(minutes=3),
                     meta_text=json.dumps({"frames": [{"file": "../secret.jpg", "time": "x"}]}))
    good = make_event(node, T0 + timedelta(minutes=4))
    hub = FakeHub()
    up = make_uploader(node, hub)
    up.step()
    assert hub.uploads() == [good]                         # the bad ones did not hold it up
    assert set(up.state.rejected) == {broken, no_frames, missing, odd}
    assert "event.json" in up.state.rejected[broken]
    assert "f_0001.jpg" in up.state.rejected[missing]
    assert up.pending() == []
    for name in (broken, no_frames, missing, odd):         # nothing is deleted
        assert (node / "events" / name).is_dir()


def test_events_larger_than_the_hub_takes_are_not_sent(node):
    name = make_event(node, n=3)
    hub = FakeHub()
    hub.ping = (200, {"device": {"id": 7}, "limits": {"max_frames": 2, "max_frame_bytes": 10 ** 6,
                                                      "max_event_bytes": 10 ** 7}})
    up = make_uploader(node, hub)
    up.step()
    assert hub.uploads() == [] and "3 frames" in up.state.rejected[name]


# --- the hub's answers -------------------------------------------------------

def test_an_event_the_hub_refuses_is_set_aside_and_the_rest_goes_on(node):
    a = make_event(node, T0)
    b = make_event(node, T0 + timedelta(minutes=1))
    c = make_event(node, T0 + timedelta(minutes=2))
    hub = FakeHub()
    hub.events[b] = (400, {"error": "Frame f_0001.jpg is not a complete JPEG image."})
    up = make_uploader(node, hub)
    assert up.step() == uploader.POLL_S
    assert hub.uploads() == [a, b, c]
    assert up.state.rejected == {b: "400: Frame f_0001.jpg is not a complete JPEG image."}
    assert (up.sent, up.set_aside) == (2, 1)
    up.step()
    assert hub.uploads() == [a, b, c]                      # not offered again by itself
    assert (node / "events" / b).is_dir()


def test_already_stored_counts_as_done(node):
    a = make_event(node, T0)
    hub = FakeHub()
    hub.have.add(a)
    up = make_uploader(node, hub)
    up.step()
    assert (up.sent, up.already) == (0, 1)
    assert up.state.through == a and up.state.confirmed == {"2026-12-15": NOW}


def test_a_wrong_token_stops_everything_until_it_is_accepted(node):
    a = make_event(node, T0)
    hub = FakeHub()
    hub.ping = (401, {"error": "Missing or wrong camera token."})
    up = make_uploader(node, hub)
    waits = [up.step() for _ in range(3)]
    assert waits == [5.0, 15.0, 30.0]
    assert hub.uploads() == [] and up.state.through == "" and up.state.rejected == {}
    hub.ping = (403, {"error": "This camera is switched off on the hub."})
    assert up.step() == 60.0
    hub.ping = FakeHub().ping                              # the admin switched it on again
    assert up.step() == uploader.POLL_S
    assert hub.uploads() == [a]


def test_a_token_refused_in_the_middle_of_a_backlog(node):
    a = make_event(node, T0)
    b = make_event(node, T0 + timedelta(minutes=1))
    hub = FakeHub()
    hub.events[b] = (403, {"error": "This camera is switched off on the hub."})
    up = make_uploader(node, hub)
    assert up.step() == 5.0
    assert up.state.through == a and up.state.rejected == {}     # b is still owed
    del hub.events[b]
    up.step()
    assert hub.uploads() == [a, b, b]


def test_something_else_answering_at_the_hubs_address_is_not_trusted(node):
    make_event(node)
    hub = FakeHub()
    hub.ping = (200, {"hello": "I am a router's admin page"})
    up = make_uploader(node, hub)
    assert up.step() == 5.0 and hub.uploads() == []
    hub.ping = (404, {"error": "Not Found"})
    assert up.step() == 15.0 and hub.uploads() == []


# --- the hub is away ---------------------------------------------------------

def test_retries_wait_longer_and_longer_and_nothing_is_lost(node):
    a = make_event(node, T0)
    b = make_event(node, T0 + timedelta(minutes=1))
    hub = FakeHub()
    hub.down = True
    up = make_uploader(node, hub)
    waits = [up.step() for _ in range(8)]
    assert waits == [5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 300.0, 300.0]
    assert up.state.through == "" and up.state.rejected == {}
    assert len(hub.calls) == 8                             # one ping per try, no hammering
    hub.down = False
    assert up.step() == uploader.POLL_S
    assert hub.uploads() == [a, b] and up.failures == 0
    hub.down = True                                        # and the delays start small again
    make_event(node, T0 + timedelta(minutes=2))
    assert up.step() == 5.0


def test_the_hub_going_away_mid_backlog_keeps_what_was_sent(node):
    names = [make_event(node, T0 + timedelta(minutes=i)) for i in range(4)]
    hub = FakeHub()
    hub.events[names[2]] = [uploader.HubError("timed out"), None]
    up = make_uploader(node, hub)

    def ping_fails_too(method, path, body=None, content_type=None, real=hub.request):
        if path == "/api/v1/ping" and names[2] in hub.uploads():
            raise uploader.HubError("timed out")
        return real(method, path, body, content_type)

    hub.request = ping_fails_too
    assert up.step() == 5.0
    assert hub.uploads() == names[:3] and up.state.through == names[1]
    assert up.strikes == {}                                # the hub was away: not the event's fault
    hub.request = FakeHub.request.__get__(hub)
    hub.events[names[2]] = None
    assert up.step() == uploader.POLL_S
    assert hub.uploads() == names[:3] + names[2:]
    assert up.state.through == names[3] and up.state.rejected == {}


def test_an_event_the_hub_keeps_choking_on_is_set_aside_after_a_few_tries(node):
    bad = make_event(node, T0)
    good = make_event(node, T0 + timedelta(minutes=1))
    hub = FakeHub()
    hub.events[bad] = (500, {"error": "Internal Server Error"})
    up = make_uploader(node, hub)
    for attempt in range(1, uploader.MAX_STRIKES):
        assert up.step() > 0
        assert up.strikes == {bad: attempt} and up.state.rejected == {}
        assert good not in hub.uploads()                   # order is kept while it is retried
    up.step()
    assert "failed 5 times" in up.state.rejected[bad]
    assert hub.uploads()[-1] == good and up.state.through == good
    assert (node / "events" / bad).is_dir()


def test_a_full_hub_is_never_the_events_fault(node):
    a = make_event(node, T0)
    hub = FakeHub()
    hub.events[a] = (507, {"error": "The hub's disk is too full to store more events."})
    up = make_uploader(node, hub)
    for _ in range(uploader.MAX_STRIKES + 3):
        assert up.step() >= 5.0
    assert up.strikes == {} and up.state.rejected == {} and up.state.through == ""
    del hub.events[a]
    up.step()
    assert up.state.through == a


def test_retry_rejected_offers_them_again_and_keeps_them_listed_until_taken(node):
    a = make_event(node, T0)
    b = make_event(node, T0 + timedelta(minutes=1))
    hub = FakeHub()
    hub.events[a] = (400, {"error": "no"})
    up = make_uploader(node, hub)
    up.step()
    up.state.save()
    assert up.state.rejected == {a: "400: no"} and up.state.through == b

    hub.events[a] = (500, {"error": "boom"})               # the retry fails for another reason
    again = make_uploader(node, hub)
    again.retry = set(again.state.rejected)                # what --retry-rejected does
    assert again.pending() == [a]
    again.step()
    assert a in again.state.rejected and again.pending() == [a]
    del hub.events[a]
    again.step()
    assert again.state.rejected == {} and again.state.through == b
    assert again.pending() == []


# --- what it remembers -------------------------------------------------------

def test_the_state_file_is_written_rarely(node):
    clock = Clock()
    hub = FakeHub()
    up = make_uploader(node, hub, clock)
    state_file = node / "uploader-state.json"
    for i in range(20):                                    # 20 events over 20 x 10 seconds
        make_event(node, T0 + timedelta(minutes=i))
        up.step()
        clock.now += 10
    assert len(hub.uploads()) == 20
    assert up.state.writes == 0 and not state_file.exists()
    clock.now = NOW + uploader.SAVE_EVERY_S                # 5 minutes after the first one
    up.step()
    assert up.state.writes == 1
    saved = json.loads(state_file.read_text())
    assert saved["through"] == up.state.through and saved["target"] == "http://hub.test#7"
    # Nothing new: no more writes, however long it runs.
    for _ in range(50):
        clock.now += 60
        up.step()
    assert up.state.writes == 1
    assert sorted(p.name for p in node.iterdir()) == ["events", "uploader-state.json"]


def test_a_restart_goes_on_where_it_stopped(node):
    a = make_event(node, T0)
    hub = FakeHub()
    up = make_uploader(node, hub)
    up.step()
    up.state.save()                                        # what run() does on SIGTERM
    b = make_event(node, T0 + timedelta(minutes=1))
    again = make_uploader(node, hub)
    assert again.state.through == a and again.pending() == [b]
    again.step()
    assert hub.uploads() == [a, b]


def test_a_lost_or_broken_state_file_only_costs_sending_again(node):
    a = make_event(node, T0)
    b = make_event(node, T0 + timedelta(minutes=1))
    hub = FakeHub()
    up = make_uploader(node, hub)
    up.step()
    up.state.save()
    for wreck in (None, "", "{ half a fi", '{"version": 99}', '{"version": 1, "through": "../x"}',
                  "[]"):
        if wreck is None:
            (node / "uploader-state.json").unlink()
        else:
            (node / "uploader-state.json").write_text(wreck)
        again = make_uploader(node, hub)
        assert again.state.through == ""
        again.step()
        assert (again.sent, again.already) == (0, 2)       # the hub had them; nothing doubled
        again.state.save()
    assert hub.have == {a, b}


def test_a_different_hub_or_camera_starts_over(node):
    a = make_event(node, T0)
    hub = FakeHub()
    up = make_uploader(node, hub)
    up.step()
    up.state.save()
    other = FakeHub()                                      # a hub that was set up afresh
    other.ping = (200, {"device": {"id": 2, "name": "Bedroom"}, "time": NOW})
    again = make_uploader(node, other)
    again.step()
    assert other.uploads() == [a] and again.state.target == "http://hub.test#2"


def test_a_clock_that_differs_from_the_hubs_is_reported_once(node, caplog):
    hub = FakeHub()
    hub.ping = (200, {"device": {"id": 7}, "time": NOW + 3600})
    up = make_uploader(node, hub, heartbeat_min=0)
    with caplog.at_level("WARNING", logger="uploader"):
        up.step()
        up.connected = False
        up.step()
    assert [r.message for r in caplog.records if "clock" in r.message] == [
        "this Pi's clock differs from the hub's by -3600 s; event times will be off by that much"]


# --- heartbeat ---------------------------------------------------------------

def test_heartbeat_every_few_minutes_with_each_new_picture_once(node):
    clock = Clock()
    hub = FakeHub()
    up = make_uploader(node, hub, clock)
    up.step()
    assert hub.heartbeats == [None]                        # no picture yet: still a sign of life
    beat = node / "heartbeat" / "2026-12-15"
    beat.mkdir(parents=True)
    (beat / "135000.jpg").write_bytes(b"older")
    (beat / "140000.jpg").write_bytes(b"newest")
    clock.now += 60
    up.step()
    assert len(hub.heartbeats) == 1                        # not due yet
    clock.now += 240
    up.step()
    assert hub.heartbeats[1:] == [b"newest"]
    clock.now += 300
    up.step()
    assert hub.heartbeats[2:] == [None]                    # the hub has that picture already
    (node / "heartbeat" / "2026-12-16").mkdir()
    (node / "heartbeat" / "2026-12-16" / "000500.jpg").write_bytes(b"next day")
    clock.now += 300
    up.step()
    assert hub.heartbeats[3:] == [b"next day"]
    assert make_uploader(node, FakeHub(), heartbeat_min=0).step() == uploader.POLL_S


def test_heartbeat_can_be_switched_off(node):
    hub = FakeHub()
    make_uploader(node, hub, heartbeat_min=0).step()
    assert hub.heartbeats == []


# --- deleting what the hub has -----------------------------------------------

def test_nothing_is_deleted_unless_asked(node):
    clock = Clock()
    a = make_event(node, T0)
    up = make_uploader(node, FakeHub(), clock)
    up.step()
    clock.now += 400 * 86400
    up.step()
    assert (node / "events" / a / "event.json").exists()


def test_confirmed_events_are_deleted_some_days_after_the_confirmation(node):
    clock = Clock()
    old = make_event(node, T0 - timedelta(days=30))            # recorded long ago, sent only now
    sent = make_event(node, T0)
    refused = make_event(node, T0 + timedelta(minutes=1))
    still_open = make_event(node, T0 + timedelta(minutes=2), suffix=".open")
    for day in ("2026-11-01", "2026-12-15"):
        (node / "heartbeat" / day).mkdir(parents=True)
        (node / "heartbeat" / day / "120000.jpg").write_bytes(b"x")
    hub = FakeHub()
    hub.events[refused] = (400, {"error": "no"})
    up = make_uploader(node, hub, clock, delete_after_days=7)
    up.step()
    assert up.state.confirmed == {"2026-11-15": NOW, "2026-12-15": NOW}

    def on_disk():
        return sorted(str(p.relative_to(node / "events")) for p in (node / "events").glob("*/*"))

    everything = on_disk()
    # 30 days old, but confirmed only today: it stays.
    clock.now = NOW + 6.9 * 86400
    up.step()
    assert on_disk() == everything
    assert not (node / "heartbeat" / "2026-11-01").exists()    # heartbeat frames go by their age
    assert (node / "heartbeat" / "2026-12-15").exists()

    late = make_event(node, T0 + timedelta(days=6))            # sent at day 6.9
    up.step()
    clock.now = NOW + 7.1 * 86400
    up.step()
    # Gone: what the hub confirmed a week ago. Kept: the refused one, the open
    # one, and the one confirmed only a moment ago.
    assert on_disk() == sorted(["2026-12-15/" + refused[11:], "2026-12-15/" + still_open[11:] + ".open",
                                late])
    assert old not in on_disk() and sent not in on_disk()
    assert not (node / "events" / "2026-11-15").exists()       # the emptied day folder too
    clock.now += 3600
    up.step()                                                  # and then its entry in the state
    assert set(up.state.confirmed) == {"2026-12-15", "2026-12-21"}


def test_events_not_yet_sent_are_never_deleted(node):
    clock = Clock()
    a = make_event(node, T0)
    hub = FakeHub()
    up = make_uploader(node, hub, clock, delete_after_days=1)
    up.step()
    b = make_event(node, T0 + timedelta(hours=1))              # same day, recorded while the hub is away
    hub.down = True
    clock.now += 2 * 86400
    up.step()
    assert not (node / "events" / a).exists()
    assert (node / "events" / b / "event.json").exists()


# --- the HTTP client ---------------------------------------------------------

def test_hub_request_turns_every_kind_of_failure_into_an_answer_or_a_hub_error(monkeypatch):
    hub = uploader.Hub("http://192.0.2.1:8000/", "polo_secret")
    seen = {}

    class Reply:
        status = 201

        def read(self, n):
            return b'{"status": "stored"}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opened(req, timeout):
        seen.update(url=req.full_url, method=req.get_method(), headers=dict(req.header_items()),
                    body=req.data, timeout=timeout)
        return Reply()

    monkeypatch.setattr(hub._opener, "open", opened)
    assert hub.request("POST", "/api/v1/events", b"abc", "multipart/form-data; boundary=x") == (
        201, {"status": "stored"})
    assert seen["url"] == "http://192.0.2.1:8000/api/v1/events" and seen["method"] == "POST"
    assert seen["headers"]["Authorization"] == "Bearer polo_secret"
    assert seen["headers"]["Content-type"] == "multipart/form-data; boundary=x"
    assert seen["body"] == b"abc" and seen["timeout"] == uploader.TIMEOUT_S

    def refused(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {},
                                     io.BytesIO(b'{"error": "Missing or wrong camera token."}'))

    monkeypatch.setattr(hub._opener, "open", refused)
    assert hub.request("GET", "/api/v1/ping") == (401, {"error": "Missing or wrong camera token."})

    def html_error(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 502, "Bad Gateway", {},
                                     io.BytesIO(b"<html>Bad Gateway</html>"))

    monkeypatch.setattr(hub._opener, "open", html_error)
    assert hub.request("GET", "/api/v1/ping") == (502, {"error": "<html>Bad Gateway</html>"})

    for failure in (urllib.error.URLError("no route to host"), TimeoutError("timed out"),
                    ConnectionResetError(54, "reset"), BrokenPipeError(32, "broken pipe"),
                    uploader.http.client.RemoteDisconnected("closed")):
        def fail(req, timeout, failure=failure):
            raise failure
        monkeypatch.setattr(hub._opener, "open", fail)
        with pytest.raises(uploader.HubError):
            hub.request("GET", "/api/v1/ping")


def test_command_line_needs_a_hub_and_a_token(node, monkeypatch, capsys):
    for name in ("POLO_HUB", "POLO_TOKEN", "POLO_TOKEN_FILE"):
        monkeypatch.delenv(name, raising=False)
    for argv in ([], ["--hub", "http://192.0.2.1:8000"], ["--token", "polo_x"],
                 ["--hub", "192.0.2.1:8000", "--token", "polo_x"]):
        with pytest.raises(SystemExit) as stop:
            uploader.main(argv + ["--data", str(node)])
        assert stop.value.code == 2
    capsys.readouterr()
    token_file = node / "token"
    token_file.write_text("polo_from_file\n")
    args = type("A", (), {"token": "", "token_file": str(token_file)})
    assert uploader.read_token(args) == "polo_from_file"
    assert sorted(p.name for p in node.iterdir()) == ["token"]     # refused before writing a thing


# --- against the real API ----------------------------------------------------

class AppHub:
    """pi/uploader.py's Hub, but speaking to the site inside this process."""

    url = "http://hub.test"

    def __init__(self, client, token):
        self.client, self.token, self.down, self.requests = client, token, False, 0

    def request(self, method, path, body=None, content_type=None):
        if self.down:
            raise uploader.HubError("ConnectionRefusedError")
        self.requests += 1
        headers = {"Authorization": f"Bearer {self.token}"}
        if body is not None:
            headers["Content-Type"] = content_type
        r = self.client.request(method, path, content=body, headers=headers)
        try:
            answer = r.json()
        except ValueError:
            answer = {"error": r.text[:200]}
        return r.status_code, answer


@pytest.fixture
def site(tmp_path, monkeypatch):
    ingest._seen.clear()
    monkeypatch.setattr(api, "_free_bytes", lambda path: 50_000_000_000)
    data = tmp_path / "hub"
    data.mkdir()
    app = create_app(db_path=data / "polo.db", data_dir=data, ollama_url="http://127.0.0.1:9")
    conn = db.connect(data / "polo.db")
    device_id, token = devices.register(conn, "Bedroom camera")
    client = TestClient(app, raise_server_exceptions=False)

    class S:
        pass

    s = S()
    s.data, s.conn, s.device_id, s.token, s.client = data, conn, device_id, token, client
    s.hub = AppHub(client, token)
    yield s
    conn.close()
    app.state.pool.close()


def now_clock():
    return Clock(time.time())


def recent(minutes_ago):
    return (datetime.now() - timedelta(minutes=minutes_ago)).replace(microsecond=0).astimezone()


def test_a_nodes_events_arrive_on_the_hub_exactly_once(node, site):
    names = [make_event(node, recent(60 - 5 * i), n=3) for i in range(4)]
    make_event(node, recent(1), suffix=".open")
    beat = node / "heartbeat" / datetime.now().strftime("%Y-%m-%d")
    beat.mkdir(parents=True)
    (beat / "120000.jpg").write_bytes(jpeg((1, 2, 3)))

    up = make_uploader(node, site.hub, now_clock())
    assert up.step() == uploader.POLL_S
    assert (up.sent, up.already, up.set_aside) == (4, 0, 0)
    rows = site.conn.execute("SELECT * FROM events ORDER BY start_ts").fetchall()
    assert [r["path"] for r in rows] == [f"devices/{site.device_id}/events/{n}" for n in names]
    assert {r["device_id"] for r in rows} == {site.device_id}
    for name in names:                                         # byte for byte what the node has
        for f in (node / "events" / name).iterdir():
            assert (site.data / "devices" / str(site.device_id) / "events" / name / f.name
                    ).read_bytes() == f.read_bytes()
    assert devices.heartbeat_file(site.data, site.device_id).read_bytes() == jpeg((1, 2, 3))
    device = devices.get(site.conn, site.device_id)
    assert device["last_seen_ts"] is not None
    assert device["last_event_ts"] == pytest.approx(rows[-1]["start_ts"])

    # The node forgets everything (its state file is lost) and sends it all again.
    forgetful = make_uploader(node, site.hub, now_clock())
    forgetful.step()
    assert (forgetful.sent, forgetful.already) == (0, 4)
    assert site.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 4
    assert not list(site.data.rglob("*.part")) and not list(site.data.rglob("*.open"))
    # The worker's scan finds nothing to add either.
    assert ingest.scan(site.conn, site.data) == 0


def test_a_hub_that_is_away_gets_everything_when_it_is_back(node, site):
    a = make_event(node, recent(30))
    site.hub.down = True
    up = make_uploader(node, site.hub, now_clock())
    assert [up.step(), up.step()] == [5.0, 15.0]
    b = make_event(node, recent(20))
    site.hub.down = False
    assert up.step() == uploader.POLL_S
    assert [r["path"].split("/events/")[1] for r in site.conn.execute(
        "SELECT path FROM events ORDER BY start_ts")] == [a, b]


def test_a_frame_the_hub_rejects_sets_only_that_event_aside(node, site):
    good = make_event(node, recent(30))
    bad = make_event(node, recent(20))
    (node / "events" / bad / "f_0001.jpg").write_bytes(b"this is not a picture")
    later = make_event(node, recent(10))
    up = make_uploader(node, site.hub, now_clock())
    up.step()
    assert [r["path"].split("/events/")[1] for r in site.conn.execute(
        "SELECT path FROM events ORDER BY start_ts")] == [good, later]
    assert list(up.state.rejected) == [bad] and "f_0001.jpg" in up.state.rejected[bad]
    assert not (site.data / "devices" / str(site.device_id) / "events" / bad).exists()


def test_a_switched_off_camera_keeps_its_events_until_it_is_switched_on(node, site):
    a = make_event(node, recent(30))
    devices.set_enabled(site.conn, site.device_id, False)
    up = make_uploader(node, site.hub, now_clock())
    assert up.step() == 5.0 and "403" in up.last_trouble
    assert site.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
    assert up.state.rejected == {} and up.pending() == [a]
    devices.set_enabled(site.conn, site.device_id, True)
    assert up.step() == uploader.POLL_S
    assert site.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1


def test_an_idle_node_costs_the_hub_no_database_writes(node, site):
    make_event(node, recent(30))
    clock = now_clock()
    up = make_uploader(node, site.hub, clock)
    up.step()
    watcher = db.connect(site.data / "polo.db")
    before = watcher.execute("PRAGMA data_version").fetchone()[0]
    asked = site.hub.requests
    for _ in range(10):                                        # 10 polls, 15 s apart
        clock.now += uploader.POLL_S
        up.step()
    assert site.hub.requests == asked                          # it did not even ask
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == before
    watcher.close()
