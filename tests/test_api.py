"""Tests for the cameras' API (/api/v1): who may call it, what an upload must
look like, that an event is stored exactly once, and that nothing half-stored
is ever left behind."""

import io
import json
import os
import re
import time
from datetime import datetime, timedelta

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from PIL import Image

from polo import auth, db, devices, ingest
from polo.web import api
from polo.web.app import create_app

T0 = (datetime.now() - timedelta(hours=2)).replace(microsecond=250000).astimezone()
ADMIN = ("jade", "correct horse battery")


def jpeg(color=(90, 120, 150), size=(32, 24)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "JPEG")
    return out.getvalue()


def make_event(start=T0, n=4, name=None, **meta_changes):
    """An event the way pi/capture.py leaves it: (name, event.json text,
    [(frame file name, content)])."""
    frames = [{"file": f"f_{i:04d}.jpg",
               "time": (start + timedelta(seconds=i * 0.5)).isoformat(timespec="milliseconds"),
               "score": round(0.01 * i, 4)} for i in range(n)]
    meta = {"start": frames[0]["time"] if frames else start.isoformat(),
            "end": (start + timedelta(seconds=n * 0.5)).isoformat(timespec="milliseconds"),
            "trigger": start.isoformat(), "closed_by": "quiet", "peak_score": 0.03,
            "settings": {"fps": 2.0}, "frames": frames}
    meta.update(meta_changes)
    files = [(f["file"], jpeg((10 * i, 120, 150))) for i, f in enumerate(frames)]
    return name or start.strftime("%Y-%m-%d/%H%M%S"), json.dumps(meta, indent=1), files


class Hub:
    """The site with one remote camera registered."""

    def __init__(self, tmp_path):
        self.data = tmp_path / "hub"
        self.data.mkdir()
        self.db_path = self.data / "polo.db"
        self.app = create_app(db_path=self.db_path, data_dir=self.data,
                              ollama_url="http://127.0.0.1:9")   # nothing listens there
        self.conn = db.connect(self.db_path)
        self.client = TestClient(self.app, follow_redirects=False, raise_server_exceptions=False)
        self.device_id, self.token = devices.register(self.conn, "Bedroom camera", "Window bowl")

    def auth(self, token=None) -> dict:
        return {"Authorization": f"Bearer {token or self.token}"}

    def upload(self, event, token=None, **fields):
        name, meta, files = event
        data = {"name": name, "meta": meta}
        data.update(fields)
        return self.client.post(
            "/api/v1/events", headers=self.auth(token),
            data={k: v for k, v in data.items() if v is not None},
            files=[("frames", (file_name, content, "image/jpeg")) for file_name, content in files])

    def events(self):
        return self.conn.execute("SELECT * FROM events ORDER BY id").fetchall()

    def stored_files(self):
        """Every file under devices/, relative to the data folder."""
        return sorted(str(p.relative_to(self.data)) for p in (self.data / "devices").rglob("*")
                      if p.is_file()) if (self.data / "devices").exists() else []

    def folders(self):
        return sorted(str(p.relative_to(self.data)) for p in (self.data / "devices").rglob("*")
                      if p.is_dir() and re.fullmatch(r"\d{6}.*", p.name)) \
            if (self.data / "devices").exists() else []


@pytest.fixture
def hub(tmp_path, monkeypatch):
    ingest._seen.clear()
    monkeypatch.setattr(api, "_free_bytes", lambda path: 50_000_000_000)
    h = Hub(tmp_path)
    yield h
    h.conn.close()
    h.app.state.pool.close()


def api_routes():
    return [r for r in api.router.routes if isinstance(r, APIRoute)]


# --- who may call it ---------------------------------------------------------

def test_every_route_refuses_a_request_without_a_valid_token(hub, monkeypatch):
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    auth.create_user(hub.conn, *ADMIN, is_admin=True)
    browser = TestClient(hub.app, follow_redirects=False)
    page = browser.get("/login").text
    csrf = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    assert browser.post("/login", data={"username": ADMIN[0], "password": ADMIN[1],
                                        "csrf_token": csrf}).status_code == 303
    assert browser.get("/devices").status_code == 200        # a real signed-in session

    other_id, other_token = devices.register(hub.conn, "Switched off camera")
    devices.set_enabled(hub.conn, other_id, False)
    watcher = db.connect(hub.db_path)
    before = watcher.execute("PRAGMA data_version").fetchone()[0]

    routes = api_routes()
    assert {(sorted(r.methods)[0], r.path) for r in routes} == {
        ("GET", "/api/v1/ping"), ("POST", "/api/v1/heartbeat"), ("POST", "/api/v1/events")}
    # The check is the router's, so a route added later cannot forget it.
    assert [d.dependency for d in api.router.dependencies] == [api.require_device]
    name, meta, files = make_event()
    body = {"data": {"name": name, "meta": meta},
            "files": [("frames", (f, c, "image/jpeg")) for f, c in files]}
    for route in routes:
        for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
            send = body if route.path.endswith("/events") else {}
            for headers in ({}, {"Authorization": "Bearer "}, {"Authorization": "Bearer wrong"},
                            {"Authorization": hub.token},                 # no scheme
                            {"Authorization": f"Basic {hub.token}"},
                            {"Authorization": f"Bearer {hub.token}x"},
                            {"Authorization": f"Bearer {devices.hash_token(hub.token)}"},
                            {"X-Token": hub.token}):
                r = hub.client.request(method, route.path, headers=headers, **send)
                assert r.status_code == 401, f"{method} {route.path} {headers}: {r.status_code}"
                assert r.json() == {"error": "Missing or wrong camera token."}
                assert r.headers["www-authenticate"] == "Bearer"
            # The token in the address is not the token in the header.
            r = hub.client.request(method, f"{route.path}?token={hub.token}", **send)
            assert r.status_code == 401
            # Neither is a signed-in browser: the API has no CSRF protection.
            r = browser.request(method, route.path, **send)
            assert r.status_code == 401, f"{method} {route.path} accepted a browser session"
            # A camera that was switched off is told so.
            r = hub.client.request(method, route.path, headers=hub.auth(other_token), **send)
            assert r.status_code == 403 and "switched off" in r.json()["error"]
    assert hub.events() == [] and hub.stored_files() == []
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == before   # and wrote nothing
    watcher.close()


def test_a_token_stops_working_when_it_is_replaced_and_works_again_when_enabled(hub):
    assert hub.client.get("/api/v1/ping", headers=hub.auth()).status_code == 200
    devices.set_enabled(hub.conn, hub.device_id, False)
    assert hub.upload(make_event()).status_code == 403
    assert hub.events() == []
    devices.set_enabled(hub.conn, hub.device_id, True)
    new = devices.regenerate_token(hub.conn, hub.device_id)
    assert hub.client.get("/api/v1/ping", headers=hub.auth()).status_code == 401
    assert hub.upload(make_event(), token=new).status_code == 201


def test_ping_says_who_the_camera_is_and_what_the_limits_are(hub):
    r = hub.client.get("/api/v1/ping", headers=hub.auth())
    assert r.status_code == 200
    answer = r.json()
    assert answer["device"] == {"id": hub.device_id, "name": "Bedroom camera",
                                "bowl": "Window bowl"}
    assert abs(answer["time"] - time.time()) < 5
    assert answer["limits"] == {"max_frames": api.MAX_FRAMES,
                                "max_frame_bytes": api.MAX_FRAME_BYTES,
                                "max_event_bytes": api.MAX_EVENT_BYTES}
    assert devices.get(hub.conn, hub.device_id)["last_seen_ts"] == pytest.approx(time.time(), abs=5)


def test_unknown_paths_under_the_api_do_not_exist(hub):
    assert hub.client.get("/api/v1/events", headers=hub.auth()).status_code == 405
    assert hub.client.get("/api/v1/nothing", headers=hub.auth()).status_code == 404
    assert hub.client.get("/api/v2/ping", headers=hub.auth()).status_code == 404


# --- storing an event --------------------------------------------------------

def test_an_upload_is_stored_as_an_event_of_that_camera(hub):
    event = make_event(n=5)
    r = hub.upload(event)
    assert r.status_code == 201
    rel = f"devices/{hub.device_id}/events/{event[0]}"
    (row,) = hub.events()
    assert r.json() == {"ok": True, "status": "stored", "event_id": row["id"], "path": rel}
    assert (row["path"], row["device_id"], row["n_frames"]) == (rel, hub.device_id, 5)
    assert row["start_ts"] == pytest.approx(T0.timestamp(), abs=0.001)
    assert row["end_ts"] == pytest.approx(T0.timestamp() + 2.5, abs=0.001)
    assert row["closed_by"] == "quiet" and row["peak_score"] == pytest.approx(0.03)
    frames = json.loads(row["frames"])
    assert [f["file"] for f in frames] == [f"f_{i:04d}.jpg" for i in range(5)]
    assert [f["t"] for f in frames] == [0.0, 0.5, 1.0, 1.5, 2.0]
    # The folder is what capture.py would have written, byte for byte.
    folder = hub.data / rel
    assert sorted(p.name for p in folder.iterdir()) == ["event.json"] + [f[0] for f in event[2]]
    assert (folder / "event.json").read_text() == event[1]
    for file_name, content in event[2]:
        assert (folder / file_name).read_bytes() == content
    # ...so the code that reads this Pi's own events reads it the same way.
    again = ingest.read_event(folder)
    assert again["rebuilt"] is False and again["start_ts"] == row["start_ts"]
    assert hub.folders() == [rel]                      # nothing with ".part" is left
    device = devices.get(hub.conn, hub.device_id)
    assert device["last_event_ts"] == pytest.approx(row["start_ts"])
    assert device["last_seen_ts"] == pytest.approx(time.time(), abs=5)
    assert devices.get(hub.conn, 1)["last_event_ts"] is None   # the local camera is untouched


def test_the_same_event_sent_again_is_not_stored_twice(hub):
    event = make_event()
    first = hub.upload(event)
    assert first.status_code == 201
    folder = hub.data / first.json()["path"]
    written = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    watcher = db.connect(hub.db_path)
    before = watcher.execute("PRAGMA data_version").fetchone()[0]
    for _ in range(3):
        again = hub.upload(event)
        assert again.status_code == 200
        assert again.json() == {**first.json(), "status": "already_stored"}
    assert len(hub.events()) == 1
    assert {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == written   # not rewritten
    assert hub.folders() == [first.json()["path"]]
    # Answering "I have it" costs the SD card nothing.
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == before
    watcher.close()


def test_the_same_start_time_under_another_name_is_the_same_event(hub):
    first = hub.upload(make_event())
    renamed = make_event(name=(T0 + timedelta(seconds=2)).strftime("%Y-%m-%d/%H%M%S"))
    again = hub.upload(renamed)
    assert again.status_code == 200
    assert again.json()["status"] == "already_stored"
    assert again.json()["path"] == first.json()["path"]
    assert len(hub.events()) == 1 and hub.folders() == [first.json()["path"]]


def test_a_different_event_cannot_take_a_name_that_is_in_use(hub):
    event = make_event()
    assert hub.upload(event).status_code == 201
    kept = (hub.data / hub.events()[0]["path"] / "event.json").read_text()
    other = make_event(start=T0 + timedelta(seconds=0.4), name=event[0])
    r = hub.upload(other)
    assert r.status_code == 409 and "already stored" in r.json()["error"]
    assert len(hub.events()) == 1
    assert (hub.data / hub.events()[0]["path"] / "event.json").read_text() == kept


def test_two_cameras_may_record_at_the_same_moment(hub):
    other_id, other_token = devices.register(hub.conn, "Kitchen camera")
    event = make_event()
    assert hub.upload(event).status_code == 201
    r = hub.upload(event, token=other_token)
    assert r.status_code == 201
    assert [(e["device_id"], e["path"]) for e in hub.events()] == [
        (hub.device_id, f"devices/{hub.device_id}/events/{event[0]}"),
        (other_id, f"devices/{other_id}/events/{event[0]}")]
    assert hub.upload(event, token=other_token).json()["status"] == "already_stored"


def test_events_arrive_in_any_order_and_the_newest_start_is_remembered(hub):
    late = make_event(start=T0 + timedelta(minutes=10))
    early = make_event(start=T0 - timedelta(days=3))       # a backlog after an outage
    assert hub.upload(late).status_code == 201
    assert hub.upload(early).status_code == 201
    assert devices.get(hub.conn, hub.device_id)["last_event_ts"] == pytest.approx(
        (T0 + timedelta(minutes=10)).timestamp(), abs=0.001)
    assert len(hub.events()) == 2


def test_an_uploaded_frame_is_shown_only_to_signed_in_people(hub, monkeypatch):
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    auth.create_user(hub.conn, *ADMIN, is_admin=True)
    r = hub.upload(make_event())
    url = f"/media/{r.json()['path']}/f_0000.jpg"
    assert hub.client.get(url).status_code == 401
    assert hub.client.get(url, headers=hub.auth()).status_code == 401   # a camera is not a person
    browser = TestClient(hub.app, follow_redirects=False)
    csrf = re.search(r'name="csrf_token" value="([^"]+)"', browser.get("/login").text).group(1)
    browser.post("/login", data={"username": ADMIN[0], "password": ADMIN[1], "csrf_token": csrf})
    shown = browser.get(url)
    assert shown.status_code == 200 and shown.content == jpeg((0, 120, 150))


# --- what is refused ---------------------------------------------------------

def _bad_meta(**changes):
    name, meta, files = make_event()
    data = json.loads(meta)
    data.update(changes)
    return name, json.dumps(data), files


def _with_files(change):
    name, meta, files = make_event()
    return name, meta, change(files)


def _renamed_frames(new_name):
    name, meta, files = make_event()
    data = json.loads(meta)
    data["frames"][1]["file"] = new_name
    files[1] = (new_name, files[1][1])
    return name, json.dumps(data), files


PNG = io.BytesIO()
Image.new("RGB", (32, 24)).save(PNG, "PNG")

REFUSED = {
    "no name": lambda: (None,) + make_event()[1:],
    "name climbs out of the folder": lambda: ("../../2026-12-07/220327",) + make_event()[1:],
    "name is not a date and time": lambda: ("2026-13-40/256199",) + make_event()[1:],
    "name is an open folder": lambda: (make_event()[0] + ".open",) + make_event()[1:],
    "name with a third level": lambda: (make_event()[0] + "/x",) + make_event()[1:],
    "no meta": lambda: (make_event()[0], None, make_event()[2]),
    "meta is not JSON": lambda: (make_event()[0], "{ nope", make_event()[2]),
    "meta is a list": lambda: (make_event()[0], "[1, 2]", make_event()[2]),
    "meta without frames": lambda: _bad_meta(frames=[]),
    "meta with frames of the wrong kind": lambda: _bad_meta(frames="f_0000.jpg"),
    "frame without a time": lambda: _bad_meta(frames=[{"file": "f_0000.jpg"}]),
    "frame time that is no time": lambda: _bad_meta(
        frames=[{"file": "f_0000.jpg", "time": "yesterday"}]),
    "frame name climbs out": lambda: _renamed_frames("../../../polo.db"),
    "frame name with a folder": lambda: _renamed_frames("sub/f_0001.jpg"),
    "frame name of another kind": lambda: _renamed_frames("f_0001.png"),
    "frame name that is event.json": lambda: _renamed_frames("event.json"),
    "frame listed twice": lambda: _bad_meta(frames=json.loads(make_event()[1])["frames"][:1] * 2),
    "a listed frame is not sent": lambda: _with_files(lambda f: f[:-1]),
    "no frames are sent": lambda: _with_files(lambda f: []),
    "a frame that is not listed": lambda: _with_files(lambda f: f + [("f_0009.jpg", jpeg())]),
    "a frame sent twice": lambda: _with_files(lambda f: f + [f[0]]),
    "a frame that is not an image": lambda: _with_files(lambda f: [(f[0][0], b"jpeg")] + f[1:]),
    "an empty frame": lambda: _with_files(lambda f: [(f[0][0], b"")] + f[1:]),
    "a frame cut short": lambda: _with_files(
        lambda f: f[:-1] + [(f[-1][0], jpeg(size=(640, 480))[:400])]),
    "a PNG called .jpg": lambda: _with_files(lambda f: [(f[0][0], PNG.getvalue())] + f[1:]),
    "a frame far too wide": lambda: _with_files(
        lambda f: [(f[0][0], jpeg(size=(api.MAX_FRAME_SIDE + 1, 8)))] + f[1:]),
    "an event from the future": lambda: make_event(start=T0 + timedelta(days=3)),
    "an event from before the project": lambda: make_event(
        start=datetime(2001, 1, 1, 12, 0).astimezone()),
    "an event that lasts for hours": lambda: _bad_meta(
        end=(T0 + timedelta(hours=2)).isoformat()),
}


@pytest.mark.parametrize("case", list(REFUSED))
def test_a_bad_upload_is_refused_and_leaves_nothing(hub, case):
    r = hub.upload(REFUSED[case]())
    assert r.status_code == 400, f"{case}: {r.status_code} {r.text}"
    assert isinstance(r.json()["error"], str) and r.json()["error"]
    assert hub.events() == []
    assert hub.stored_files() == [] and hub.folders() == []
    # The camera is not blocked by it: a good upload still goes through.
    assert hub.upload(make_event()).status_code == 201


def test_other_shapes_of_request_are_refused(hub):
    name, meta, files = make_event()
    # Not a form at all.
    r = hub.client.post("/api/v1/events", headers=hub.auth(), json={"name": name, "meta": meta})
    assert r.status_code == 400 and "multipart" in r.json()["error"]
    # A field the API does not know.
    assert hub.upload((name, meta, files), extra="1").status_code == 400
    # A frame sent as a text field instead of a file.
    r = hub.client.post("/api/v1/events", headers=hub.auth(),
                        data={"name": name, "meta": meta, "frames": "f_0000.jpg"},
                        files=[("frames", (f, c, "image/jpeg")) for f, c in files])
    assert r.status_code == 400
    # A body of unknown length.
    r = hub.client.post("/api/v1/events", content=iter([b"abc", b"def"]),
                        headers={**hub.auth(), "Content-Type": "multipart/form-data; boundary=x"})
    assert r.status_code == 411
    assert hub.events() == [] and hub.stored_files() == []


def test_the_size_limits(hub, monkeypatch):
    event = make_event()
    big = len(event[2][0][1])
    monkeypatch.setattr(api, "MAX_FRAME_BYTES", big - 1)
    r = hub.upload(event)
    assert r.status_code == 413 and "f_0000.jpg" in r.json()["error"]
    monkeypatch.setattr(api, "MAX_FRAME_BYTES", 1_000_000)

    monkeypatch.setattr(api, "MAX_EVENT_BYTES", 500)       # the whole request
    r = hub.upload(event)
    assert r.status_code == 413
    monkeypatch.setattr(api, "MAX_EVENT_BYTES", 64_000_000)

    monkeypatch.setattr(api, "MAX_FRAMES", 3)              # the event has 4
    assert hub.upload(event).status_code == 400
    assert hub.events() == [] and hub.stored_files() == []
    monkeypatch.setattr(api, "MAX_FRAMES", 4)
    assert hub.upload(event).status_code == 201


def test_nothing_is_stored_when_the_disk_is_nearly_full(hub, monkeypatch):
    monkeypatch.setattr(api, "_free_bytes", lambda path: api.MIN_FREE_BYTES + 100)
    r = hub.upload(make_event())
    assert r.status_code == 507 and "full" in r.json()["error"]
    assert hub.events() == [] and hub.stored_files() == [] and hub.folders() == []
    # An event the hub already has is still confirmed: that needs no room.
    monkeypatch.setattr(api, "_free_bytes", lambda path: 50_000_000_000)
    assert hub.upload(make_event()).status_code == 201
    monkeypatch.setattr(api, "_free_bytes", lambda path: 0)
    assert hub.upload(make_event()).status_code == 200


def test_free_space_is_measured_where_the_event_will_be_written(hub, monkeypatch):
    monkeypatch.undo()
    assert api._free_bytes(hub.data / "devices" / "9" / "events" / "2026-12-07") > 0


# --- stopping halfway --------------------------------------------------------

def test_the_frames_are_flushed_before_the_folder_gets_its_name(hub, monkeypatch):
    order = []
    real_rename = os.rename
    monkeypatch.setattr(api.os, "sync", lambda: order.append("sync"))

    def rename(src, dst):
        if str(src).endswith(".part"):
            order.append("rename")
            assert sorted(p.name for p in src.iterdir())[0] == "event.json"   # all written
            assert hub.events() == []                                         # no row yet
        return real_rename(src, dst)

    monkeypatch.setattr(api.os, "rename", rename)
    assert hub.upload(make_event()).status_code == 201
    assert order == ["sync", "rename"]


@pytest.mark.parametrize("step", ["write_bytes", "write_text", "sync", "rename"])
def test_a_failure_while_writing_leaves_nothing_and_the_retry_works(hub, monkeypatch, step):
    def fail(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        if step in ("sync", "rename"):
            m.setattr(api.os, step, fail)
        else:
            m.setattr(api.Path, step, fail)
        r = hub.upload(make_event())
    assert r.status_code == 500
    assert hub.events() == []
    assert hub.stored_files() == [] and hub.folders() == []
    assert hub.upload(make_event()).status_code == 201
    assert len(hub.events()) == 1 and len(hub.folders()) == 1


def test_what_a_crash_left_behind_is_replaced_by_the_retry(hub):
    event = make_event()
    rel = f"devices/{hub.device_id}/events/{event[0]}"
    # The process died while writing: half a folder under the ".part" name.
    part = hub.data / (rel + ".part")
    part.mkdir(parents=True)
    (part / "f_0000.jpg").write_bytes(b"half a fra")
    (part / "f_0077.jpg").write_bytes(jpeg())
    assert ingest.scan(hub.conn, hub.data) == 0          # which never counts as an event
    assert hub.events() == []

    assert hub.upload(event).status_code == 201
    assert hub.folders() == [rel]
    assert sorted(p.name for p in (hub.data / rel).iterdir()) == \
        ["event.json"] + [f[0] for f in event[2]]
    assert (hub.data / rel / "f_0000.jpg").read_bytes() == event[2][0][1]
    assert len(hub.events()) == 1


def test_a_folder_whose_row_was_lost_is_replaced_by_the_retry(hub, monkeypatch):
    """The power went between the rename and the database row."""
    event = make_event()
    with monkeypatch.context() as m:
        m.setattr(api.ingest, "record", lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("power cut")))
        assert hub.upload(event).status_code == 500
    rel = f"devices/{hub.device_id}/events/{event[0]}"
    assert hub.folders() == [rel] and hub.events() == []
    stale = hub.data / rel / "f_0000.jpg"
    stale.write_bytes(b"not what was sent")

    r = hub.upload(event)                                  # the node never got its answer
    assert r.status_code == 201
    assert stale.read_bytes() == event[2][0][1]
    assert len(hub.events()) == 1 and hub.folders() == [rel]


def test_a_folder_whose_row_was_lost_is_recorded_by_the_scan(hub, monkeypatch):
    """...and if the node believes the upload arrived (the answer was sent,
    the row was lost with the power), the worker's scan records the event."""
    event = make_event()
    with monkeypatch.context() as m:
        m.setattr(api.ingest, "record", lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("power cut")))
        hub.upload(event)
    assert hub.events() == []
    assert ingest.scan(hub.conn, hub.data) == 1
    (row,) = hub.events()
    assert row["device_id"] == hub.device_id
    assert row["path"] == f"devices/{hub.device_id}/events/{event[0]}"
    assert devices.get(hub.conn, hub.device_id)["last_event_ts"] == pytest.approx(row["start_ts"])
    assert hub.upload(event).json() == {"ok": True, "status": "already_stored",
                                        "event_id": row["id"], "path": row["path"]}
    assert len(hub.events()) == 1


def test_an_event_whose_frames_were_pruned_is_not_stored_again(hub):
    """Retention deletes old frames but keeps the row; a node that lost its
    memory and sends everything again must not bring the frames back as new."""
    event = make_event()
    path = hub.upload(event).json()["path"]
    with hub.conn:
        hub.conn.execute("UPDATE events SET frames = '[]'")
    import shutil
    shutil.rmtree(hub.data / path)
    assert hub.upload(event).json()["status"] == "already_stored"
    assert len(hub.events()) == 1 and hub.folders() == []


# --- heartbeat ---------------------------------------------------------------

def test_heartbeat_marks_the_camera_as_seen(hub):
    assert devices.get(hub.conn, hub.device_id)["last_seen_ts"] is None
    r = hub.client.post("/api/v1/heartbeat", headers=hub.auth())
    assert r.status_code == 200
    assert r.json()["ok"] is True and r.json()["frame_stored"] is False
    assert abs(r.json()["time"] - time.time()) < 5
    assert devices.get(hub.conn, hub.device_id)["last_seen_ts"] == pytest.approx(time.time(), abs=5)
    assert hub.stored_files() == []


def test_heartbeat_keeps_one_picture_and_does_not_rewrite_it_every_time(hub):
    target = devices.heartbeat_file(hub.data, hub.device_id)
    first, second = jpeg((200, 0, 0)), jpeg((0, 200, 0))
    r = hub.client.post("/api/v1/heartbeat", headers={**hub.auth(), "Content-Type": "image/jpeg"},
                        content=first)
    assert r.status_code == 200 and r.json()["frame_stored"] is True
    assert target.read_bytes() == first
    assert hub.stored_files() == [f"devices/{hub.device_id}/heartbeat.jpg"]   # no ".part" left

    r = hub.client.post("/api/v1/heartbeat", headers=hub.auth(), content=second)
    assert r.status_code == 200 and r.json()["frame_stored"] is False       # too soon
    assert target.read_bytes() == first

    old = time.time() - api.HEARTBEAT_FRAME_EVERY_S - 1
    os.utime(target, (old, old))
    r = hub.client.post("/api/v1/heartbeat", headers=hub.auth(), content=second)
    assert r.json()["frame_stored"] is True and target.read_bytes() == second
    assert hub.stored_files() == [f"devices/{hub.device_id}/heartbeat.jpg"]


def test_heartbeat_refuses_what_is_not_a_small_jpeg(hub, monkeypatch):
    for content in (b"hello", jpeg(size=(640, 480))[:300], PNG.getvalue()):
        r = hub.client.post("/api/v1/heartbeat", headers=hub.auth(), content=content)
        assert r.status_code == 400
    monkeypatch.setattr(api, "MAX_FRAME_BYTES", 100)
    assert hub.client.post("/api/v1/heartbeat", headers=hub.auth(),
                           content=jpeg()).status_code == 413
    r = hub.client.post("/api/v1/heartbeat", headers=hub.auth(), content=iter([b"abc"]))
    assert r.status_code == 411
    assert hub.stored_files() == []


# --- the SD card -------------------------------------------------------------

def test_requests_write_to_the_database_at_most_once_a_minute(hub):
    hub.upload(make_event())
    watcher = db.connect(hub.db_path)

    def version():
        return watcher.execute("PRAGMA data_version").fetchone()[0]

    before = version()
    for _ in range(5):
        assert hub.client.get("/api/v1/ping", headers=hub.auth()).status_code == 200
        assert hub.client.post("/api/v1/heartbeat", headers=hub.auth()).status_code == 200
        assert hub.upload(make_event()).status_code == 200
    assert version() == before
    # A minute later the "last seen" time is written once, and then left alone again.
    with hub.conn:
        hub.conn.execute("UPDATE devices SET last_seen_ts = last_seen_ts - ?",
                         (devices.TOUCH_EVERY_S + 1,))
    before = version()
    hub.client.post("/api/v1/heartbeat", headers=hub.auth())
    touched = version()
    assert touched != before
    hub.client.post("/api/v1/heartbeat", headers=hub.auth())
    hub.client.get("/api/v1/ping", headers=hub.auth())
    assert version() == touched
    watcher.close()
