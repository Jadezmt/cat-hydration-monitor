"""Tests for polo.devices (registering cameras, their tokens, their status)
and for the Cameras page."""

from html import unescape
import io
import json
import os
import re
import time
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from polo import auth, db, devices
from polo.web import api
from polo.web.app import create_app

ADMIN = ("jade", "correct horse battery")
NOW = datetime(2026, 12, 15, 14, 0, 0).timestamp()


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "polo.db")
    yield c
    c.close()


def add_event(conn, device_id, start_ts, name=None):
    name = name or datetime.fromtimestamp(start_ts).strftime("%Y-%m-%d/%H%M%S")
    root = "events" if device_id == 1 else f"devices/{device_id}/events"
    with conn:
        return conn.execute(
            "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
            "ingested_at, device_id) VALUES(?,?,?,?,?,?,?,?,?)",
            (f"{root}/{name}", "", "", start_ts, start_ts + 5, 1,
             json.dumps([{"file": "f_0000.jpg", "t": 0.0}]), start_ts, device_id)).lastrowid


# --- registering and tokens --------------------------------------------------

def test_the_local_camera_is_device_one(conn):
    (row,) = conn.execute("SELECT * FROM devices").fetchall()
    assert (row["id"], row["kind"], row["token_hash"]) == (devices.LOCAL_DEVICE_ID, "local", None)


def test_register_returns_the_token_once_and_stores_only_its_hash(conn):
    device_id, token = devices.register(conn, "  Bedroom   camera ", " Window bowl ", now=NOW)
    row = devices.get(conn, device_id)
    assert (row["name"], row["bowl"], row["kind"], row["enabled"]) == (
        "Bedroom camera", "Window bowl", "remote", 1)
    assert row["created_ts"] == NOW and row["last_seen_ts"] is None
    assert token.startswith("polo_") and len(token) >= 40
    assert row["token_hash"] == devices.hash_token(token) and len(row["token_hash"]) == 64
    # The token itself is nowhere in the database.
    dump = "\n".join(conn.iterdump())
    assert token not in dump and token[5:] not in dump
    # Two cameras never share a token.
    assert devices.register(conn, "Other")[1] != token


def test_lookup_by_token(conn):
    device_id, token = devices.register(conn, "Bedroom")
    other_id, other_token = devices.register(conn, "Kitchen")
    assert devices.by_token(conn, token)["id"] == device_id
    assert devices.by_token(conn, other_token)["id"] == other_id
    for wrong in (None, "", "polo_", token[:-1], token + "x", token.upper(), " " + token,
                  devices.hash_token(token), "x" * 10_000, "%", "' OR 1=1 --"):
        assert devices.by_token(conn, wrong) is None
    # A disabled camera is still found: the API answers it 403, not 401.
    devices.set_enabled(conn, device_id, False)
    assert devices.by_token(conn, token)["enabled"] == 0


def test_lookup_never_matches_the_local_camera(conn):
    """Device 1 has no token; nothing sent as a token may select it."""
    for wrong in (None, "", "None", "null"):
        assert devices.by_token(conn, wrong) is None
    assert conn.execute("SELECT token_hash FROM devices WHERE id = 1").fetchone()[0] is None


def test_a_new_token_replaces_the_old_one(conn):
    device_id, old = devices.register(conn, "Bedroom")
    new = devices.regenerate_token(conn, device_id)
    assert new != old
    assert devices.by_token(conn, old) is None
    assert devices.by_token(conn, new)["id"] == device_id


def test_names_are_checked_and_unique(conn):
    devices.register(conn, "Bedroom")
    for bad in ("", "   ", "x" * (devices.MAX_NAME_CHARS + 1)):
        with pytest.raises(devices.DeviceError):
            devices.register(conn, bad)
    with pytest.raises(devices.DeviceError, match="already a camera called bedroom"):
        devices.register(conn, "bedroom")                 # names differ by more than case
    with pytest.raises(devices.DeviceError, match="already"):
        devices.register(conn, "pi CAMERA")               # the local camera's name is taken too
    with pytest.raises(devices.DeviceError):
        devices.register(conn, "Hall", "b" * (devices.MAX_BOWL_CHARS + 1))
    assert conn.execute("SELECT COUNT(*) FROM devices").fetchone()[0] == 2


def test_rename_and_switching_off(conn):
    device_id, token = devices.register(conn, "Bedroom", "Old bowl")
    other_id, _ = devices.register(conn, "Kitchen")
    devices.rename(conn, device_id, " Guest  room ", "New bowl")
    row = devices.get(conn, device_id)
    assert (row["name"], row["bowl"]) == ("Guest room", "New bowl")
    devices.rename(conn, device_id, "Guest room")          # the bowl is kept when not given
    assert devices.get(conn, device_id)["bowl"] == "New bowl"
    devices.rename(conn, device_id, "GUEST ROOM", "")      # its own name in another case is fine
    assert (devices.get(conn, device_id)["name"], devices.get(conn, device_id)["bowl"]) == (
        "GUEST ROOM", "")
    with pytest.raises(devices.DeviceError, match="already"):
        devices.rename(conn, device_id, "kitchen")
    with pytest.raises(devices.DeviceError):
        devices.rename(conn, device_id, "")
    assert devices.get(conn, device_id)["token_hash"] == devices.hash_token(token)

    devices.set_enabled(conn, device_id, False)
    assert devices.get(conn, device_id)["enabled"] == 0
    devices.set_enabled(conn, device_id, True)
    assert devices.get(conn, device_id)["enabled"] == 1
    with pytest.raises(devices.DeviceError, match="no longer exists"):
        devices.set_enabled(conn, 99, False)


def test_the_local_camera_cannot_be_changed(conn):
    before = dict(devices.get(conn, 1))
    for change in (lambda: devices.rename(conn, 1, "Other"),
                   lambda: devices.set_enabled(conn, 1, False),
                   lambda: devices.regenerate_token(conn, 1),
                   lambda: devices.delete(conn, 1)):
        with pytest.raises(devices.DeviceError, match="on this Pi"):
            change()
    assert dict(devices.get(conn, 1)) == before


def test_delete_only_a_camera_without_events(conn, tmp_path):
    kept_id, kept_token = devices.register(conn, "Has events")
    gone_id, gone_token = devices.register(conn, "Never used")
    add_event(conn, kept_id, NOW)
    for device_id in (kept_id, gone_id):
        devices.heartbeat_file(tmp_path, device_id).parent.mkdir(parents=True)
        devices.heartbeat_file(tmp_path, device_id).write_bytes(b"jpeg")

    with pytest.raises(devices.DeviceError, match="cannot be deleted"):
        devices.delete(conn, kept_id, tmp_path)
    assert devices.by_token(conn, kept_token) is not None
    assert devices.heartbeat_file(tmp_path, kept_id).exists()

    devices.delete(conn, gone_id, tmp_path)
    assert devices.get(conn, gone_id) is None and devices.by_token(conn, gone_token) is None
    assert not devices.folder(tmp_path, gone_id).exists()
    assert devices.folder(tmp_path, kept_id).exists()         # only its own folder went
    with pytest.raises(devices.DeviceError, match="no longer exists"):
        devices.delete(conn, gone_id, tmp_path)
    # A pruned event (frames deleted, row kept) still counts as an event.
    with conn:
        conn.execute("UPDATE events SET frames = '[]'")
    with pytest.raises(devices.DeviceError):
        devices.delete(conn, kept_id, tmp_path)


# --- last seen ---------------------------------------------------------------

def test_touch_writes_at_most_once_a_minute(conn, tmp_path):
    device_id, _ = devices.register(conn, "Bedroom")
    watcher = db.connect(tmp_path / "polo.db")

    def version():
        return watcher.execute("PRAGMA data_version").fetchone()[0]

    assert devices.touch(conn, device_id, NOW) is True
    assert devices.get(conn, device_id)["last_seen_ts"] == NOW
    before = version()
    for seconds in (0.0, 1.0, 30.0, devices.TOUCH_EVERY_S - 0.5):
        assert devices.touch(conn, device_id, NOW + seconds) is False
    assert version() == before                               # not one write
    assert devices.get(conn, device_id)["last_seen_ts"] == NOW
    assert devices.touch(conn, device_id, NOW + devices.TOUCH_EVERY_S) is True
    assert devices.get(conn, device_id)["last_seen_ts"] == NOW + devices.TOUCH_EVERY_S
    assert version() != before
    assert devices.touch(conn, 99, NOW) is False             # a camera that is gone
    watcher.close()


def test_state(conn):
    device_id, _ = devices.register(conn, "Bedroom")
    remote, local = devices.get(conn, device_id), devices.get(conn, 1)
    assert devices.state(remote, None, NOW) == "new"
    assert devices.state(remote, NOW - 60, NOW) == "ok"
    assert devices.state(remote, NOW - devices.QUIET_AFTER_S + 1, NOW) == "ok"
    assert devices.state(remote, NOW - devices.QUIET_AFTER_S - 1, NOW) == "quiet"
    # The local camera's heartbeat frames come every 10 minutes, so it gets longer.
    assert devices.state(local, NOW - devices.QUIET_AFTER_S - 1, NOW) == "ok"
    assert devices.state(local, NOW - devices.LOCAL_QUIET_AFTER_S - 1, NOW) == "quiet"
    devices.set_enabled(conn, device_id, False)
    assert devices.state(devices.get(conn, device_id), NOW, NOW) == "off"


def test_overview_counts_each_cameras_events(conn):
    b_id, _ = devices.register(conn, "bedroom")
    a_id, _ = devices.register(conn, "Attic")
    midnight = datetime(2026, 12, 15).timestamp()
    add_event(conn, 1, midnight + 3600)
    add_event(conn, 1, midnight - 60)                          # yesterday
    add_event(conn, b_id, midnight + 7200)
    add_event(conn, b_id, midnight + 30)
    add_event(conn, b_id, midnight - 86400)
    rows = devices.overview(conn, NOW)
    assert [r["name"] for r in rows] == ["Pi camera", "Attic", "bedroom"]   # local first, then A-Z
    local, attic, bedroom = rows
    assert (local["n_events"], local["events_today"], local["newest_event_ts"]) == (
        2, 1, midnight + 3600)
    assert (attic["n_events"], attic["events_today"], attic["newest_event_ts"]) == (0, 0, None)
    assert (bedroom["n_events"], bedroom["events_today"], bedroom["newest_event_ts"]) == (
        3, 2, midnight + 7200)
    assert "token_hash" in bedroom and bedroom["kind"] == "remote"


# --- the Cameras page --------------------------------------------------------

class Site:
    def __init__(self, tmp_path):
        self.data = tmp_path / "data"
        self.data.mkdir()
        self.db_path = self.data / "polo.db"
        self.app = create_app(db_path=self.db_path, data_dir=self.data,
                              ollama_url="http://127.0.0.1:9")
        self.conn = db.connect(self.db_path)

    def sign_in(self, name, password, admin=False) -> TestClient:
        auth.create_user(self.conn, name, password, is_admin=admin)
        client = TestClient(self.app, follow_redirects=False)
        token = form_token(client.get("/login").text)
        assert client.post("/login", data={"username": name, "password": password,
                                           "csrf_token": token}).status_code == 303
        client.csrf = form_token(client.get("/account").text)
        return client


def form_token(html: str) -> str:
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


def shown_token(html: str) -> str:
    return re.search(r'id="token-value">(polo_[^<]+)<', html).group(1)


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    monkeypatch.setattr(auth, "_dummy", None)
    monkeypatch.setattr(api, "_free_bytes", lambda path: 50_000_000_000)
    s = Site(tmp_path)
    yield s
    s.conn.close()
    s.app.state.pool.close()


@pytest.fixture
def admin(site):
    return site.sign_in(*ADMIN, admin=True)


def post(client, path, **data):
    return client.post(path, data={"csrf_token": client.csrf, **data})


def jpeg() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (32, 24), (90, 120, 150)).save(out, "JPEG")
    return out.getvalue()


def test_the_page_shows_the_local_camera_read_only(site, admin):
    r = admin.get("/devices", headers={"accept": "text/html"})
    assert r.status_code == 200
    assert "Pi camera" in r.text and "The camera on this Pi" in r.text
    assert "No check-in found" in r.text
    assert 'action="/devices/1/' not in r.text                 # nothing to change about it
    assert 'action="/devices"' in r.text                       # but an admin can add one
    # Once capture.py has saved a heartbeat frame, it is the sign of life.
    recent = time.time() - 120
    beat = site.data / "heartbeat" / time.strftime("%Y-%m-%d", time.localtime(recent))
    beat.mkdir(parents=True)
    (beat / (time.strftime("%H%M%S", time.localtime(recent)) + ".jpg")).write_bytes(jpeg())
    html = admin.get("/devices").text
    assert "Working" in html and "/media/heartbeat/" in html
    old = time.time() - devices.LOCAL_QUIET_AFTER_S - 600
    for f in beat.iterdir():
        f.rename(beat / (time.strftime("%H%M%S", time.localtime(old)) + ".jpg"))
    if time.localtime(old).tm_mday == time.localtime(recent).tm_mday:   # not across midnight
        assert "Quiet" in admin.get("/devices").text


def test_adding_a_camera_shows_its_token_once_with_the_command(site, admin):
    r = post(admin, "/devices", name="Bedroom camera", bowl="Window bowl")
    assert r.status_code == 200
    token = shown_token(r.text)
    assert r.text.count(token) == 2                            # the token, and the line that saves it
    assert f"printf '%s\\n' '{token}' > ~/.polo-token" in unescape(r.text)
    assert ("python3 ~/polo-water/pi/uploader.py --hub http://testserver "
            "--token-file ~/.polo-token") in r.text
    assert "flock -n /tmp/polo-uploader.lock" in r.text
    assert r.headers["cache-control"] == "no-store"            # the browser does not keep it
    assert "Not connected yet" in r.text and "Bedroom camera" in r.text

    device = devices.by_token(site.conn, token)
    assert (device["name"], device["bowl"], device["kind"]) == (
        "Bedroom camera", "Window bowl", "remote")
    # It is the real thing: the API accepts it.
    api_client = TestClient(site.app)
    assert api_client.get("/api/v1/ping",
                          headers={"Authorization": f"Bearer {token}"}).status_code == 200
    # And it is never shown again.
    later = admin.get("/devices").text
    assert token not in later and "polo_" not in later
    assert device["token_hash"] not in later
    assert "Working" in later                                  # the ping counted as a check-in


def test_adding_a_camera_with_a_bad_name_explains_why(site, admin):
    r = post(admin, "/devices", name="", bowl="Somewhere")
    assert r.status_code == 400 and "Give the camera a name" in r.text
    assert 'value="Somewhere"' in r.text                       # what was typed is kept
    r = post(admin, "/devices", name="pi camera")
    assert r.status_code == 400 and "already a camera called pi camera" in r.text
    assert "polo_" not in r.text
    assert site.conn.execute("SELECT COUNT(*) FROM devices").fetchone()[0] == 1


def test_rename_switch_off_new_token_and_remove(site, admin):
    token = shown_token(post(admin, "/devices", name="Bedroom").text)
    device_id = devices.by_token(site.conn, token)["id"]
    camera = TestClient(site.app)

    def ping(t):
        return camera.get("/api/v1/ping", headers={"Authorization": f"Bearer {t}"}).status_code

    r = post(admin, f"/devices/{device_id}/rename", name="Guest room", bowl="Blue bowl")
    assert r.status_code == 303 and r.headers["location"] == f"/devices?ok=saved#camera-{device_id}"
    html = admin.get("/devices?ok=saved").text
    assert "Saved." in html and "Guest room" in html and "Blue bowl" in html
    r = post(admin, f"/devices/{device_id}/rename", name="Pi camera")
    assert r.status_code == 400 and "already a camera" in r.text

    assert post(admin, f"/devices/{device_id}/enabled", on="0").status_code == 303
    assert ping(token) == 403
    html = admin.get("/devices?ok=off").text
    assert "Switched off" in html and "Switch on" in html
    assert post(admin, f"/devices/{device_id}/enabled", on="1").status_code == 303
    assert ping(token) == 200

    r = post(admin, f"/devices/{device_id}/token")
    assert r.status_code == 200
    new = shown_token(r.text)
    assert new != token and "old token no longer works" in r.text
    assert (ping(token), ping(new)) == (401, 200)
    assert new not in admin.get("/devices").text

    r = post(admin, f"/devices/{device_id}/delete")
    assert r.status_code == 303 and r.headers["location"] == "/devices?ok=deleted"
    assert devices.get(site.conn, device_id) is None and ping(new) == 401
    assert "Camera removed." in admin.get("/devices?ok=deleted").text
    # A camera that is gone, and the one that cannot be changed.
    for path in (f"/devices/{device_id}/rename", f"/devices/{device_id}/token",
                 f"/devices/{device_id}/delete", "/devices/1/token", "/devices/1/delete"):
        assert post(admin, path, name="x").status_code == 400
    assert post(admin, "/devices/1/enabled", on="0").status_code == 400
    assert devices.get(site.conn, 1)["enabled"] == 1


def test_a_camera_with_events_can_only_be_switched_off(site, admin):
    token = shown_token(post(admin, "/devices", name="Bedroom").text)
    device_id = devices.by_token(site.conn, token)["id"]
    add_event(site.conn, device_id, time.time() - 600)
    html = admin.get("/devices").text
    assert f'action="/devices/{device_id}/delete"' not in html
    assert "cannot be removed" in html
    r = post(admin, f"/devices/{device_id}/delete")
    assert r.status_code == 400 and "cannot be deleted" in r.text
    assert devices.get(site.conn, device_id) is not None


def test_only_an_admin_can_change_cameras(site, admin):
    token = shown_token(post(admin, "/devices", name="Bedroom").text)
    device_id = devices.by_token(site.conn, token)["id"]
    reader = site.sign_in("guest", "another long password")
    html = reader.get("/devices").text
    assert "Bedroom" in html and "Pi camera" in html           # may look
    assert "<form" not in html.split('<main', 1)[1]            # but is offered nothing to change
    for path, data in (("/devices", {"name": "Hall"}),
                       (f"/devices/{device_id}/rename", {"name": "Hall"}),
                       (f"/devices/{device_id}/enabled", {"on": "0"}),
                       (f"/devices/{device_id}/token", {}),
                       (f"/devices/{device_id}/delete", {})):
        assert post(reader, path, **data).status_code == 403, path
    row = devices.get(site.conn, device_id)
    assert (row["name"], row["enabled"], row["token_hash"]) == (
        "Bedroom", 1, devices.hash_token(token))
    assert site.conn.execute("SELECT COUNT(*) FROM devices").fetchone()[0] == 2
    # Without the form token, not even an admin.
    assert admin.post(f"/devices/{device_id}/delete").status_code == 403
    assert admin.post("/devices", data={"name": "Hall"}).status_code == 403


def test_the_page_tells_a_working_camera_from_a_quiet_one(site, admin):
    token = shown_token(post(admin, "/devices", name="Bedroom", bowl="Window bowl").text)
    device_id = devices.by_token(site.conn, token)["id"]
    camera = TestClient(site.app)
    headers = {"Authorization": f"Bearer {token}"}
    assert camera.post("/api/v1/heartbeat", headers=headers, content=jpeg()).status_code == 200
    start = time.time() - 300
    add_event(site.conn, device_id, start)

    def card():
        html = admin.get("/devices").text
        return html.split(f'id="camera-{device_id}"', 1)[1].split("</section>", 1)[0]

    html = card()
    assert "Working" in html and "Quiet" not in html
    picture = re.search(r'<img src="([^"]+)"', html).group(1)
    assert picture.startswith(f"/media/devices/{device_id}/heartbeat.jpg?v=")
    shown = admin.get(picture)
    assert shown.status_code == 200 and shown.content == jpeg()
    facts = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    assert "Events today 1" in facts and "Events in all 1" in facts
    assert "Last heard from just now" in facts

    with site.conn:
        site.conn.execute("UPDATE devices SET last_seen_ts = ? WHERE id = ?",
                          (time.time() - devices.QUIET_AFTER_S - 60, device_id))
    html = card()
    assert "Quiet" in html and "Working" not in html
    assert "Not heard from since" in html

    # A picture replaced later gets a new address, so no browser shows the old one.
    target = devices.heartbeat_file(site.data, device_id)
    os.utime(target, (time.time() + 600, time.time() + 600))
    assert re.search(r'<img src="([^"]+)"', card()).group(1) != picture


def test_looking_at_the_page_does_not_write_to_the_database(site, admin):
    token = shown_token(post(admin, "/devices", name="Bedroom").text)
    add_event(site.conn, devices.by_token(site.conn, token)["id"], time.time() - 600)
    admin.get("/devices")
    watcher = db.connect(site.db_path)
    before = watcher.execute("PRAGMA data_version").fetchone()[0]
    for _ in range(3):
        assert admin.get("/devices").status_code == 200
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == before
    watcher.close()


def test_the_page_loads_nothing_from_other_sites_and_no_inline_script(site, admin):
    r = post(admin, "/devices", name="Bedroom")
    for html in (r.text, admin.get("/devices").text):
        assert not re.search(r'(src|href|action)=["\'](https?:)?//', html)
        assert not re.search(r"<script(?![^>]*\bsrc=)", html)          # every script is a file
        assert not re.search(r'\son[a-z]+="', html)                    # no inline handlers
        assert "/static/devices.css?v=" in html and "/static/devices.js?v=" in html
    anonymous = TestClient(site.app)
    assert anonymous.get("/static/devices.js").status_code == 200
    assert anonymous.get("/static/devices.css").status_code == 200
