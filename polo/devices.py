"""Cameras: registering them, their upload tokens, and what they last sent.

Device 1 is the camera on the Pi that hosts the product; pi/capture.py writes
its events straight into DATA_DIR/events. Every other device is a capture
node elsewhere in the home: it runs pi/capture.py and pi/uploader.py, and its
events arrive through /api/v1 (polo/web/api.py) and are stored under
DATA_DIR/devices/<id>/.

A remote device proves who it is with a token. The token is shown once, when
the device is added or the token is regenerated; only its SHA-256 is stored,
so a copy of the database does not let anyone upload.

Owned by the devices feature.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path

LOCAL_DEVICE_ID = 1  # the camera on the Pi that hosts the product

TOKEN_PREFIX = "polo_"          # makes a token recognisable in a config file
MAX_TOKEN_CHARS = 128
# devices.last_seen_ts is written no more often than this (SD card).
TOUCH_EVERY_S = 60.0
# pi/uploader.py checks in every 5 minutes; three missed check-ins is "quiet".
QUIET_AFTER_S = 15 * 60.0
# The local camera's sign of life is a heartbeat frame every 10 minutes.
LOCAL_QUIET_AFTER_S = 30 * 60.0
MAX_NAME_CHARS = 40
MAX_BOWL_CHARS = 60


class DeviceError(ValueError):
    """A request about a device that cannot be carried out; the message is for the page."""


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)   # 256 random bits


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def check_name(name: str) -> str:
    name = _clean(name)
    if not 1 <= len(name) <= MAX_NAME_CHARS:
        raise DeviceError(f"Give the camera a name of 1 to {MAX_NAME_CHARS} characters.")
    return name


def check_bowl(bowl: str) -> str:
    bowl = _clean(bowl)
    if len(bowl) > MAX_BOWL_CHARS:
        raise DeviceError(f"Describe the bowl in at most {MAX_BOWL_CHARS} characters.")
    return bowl


def get(conn: sqlite3.Connection, device_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM devices WHERE id = ?", (device_id,)).fetchone()


def _remote(conn: sqlite3.Connection, device_id: int) -> sqlite3.Row:
    """The device, if it is one that may be changed."""
    device = get(conn, device_id)
    if device is None:
        raise DeviceError("That camera no longer exists.")
    if device["kind"] != "remote":
        raise DeviceError("The camera on this Pi cannot be changed here.")
    return device


def register(conn: sqlite3.Connection, name: str, bowl: str = "",
             now: float | None = None) -> tuple[int, str]:
    """Adds a remote camera. Returns (device id, upload token); the token
    cannot be read back later."""
    name, bowl = check_name(name), check_bowl(bowl)
    token = new_token()
    try:
        with conn:
            device_id = conn.execute(
                "INSERT INTO devices(name, bowl, kind, token_hash, created_ts) "
                "VALUES(?, ?, 'remote', ?, ?)",
                (name, bowl, hash_token(token), time.time() if now is None else now)).lastrowid
    except sqlite3.IntegrityError:
        raise DeviceError(f"There is already a camera called {name}.") from None
    return device_id, token


def regenerate_token(conn: sqlite3.Connection, device_id: int) -> str:
    """Replaces the device's token. The old one stops working at once."""
    _remote(conn, device_id)
    token = new_token()
    with conn:
        conn.execute("UPDATE devices SET token_hash = ? WHERE id = ?",
                     (hash_token(token), device_id))
    return token


def rename(conn: sqlite3.Connection, device_id: int, name: str, bowl: str | None = None) -> None:
    """Changes the name, and the bowl when one is given."""
    device = _remote(conn, device_id)
    name = check_name(name)
    bowl = device["bowl"] if bowl is None else check_bowl(bowl)
    if (name, bowl) == (device["name"], device["bowl"]):
        return
    try:
        with conn:
            conn.execute("UPDATE devices SET name = ?, bowl = ? WHERE id = ?",
                         (name, bowl, device_id))
    except sqlite3.IntegrityError:
        raise DeviceError(f"There is already a camera called {name}.") from None


def set_enabled(conn: sqlite3.Connection, device_id: int, enabled: bool) -> None:
    """A disabled camera keeps its events and its token, but its uploads are
    refused until it is enabled again."""
    device = _remote(conn, device_id)
    if bool(device["enabled"]) != bool(enabled):
        with conn:
            conn.execute("UPDATE devices SET enabled = ? WHERE id = ?",
                         (int(bool(enabled)), device_id))


def event_count(conn: sqlite3.Connection, device_id: int) -> int:
    return conn.execute("SELECT COUNT(*) FROM events WHERE device_id = ?",
                        (device_id,)).fetchone()[0]


def folder(data_dir: Path | str, device_id: int) -> Path:
    """Where a remote device's files are kept: its events and its heartbeat picture."""
    return Path(data_dir) / "devices" / str(int(device_id))


def heartbeat_file(data_dir: Path | str, device_id: int) -> Path:
    return folder(data_dir, device_id) / "heartbeat.jpg"


def delete(conn: sqlite3.Connection, device_id: int, data_dir: Path | str | None = None) -> None:
    """Removes a camera that never sent an event. One that has events stays
    (events.device_id must keep pointing at something): disable it instead."""
    _remote(conn, device_id)
    with conn:
        # One statement, so an upload arriving at the same moment cannot slip
        # in between the check and the delete.
        gone = conn.execute(
            "DELETE FROM devices WHERE id = ? AND kind = 'remote' "
            "AND NOT EXISTS (SELECT 1 FROM events WHERE device_id = ?)",
            (device_id, device_id)).rowcount
    if not gone:
        raise DeviceError("This camera has recorded events, so it cannot be deleted. "
                          "Switch it off instead.")
    if data_dir is not None:
        shutil.rmtree(folder(data_dir, device_id), ignore_errors=True)


def by_token(conn: sqlite3.Connection, token: str | None) -> sqlite3.Row | None:
    """The device this upload token belongs to, enabled or not.

    The database is searched for the token's SHA-256, never for the token, so
    how long the search takes says nothing about a token: at most it could say
    something about the first characters of a hash, and no token can be worked
    out from those. The final comparison is constant-time all the same."""
    if not token or len(token) > MAX_TOKEN_CHARS:
        return None
    wanted = hash_token(token)
    row = conn.execute("SELECT * FROM devices WHERE token_hash = ?", (wanted,)).fetchone()
    if row is None or not hmac.compare_digest(row["token_hash"].encode(), wanted.encode()):
        return None
    return row


def touch(conn: sqlite3.Connection, device_id: int, now: float | None = None) -> bool:
    """Notes that the device was just heard from. Writes at most once per
    TOUCH_EVERY_S for a device, however often it is called; returns whether
    it wrote."""
    now = time.time() if now is None else now
    row = conn.execute("SELECT last_seen_ts FROM devices WHERE id = ?", (device_id,)).fetchone()
    if row is None or (row[0] is not None and now - row[0] < TOUCH_EVERY_S):
        return False
    with conn:
        conn.execute("UPDATE devices SET last_seen_ts = ? WHERE id = ?", (now, device_id))
    return True


def state(device: dict | sqlite3.Row, seen_ts: float | None, now: float) -> str:
    """One word for how a camera is doing: 'off' (disabled), 'new' (never
    heard from), 'quiet' (not heard from for too long) or 'ok'. `seen_ts` is
    its last sign of life: last_seen_ts for a remote camera, the newest
    heartbeat frame for the local one."""
    if not device["enabled"]:
        return "off"
    if seen_ts is None:
        return "new"
    limit = LOCAL_QUIET_AFTER_S if device["kind"] == "local" else QUIET_AFTER_S
    return "quiet" if now - seen_ts > limit else "ok"


def overview(conn: sqlite3.Connection, now: float | None = None) -> list[dict]:
    """Every camera with what it has recorded: the columns of `devices` plus
    n_events, events_today (local day) and newest_event_ts. The local camera
    comes first, then the others by name."""
    now = time.time() if now is None else now
    day0 = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0,
                                               microsecond=0).timestamp()
    return [dict(r) for r in conn.execute(
        """SELECT d.*,
                  (SELECT COUNT(*) FROM events e WHERE e.device_id = d.id) AS n_events,
                  (SELECT COUNT(*) FROM events e
                   WHERE e.device_id = d.id AND e.start_ts >= :day0) AS events_today,
                  (SELECT MAX(e.start_ts) FROM events e WHERE e.device_id = d.id) AS newest_event_ts
           FROM devices d
           ORDER BY d.kind != 'local', d.name COLLATE NOCASE""", {"day0": day0})]
