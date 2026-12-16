"""Records the event folders written by pi/capture.py in the `events` table.

An event folder is `events/<date>/<time>/` under DATA_DIR for the camera on
this Pi (device 1), and `devices/<id>/events/<date>/<time>/` for a camera
that uploads its events (polo/web/api.py). While capture.py is still writing
a folder it is named `<time>.open`, and while an upload is being stored it is
named `<time>.part`; both are ignored here.

An uploaded event gets its row from the API at once, through `record`. `scan`
looks at the uploaded folders as well, so an event whose folder was stored but
whose row was lost (a power cut between the two) is still recorded.

`scan` runs every few seconds on the Pi, so it avoids touching folders it has
already seen: a day folder is listed again only when its modification time
changed, which is what happens when an event is created, closed or deleted
inside it.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import config
from .devices import LOCAL_DEVICE_ID

log = logging.getLogger("polo.ingest")

# Frame spacing assumed when event.json is unusable (capture.py's default fps).
FALLBACK_FRAME_S = 0.5
# A day folder changed this recently is listed again on the next scan, because
# a second change within the file system's timestamp resolution would be missed.
RACY_S = 2.0
# A closed folder with no event.json this young may still be arriving (rsync on
# the dev Mac); it is looked at again later instead of being rebuilt from its
# frame files.
SETTLE_S = 60.0
# Folders that are not finished: capture.py still writing, an upload still arriving.
UNFINISHED = (".open", ".part")


class BadEvent(ValueError):
    """The folder holds nothing that can be recorded as an event."""


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="milliseconds")


def parse_meta(meta: dict) -> dict:
    """The content of an event.json, in the shape of an `events` row (see
    read_event). Raises BadEvent, ValueError, KeyError, TypeError or
    AttributeError when it is not what capture.py writes."""
    frames, times, scores = [], [], []
    for f in meta["frames"]:
        frames.append(str(f["file"]))
        times.append(datetime.fromisoformat(f["time"]).timestamp())
        score = f.get("score")
        scores.append(float(score) if isinstance(score, (int, float)) else None)
    if not frames:
        raise BadEvent("event.json lists no frames")
    start_ts = times[0]
    end_ts = max(datetime.fromisoformat(meta["end"]).timestamp(), times[-1]) \
        if meta.get("end") else times[-1]
    peak = meta.get("peak_score")
    return {
        "started_at": _iso(start_ts), "ended_at": _iso(end_ts),
        "start_ts": start_ts, "end_ts": end_ts, "n_frames": len(frames),
        "peak_score": float(peak) if isinstance(peak, (int, float)) else None,
        "closed_by": meta.get("closed_by") if isinstance(meta.get("closed_by"), str) else None,
        "frames": [{"file": f, "t": round(max(t - start_ts, 0.0), 3)}
                   for f, t in zip(frames, times)],
        "scores": scores,
        "rebuilt": False,
    }


def read_event(event_dir: Path) -> dict:
    """What one event folder holds, in the shape of an `events` row.

    Returns started_at, ended_at, start_ts, end_ts, n_frames, peak_score,
    closed_by and frames ([{"file", "t"}], t in seconds from the first frame).
    Two keys are not columns: "scores" is capture.py's motion score for each
    frame (None where it is unknown), and "rebuilt" is True when event.json
    was missing or broken and the times were estimated from the folder name
    and the frame files instead. Raises BadEvent when there is nothing to record.
    """
    event_dir = Path(event_dir)
    try:
        return parse_meta(json.loads((event_dir / "event.json").read_text()))
    except BadEvent as e:
        raise BadEvent(f"{event_dir}: {e}") from e
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return _rebuild(event_dir, e)


def _rebuild(event_dir: Path, why: Exception) -> dict:
    """Best effort for a folder whose event.json cannot be used: the frames are
    still worth judging. The folder name gives the trigger time; frames are
    assumed to be evenly spaced."""
    try:
        files = sorted(e.name for e in os.scandir(event_dir)
                       if e.name.startswith("f_") and e.name.endswith(".jpg"))
    except OSError as e:
        raise BadEvent(f"{event_dir}: {e}") from e
    if not files:
        raise BadEvent(f"{event_dir}: no usable event.json ({why}) and no frames")
    try:
        start_ts = datetime.strptime(f"{event_dir.parent.name} {event_dir.name}",
                                     "%Y-%m-%d %H%M%S").timestamp()
    except ValueError as e:
        raise BadEvent(f"{event_dir}: no usable event.json ({why}) and the folder "
                       "name is not a date and time") from e
    end_ts = start_ts + (len(files) - 1) * FALLBACK_FRAME_S
    return {
        "started_at": _iso(start_ts), "ended_at": _iso(end_ts),
        "start_ts": start_ts, "end_ts": end_ts, "n_frames": len(files),
        "peak_score": None, "closed_by": None,
        "frames": [{"file": f, "t": round(i * FALLBACK_FRAME_S, 3)} for i, f in enumerate(files)],
        "scores": [None] * len(files),
        "rebuilt": True,
    }


@dataclass
class _Seen:
    """What earlier scans of one data folder learned. Only a shortcut: whether
    an event is already recorded is always decided by the database."""
    db_state: tuple | None = None           # (row count, highest id) after our last scan
    day_mtime: dict[str, int] = field(default_factory=dict)   # "events/<day>/" -> mtime
    bad: set[str] = field(default_factory=set)  # folders that cannot be recorded, logged once


_seen: dict[str, _Seen] = {}


def _db_state(conn: sqlite3.Connection) -> tuple:
    return tuple(conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM events").fetchone())


def device_events(device_id: int) -> str:
    """Where a device's event folders are, relative to DATA_DIR."""
    return "events" if device_id == LOCAL_DEVICE_ID else f"devices/{int(device_id)}/events"


def record(conn: sqlite3.Connection, items: list[tuple[str, dict, int]],
           now: float | None = None) -> int:
    """Adds an `events` row for each (path, event, device id) that has none,
    in one transaction. `event` is what read_event or parse_meta returned.
    Returns the number of rows added."""
    now = time.time() if now is None else now
    added, newest = 0, {}
    with conn:
        for path, ev, device_id in items:
            if conn.execute(
                    "INSERT OR IGNORE INTO events(path, started_at, ended_at, start_ts, end_ts, "
                    "n_frames, peak_score, closed_by, frames, ingested_at, device_id) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (path, ev["started_at"], ev["ended_at"], ev["start_ts"], ev["end_ts"],
                     ev["n_frames"], ev["peak_score"], ev["closed_by"],
                     json.dumps(ev["frames"], separators=(",", ":")), now, device_id)).rowcount:
                added += 1
                newest[device_id] = max(newest.get(device_id, ev["start_ts"]), ev["start_ts"])
        for device_id, ts in newest.items():
            conn.execute("UPDATE devices SET last_event_ts = ? WHERE id = ? "
                         "AND (last_event_ts IS NULL OR last_event_ts < ?)", (ts, device_id, ts))
    return added


def _roots(conn: sqlite3.Connection, data_dir: Path) -> list[tuple[str, int]]:
    """(folder relative to data_dir, device id) for every place events are
    stored: this Pi's own camera first, then each camera that uploads."""
    roots = [(device_events(LOCAL_DEVICE_ID), LOCAL_DEVICE_ID)]
    if (data_dir / "devices").is_dir():
        roots += [(device_events(r[0]), r[0]) for r in conn.execute(
            "SELECT id FROM devices WHERE kind = 'remote' ORDER BY id")]
    return roots


def scan(conn: sqlite3.Connection, data_dir: Path | str = config.DATA_DIR) -> int:
    """Adds a row to `events` for every closed event folder that has none.

    Returns the number of rows added. Safe to call as often as wanted.
    """
    data_dir = Path(data_dir)
    seen = _seen.setdefault(str(data_dir), _Seen())
    # Rows added or removed by someone else (another process, another
    # database for the same folder) make the shortcut unsafe: start over.
    if seen.db_state != _db_state(conn):
        seen.day_mtime.clear()

    now = time.time()
    items = []
    for root, device_id in _roots(conn, data_dir):
        try:
            days = sorted((e for e in os.scandir(data_dir / root) if e.is_dir()),
                          key=lambda e: e.name)
        except OSError:
            continue
        for day in days:
            try:
                mtime = day.stat().st_mtime_ns
            except OSError:
                continue
            prefix = f"{root}/{day.name}/"
            if seen.day_mtime.get(prefix) == mtime:
                continue
            settled = now - mtime / 1e9 > RACY_S
            known = {r[0] for r in conn.execute(
                "SELECT path FROM events WHERE path >= ? AND path < ?", (prefix, prefix + "￿"))}
            try:
                entries = sorted((e for e in os.scandir(day.path) if e.is_dir()),
                                 key=lambda e: e.name)
            except OSError:
                continue
            for entry in entries:
                path = prefix + entry.name
                if entry.name.endswith(UNFINISHED) or path in known or path in seen.bad:
                    continue
                event_dir = Path(entry.path)
                if not (event_dir / "event.json").exists() \
                        and now - entry.stat().st_mtime < SETTLE_S:
                    settled = False
                    continue
                try:
                    ev = read_event(event_dir)
                except BadEvent as e:
                    log.warning("skipping event folder: %s", e)
                    seen.bad.add(path)
                    continue
                if ev["rebuilt"]:
                    log.warning("%s: event.json unusable, times estimated from the folder name",
                                path)
                items.append((path, ev, device_id))
            if settled:
                seen.day_mtime[prefix] = mtime
            else:
                seen.day_mtime.pop(prefix, None)

    added = record(conn, items, now) if items else 0
    seen.db_state = _db_state(conn)
    return added
