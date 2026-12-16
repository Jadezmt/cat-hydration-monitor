"""Keeps the frames on the Pi's SD card within bounds.

Two rules, applied by `run` (the worker calls it about once a day):

- Heartbeat frames are deleted once they are older than a number of days.
- Event frames are deleted only while the events are larger than a size cap,
  oldest first, in this order: events judged as something other than
  drinking, then events judged as drinking, then events not judged yet. An
  event that a person has labelled is never touched.

"The events" are those of every camera together: this Pi's own in
`events/`, and the ones other cameras uploaded in `devices/<id>/events/`.
One cap covers them all, and the oldest go first whichever camera they
came from.

With the defaults nothing is deleted from events until they pass 10 GB, which
at 640x480 is several hundred thousand frames. The limits can be changed in
the `settings` table:

    retention_events_max_gb   size cap for the events folder, default 10; 0 = never delete
    retention_heartbeat_days  days of heartbeat frames to keep, default 14; 0 = keep all

A pruned event keeps its row, its verdicts and its place in the statistics;
only its frame files go. Its `frames` column becomes '[]' (n_frames keeps the
original count), which is how the rest of the app can tell.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from . import config, db, sessions

log = logging.getLogger("polo.retention")

EVENTS_MAX_GB = 10.0
HEARTBEAT_DAYS = 14.0
SETTING_EVENTS_MAX_GB = "retention_events_max_gb"
SETTING_HEARTBEAT_DAYS = "retention_heartbeat_days"

# events.path of a closed event folder, local or uploaded.
_EVENT_PATH = re.compile(r"(?:devices/[1-9][0-9]*/)?events/[^/.][^/]*/[^/.][^/]*")
# Folders still being written: by capture.py, or by an upload in progress.
_UNFINISHED = (".open", ".part")
# An upload that stopped halfway leaves a ".part" folder. The next attempt
# for the same event replaces it; one that is never retried is removed here.
STALE_PART_S = 24 * 3600.0


def _number(conn: sqlite3.Connection, key: str, default: float) -> float:
    text = db.get_setting(conn, key)
    if text is None or not text.strip():
        return default
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if value < 0 or value != value:
        log.warning("setting %s = %r is not a number of zero or more; using %s", key, text, default)
        return default
    return value


def limits(conn: sqlite3.Connection) -> tuple[int, float]:
    """(size cap for events in bytes, days of heartbeats to keep); 0 = no limit."""
    return (int(_number(conn, SETTING_EVENTS_MAX_GB, EVENTS_MAX_GB) * 1e9),
            _number(conn, SETTING_HEARTBEAT_DAYS, HEARTBEAT_DAYS))


def _tree_bytes(path: str) -> int:
    total = 0
    try:
        with os.scandir(path) as entries:
            for e in entries:
                try:
                    if e.is_dir(follow_symlinks=False):
                        total += _tree_bytes(e.path)
                    else:
                        total += e.stat(follow_symlinks=False).st_size
                except OSError:
                    pass  # deleted while we were looking
    except OSError:
        pass
    return total


# data_dir -> {"events/<day>/<time>": bytes}. A closed event folder never
# changes, so its files are sized once per process, not once per call.
_sizes: dict[str, dict[str, int]] = {}


def _event_roots(data_dir: Path) -> list[str]:
    """Every folder that holds day folders of events, relative to data_dir:
    "events" and "devices/<id>/events" for each camera that has uploaded."""
    roots = ["events"]
    try:
        with os.scandir(data_dir / "devices") as entries:
            roots += sorted(f"devices/{e.name}/events" for e in entries
                            if e.name.isdigit() and e.is_dir())
    except OSError:
        pass
    return roots


def event_sizes(data_dir: Path | str = config.DATA_DIR) -> dict[str, int]:
    """Size in bytes of every event folder on disk, of every camera, keyed by
    its path relative to data_dir. Folders still being written are included
    (and re-measured on every call)."""
    data_dir = Path(data_dir)
    cache = _sizes.setdefault(str(data_dir), {})
    found: dict[str, int] = {}
    for root in _event_roots(data_dir):
        try:
            days = [d for d in os.scandir(data_dir / root) if d.is_dir()]
        except OSError:
            continue
        for day in days:
            try:
                entries = [e for e in os.scandir(day.path) if e.is_dir()]
            except OSError:
                continue
            for e in entries:
                rel = f"{root}/{day.name}/{e.name}"
                if e.name.endswith(_UNFINISHED):
                    found[rel] = _tree_bytes(e.path)
                else:
                    found[rel] = cache[rel] if rel in cache else _tree_bytes(e.path)
    cache.clear()
    cache.update({k: v for k, v in found.items() if not k.endswith(_UNFINISHED)})
    return found


def events_bytes(data_dir: Path | str = config.DATA_DIR) -> int:
    """Total size of the event folders of every camera."""
    return sum(event_sizes(data_dir).values())


def _event_dir(data_dir: Path, rel: str) -> Path | None:
    """The folder for an events.path value, or None if the value is not
    plainly a closed event folder (nothing else may ever be deleted)."""
    if not _EVENT_PATH.fullmatch(rel) or rel.endswith(_UNFINISHED):
        return None
    return data_dir / rel


def run(conn: sqlite3.Connection, data_dir: Path | str = config.DATA_DIR,
        now: float | None = None) -> dict:
    """Applies both rules once. Returns what it did:
    heartbeat_days_deleted, events_pruned, bytes_freed, events_bytes (after),
    over_cap (True if the cap could not be met without touching protected data),
    parts_deleted (abandoned uploads removed).
    """
    data_dir = Path(data_dir)
    now = time.time() if now is None else now
    max_bytes, heartbeat_days = limits(conn)
    out = {"heartbeat_days_deleted": 0, "events_pruned": 0, "bytes_freed": 0,
           "events_bytes": 0, "over_cap": False, "parts_deleted": 0}

    if heartbeat_days > 0:
        _prune_heartbeats(data_dir, now, heartbeat_days, out)
    _prune_stale_parts(data_dir, out)

    sizes = event_sizes(data_dir)
    total = sum(sizes.values())
    if max_bytes > 0 and total > max_bytes:
        total = _prune_events(conn, data_dir, sizes, total, max_bytes, out)
    _finish_pruning(conn, data_dir, out)
    out["events_bytes"] = events_bytes(data_dir) if out["events_pruned"] else total
    out["over_cap"] = max_bytes > 0 and out["events_bytes"] > max_bytes
    if out["over_cap"]:
        log.warning("events use %.2f GB, over the %.2f GB cap, and nothing more may be deleted",
                    out["events_bytes"] / 1e9, max_bytes / 1e9)
    return out


def _prune_heartbeats(data_dir: Path, now: float, keep_days: float, out: dict) -> None:
    """Deletes whole days of heartbeat frames. A day goes once all of it is
    older than keep_days."""
    cutoff = datetime.fromtimestamp(now) - timedelta(days=keep_days)
    try:
        days = [d for d in os.scandir(data_dir / "heartbeat") if d.is_dir()]
    except OSError:
        return
    for day in days:
        try:
            day_end = datetime.combine(date.fromisoformat(day.name), datetime.min.time()) \
                + timedelta(days=1)
        except ValueError:
            continue  # not one of ours
        if day_end <= cutoff:
            size = _tree_bytes(day.path)
            shutil.rmtree(day.path, ignore_errors=True)
            out["heartbeat_days_deleted"] += 1
            out["bytes_freed"] += size
            log.info("deleted heartbeat frames of %s (%.1f MB)", day.name, size / 1e6)


def _prune_stale_parts(data_dir: Path, out: dict) -> None:
    """Removes what is left of uploads that stopped halfway and were never
    tried again. The age is judged by the file system's clock, not `now`: a
    folder being written at this moment must never look old."""
    cutoff = time.time() - STALE_PART_S
    for root in _event_roots(data_dir)[1:]:      # only uploads leave ".part" folders
        try:
            days = [d for d in os.scandir(data_dir / root) if d.is_dir()]
        except OSError:
            continue
        for day in days:
            try:
                parts = [e for e in os.scandir(day.path)
                         if e.name.endswith(".part") and e.is_dir(follow_symlinks=False)
                         and e.stat(follow_symlinks=False).st_mtime < cutoff]
            except OSError:
                continue
            for e in parts:
                size = _tree_bytes(e.path)
                shutil.rmtree(e.path, ignore_errors=True)
                out["parts_deleted"] += 1
                out["bytes_freed"] += size
                log.info("deleted an abandoned upload: %s/%s/%s", root, day.name, e.name)


def _prune_events(conn: sqlite3.Connection, data_dir: Path, sizes: dict[str, int],
                  total: int, max_bytes: int, out: dict) -> int:
    """Marks events as pruned, least valuable first, until the folder would
    fit under the cap. The files are removed by _finish_pruning."""
    rows = conn.execute(
        """SELECT e.id, e.path, v.label,
                  CASE WHEN v.label IS NULL THEN 2 WHEN v.label = 'drinking' THEN 1 ELSE 0 END AS tier
           FROM events e
           LEFT JOIN event_verdict v ON v.event_id = e.id
           WHERE e.frames != '[]'
             AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.event_id = e.id)
           ORDER BY tier, e.start_ts""").fetchall()
    victims, drinking = [], False
    for r in rows:
        if total <= max_bytes:
            break
        if _event_dir(data_dir, r["path"]) is None or r["path"] not in sizes:
            continue
        victims.append(r["id"])
        total -= sizes[r["path"]]
        drinking = drinking or r["label"] == "drinking"
    if victims:
        with conn:
            conn.executemany("UPDATE events SET frames = '[]' WHERE id = ?",
                             [(i,) for i in victims])
        if drinking:
            sessions.rebuild(conn)  # their sessions lose the snapshot picture
        log.info("events over the cap: pruning the frames of %d events", len(victims))
    return total


def _finish_pruning(conn: sqlite3.Connection, data_dir: Path, out: dict) -> None:
    """Removes the folder of every event marked as pruned. Marking comes
    first and is committed, so a crash in between is completed here on the
    next run instead of leaving files nobody accounts for."""
    sizes = _sizes.get(str(data_dir), {})
    emptied = set()
    for r in conn.execute("SELECT path FROM events WHERE frames = '[]' AND n_frames > 0"):
        folder = _event_dir(data_dir, r["path"])
        if folder is None or not folder.is_dir():
            continue
        size = sizes.get(r["path"]) or _tree_bytes(str(folder))
        shutil.rmtree(folder, ignore_errors=True)
        out["events_pruned"] += 1
        out["bytes_freed"] += size
        emptied.add(folder.parent)
    for day in emptied:
        try:
            day.rmdir()  # only succeeds when the day has no events left
        except OSError:
            pass
