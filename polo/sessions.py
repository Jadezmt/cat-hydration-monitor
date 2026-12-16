"""Turns drinking events into drinking sessions.

A cat that pauses mid-drink, or a drink that hits the capture script's length
cap, produces several events. Sessions merge drinking spans that are close
together, so the website counts one visit to the bowl once.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime

from . import config, db


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def gap_setting(conn: sqlite3.Connection) -> float:
    """The owner's session gap from Settings, or the configured default.

    Every caller must end up with the same gap, or the worker and the website
    would keep rewriting each other's sessions.
    """
    try:
        value = float(db.get_setting(conn, "session_gap_s") or "")
    except ValueError:
        return config.SESSION_GAP_S
    return value if value > 0 else config.SESSION_GAP_S


def rebuild(conn: sqlite3.Connection, gap_s: float | None = None) -> int:
    """Replaces the sessions table from the current effective labels.

    Call it after anything that changes them: a new production verdict, or a
    person adding, changing or removing a label. Returns the number of sessions.
    """
    if gap_s is None:
        gap_s = gap_setting(conn)
    rows = conn.execute(
        """SELECT e.id, e.path, e.start_ts, e.end_ts, e.frames, e.device_id,
                  x.drink_start_s, x.drink_end_s, x.cat_id
           FROM event_effective x JOIN events e ON e.id = x.event_id
           WHERE x.label = 'drinking'
           ORDER BY e.start_ts""").fetchall()

    # Each drinking event contributes one span; without a finer estimate the
    # span is the whole event.
    spans = []
    for r in rows:
        length = r["end_ts"] - r["start_ts"]
        a = r["drink_start_s"] if r["drink_start_s"] is not None else 0.0
        b = r["drink_end_s"] if r["drink_end_s"] is not None else length
        a = min(max(a, 0.0), length)
        b = min(max(b, a), length)
        spans.append((r["start_ts"] + a, r["start_ts"] + b, r))
    spans.sort(key=lambda s: s[0])

    # Spans merge only with spans of the same cat at the same camera. An
    # unidentified cat (cat_id NULL) is its own group per camera.
    groups: list[list] = []
    current: dict[tuple, list] = {}
    for span in spans:
        key = (span[2]["cat_id"], span[2]["device_id"])
        group = current.get(key)
        if group is not None and span[0] - max(s[1] for s in group) <= gap_s:
            group.append(span)
        else:
            current[key] = [span]
            groups.append(current[key])
    groups.sort(key=lambda g: g[0][0])

    with conn:
        conn.execute("DELETE FROM sessions")  # session_events rows go with them
        for group in groups:
            start, end = group[0][0], max(s[1] for s in group)
            # Time actually spent drinking, not counting pauses between spans.
            duration = sum(s[1] - s[0] for s in group)
            cur = conn.execute(
                "INSERT INTO sessions(started_at, ended_at, start_ts, end_ts, duration_s, "
                "n_events, snapshot, cat_id, device_id) VALUES(?,?,?,?,?,?,?,?,?)",
                (_iso(start), _iso(end), start, end, duration, len(group), _snapshot(group[0]),
                 group[0][2]["cat_id"], group[0][2]["device_id"]))
            conn.executemany("INSERT INTO session_events(session_id, event_id) VALUES(?, ?)",
                             [(cur.lastrowid, s[2]["id"]) for s in group])
    return len(groups)


def _snapshot(span) -> str | None:
    """The frame nearest the middle of the span, as a path relative to DATA_DIR."""
    start, end, row = span
    frames = json.loads(row["frames"])
    if not frames:
        return None
    mid = (start + end) / 2 - row["start_ts"]
    best = min(frames, key=lambda f: abs(f["t"] - mid))
    return f"{row['path']}/{best['file']}"
