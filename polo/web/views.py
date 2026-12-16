"""Queries that shape rows for particular pages (lists, details, the label
queue). Numbers and aggregates live in polo.stats; this module is about
which rows a page shows and what each one needs to be drawn."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from .. import stats
from ..cats import AT_BOWL, NOT_ASKED
from . import formatting

SESSIONS_PER_PAGE = 30
EVENTS_PER_PAGE = 30


media_url = formatting.media_url


def frame_list(path: str, frames_json: str) -> list[dict]:
    return [{"src": media_url(f"{path}/{f['file']}"), "t": f["t"], "file": f["file"]}
            for f in json.loads(frames_json or "[]")]


def _json_list(text: str | None) -> list:
    try:
        value = json.loads(text or "[]")
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def _thumb(path: str, frames_json: str, start_s: float | None, end_s: float | None) -> str | None:
    """The frame in the middle of the drinking span, or of the event."""
    frames = json.loads(frames_json or "[]")
    if not frames:
        return None
    if start_s is None or end_s is None:
        start_s, end_s = frames[0]["t"], frames[-1]["t"]
    mid = (start_s + end_s) / 2
    best = min(frames, key=lambda f: abs(f["t"] - mid))
    return media_url(f"{path}/{best['file']}")


# --- sessions ----------------------------------------------------------------

_SESSION_SQL = """
    SELECT s.id, s.start_ts, s.end_ts, s.duration_s, s.n_events, s.snapshot,
           s.cat_id, s.device_id,
           (SELECT MIN(se.event_id) FROM session_events se WHERE se.session_id = s.id) AS event_id,
           (SELECT GROUP_CONCAT(se.event_id) FROM session_events se
            WHERE se.session_id = s.id) AS event_ids,
           (SELECT COUNT(*) FROM session_events se JOIN labels l ON l.event_id = se.event_id
            WHERE se.session_id = s.id) AS n_checked
    FROM sessions s """


def _session(row: sqlite3.Row) -> dict:
    s = dict(row)
    s["snapshot_url"] = media_url(s["snapshot"])
    s["confirmed"] = s["n_checked"] >= s["n_events"]
    return s


def session_days(conn: sqlite3.Connection, before_ts: float | None = None,
                 limit: int = SESSIONS_PER_PAGE,
                 cat_id: int | None = None) -> tuple[list[dict], float | None]:
    """Sessions newest first, grouped by local day, always in whole days.
    `cat_id` as in polo.stats: None for every cat, an id, or stats.UNIDENTIFIED.

    Returns (days, cursor): each day is {"date", "sessions", "count",
    "drinking_s"}; cursor is the before_ts for the next page, or None at the end.
    """
    whose = stats._cat_sql("s.cat_id")
    args = {"before": float("inf") if before_ts is None else before_ts, "limit": limit,
            "cat": cat_id}
    rows = conn.execute(_SESSION_SQL + f"WHERE s.start_ts < :before AND {whose} "
                        "ORDER BY s.start_ts DESC LIMIT :limit", args).fetchall()
    if not rows:
        return [], None
    # Finish the last day on the page rather than cutting it in half.
    day0 = stats.day_start(stats.local_date(rows[-1]["start_ts"]))
    args.update(before=rows[-1]["start_ts"], day0=day0)
    rows += conn.execute(
        _SESSION_SQL + f"WHERE s.start_ts < :before AND s.start_ts >= :day0 AND {whose} "
        "ORDER BY s.start_ts DESC", args).fetchall()
    days: list[dict] = []
    for r in rows:
        d = stats.local_date(r["start_ts"])
        if not days or days[-1]["date"] != d:
            days.append({"date": d, "sessions": [], "count": 0, "drinking_s": 0.0})
        days[-1]["sessions"].append(_session(r))
        days[-1]["count"] += 1
        days[-1]["drinking_s"] += r["duration_s"]
    more = conn.execute(f"SELECT 1 FROM sessions s WHERE s.start_ts < :day0 AND {whose} LIMIT 1",
                        args).fetchone()
    return days, (day0 if more else None)


def session_of_event(conn: sqlite3.Connection, event_id: int) -> dict | None:
    """The session that currently contains an event, with its events in order."""
    row = conn.execute(
        _SESSION_SQL + "JOIN session_events x ON x.session_id = s.id WHERE x.event_id = ?",
        (event_id,)).fetchone()
    if row is None:
        return None
    s = _session(row)
    ids = [r[0] for r in conn.execute(
        "SELECT se.event_id FROM session_events se JOIN events e ON e.id = se.event_id "
        "WHERE se.session_id = ? ORDER BY e.start_ts", (s["id"],))]
    s["events"] = [event_detail(conn, i) for i in ids]
    return s


# --- events ------------------------------------------------------------------

_EVENT_SQL = """
    SELECT e.id, e.path, e.start_ts, e.end_ts, e.n_frames, e.frames, e.closed_by, e.device_id,
           v.cat_id AS model_cat_id, v.cat_note, l.cat_id AS human_cat_id,
           v.label AS model_label, v.confidence, v.note, v.model, v.prompt_id, v.thinking,
           v.latency_ms, v.created_ts AS judged_ts, v.frames_used, v.frame_labels,
           v.drink_start_s AS model_start_s, v.drink_end_s AS model_end_s,
           l.label AS human_label, l.source AS label_source, l.updated_ts AS label_ts,
           l.drink_start_s AS human_start_s, l.drink_end_s AS human_end_s,
           u.username AS label_user,
           COALESCE(l.label, v.label) AS label
    FROM events e
    LEFT JOIN event_verdict v ON v.event_id = e.id
    LEFT JOIN labels l ON l.event_id = e.id
    LEFT JOIN users u ON u.id = l.user_id """


def _event(row: sqlite3.Row) -> dict:
    e = dict(row)
    e["duration_s"] = e["end_ts"] - e["start_ts"]
    # Retention deletes old frames but keeps the row: frames becomes '[]'
    # while n_frames still says how many there were.
    e["pruned"] = e["n_frames"] > 0 and not _json_list(e["frames"])
    human = e["human_label"] is not None
    start_s = e["human_start_s"] if human else e["model_start_s"]
    end_s = e["human_end_s"] if human else e["model_end_s"]
    e["span"] = (start_s, end_s) if e["label"] == "drinking" and start_s is not None \
        and end_s is not None else None
    e["thumb_url"] = _thumb(e["path"], e["frames"], *(e["span"] or (None, None)))
    # Which cat, as the view event_effective has it: a person's choice wins,
    # and only a cat at the bowl is anybody's.
    e["at_bowl"] = e["label"] in AT_BOWL
    e["cat_id"] = None
    if e["at_bowl"]:
        e["cat_id"] = e["human_cat_id"] if e["human_cat_id"] is not None else e["model_cat_id"]
    # What the identity step said. An empty note means it was never a
    # question (one cat in the household when the event was judged).
    note = e["cat_note"] or ""
    e["cat_not_asked"] = note[len(NOT_ASKED):] if note.startswith(NOT_ASKED) else None
    e["cat_reason"] = "" if e["cat_not_asked"] is not None else note
    if e["model_label"] is None:
        e["state"] = "checked" if human else "pending"
    elif not human:
        e["state"] = "unchecked"
    else:
        e["state"] = "confirmed" if e["human_label"] == e["model_label"] else "corrected"
    return e


_EVENT_CAT_SQL = ("CASE WHEN COALESCE(l.label, v.label) IN ('drinking', 'sniffing') "
                  "THEN COALESCE(l.cat_id, v.cat_id) END")


def event_rows(conn: sqlite3.Connection, label: str = "", checked: str = "",
               before_ts: float | None = None, limit: int = EVENTS_PER_PAGE,
               cat_id: int | None = None) -> tuple[list[dict], float | None]:
    """Events newest first. label: one of core.LABELS (the effective label) or
    "pending" (nothing has judged or labelled it yet); checked: "yes" / "no"
    (whether a person has labelled it); cat_id: a cat's events, or
    stats.UNIDENTIFIED for events with a cat at the bowl that nobody could
    name. Returns (rows, cursor)."""
    where, args = ["e.start_ts < ?"], [float("inf") if before_ts is None else before_ts]
    if label == "pending":
        where.append("COALESCE(l.label, v.label) IS NULL")
    elif label:
        where.append("COALESCE(l.label, v.label) = ?")
        args.append(label)
    if checked == "yes":
        where.append("l.event_id IS NOT NULL")
    elif checked == "no":
        where.append("l.event_id IS NULL")
    if cat_id == stats.UNIDENTIFIED:
        where.append(f"COALESCE(l.label, v.label) IN ('drinking', 'sniffing') "
                     f"AND {_EVENT_CAT_SQL} IS NULL")
    elif cat_id is not None:
        where.append(f"{_EVENT_CAT_SQL} = ?")
        args.append(cat_id)
    rows = conn.execute(_EVENT_SQL + "WHERE " + " AND ".join(where) +
                        " ORDER BY e.start_ts DESC LIMIT ?", (*args, limit + 1)).fetchall()
    cursor = rows[limit - 1]["start_ts"] if len(rows) > limit else None
    return [_event(r) for r in rows[:limit]], cursor


def event_detail(conn: sqlite3.Connection, event_id: int) -> dict | None:
    row = conn.execute(_EVENT_SQL + "WHERE e.id = ?", (event_id,)).fetchone()
    if row is None:
        return None
    e = _event(row)
    e["frame_list"] = frame_list(e["path"], e["frames"])
    e["frames_seen"] = set(_json_list(e["frames_used"]))
    # What the model said about single frames, when its strategy works that way.
    e["frame_verdicts"] = {f["file"]: f.get("label") for f in _json_list(e["frame_labels"])
                           if isinstance(f, dict) and "file" in f}
    attempts = conn.execute(
        "SELECT COUNT(*) AS n, MAX(created_ts) AS last_ts FROM judgments "
        "WHERE event_id = ? AND run = 'production' AND error IS NOT NULL", (event_id,)).fetchone()
    e["failed_attempts"] = attempts["n"]
    e["last_error"] = None
    if attempts["n"]:
        e["last_error"] = conn.execute(
            "SELECT error, created_ts FROM judgments WHERE event_id = ? AND run = 'production' "
            "AND error IS NOT NULL ORDER BY id DESC LIMIT 1", (event_id,)).fetchone()
    session = conn.execute("SELECT MIN(x.event_id) FROM session_events x WHERE x.session_id = "
                           "(SELECT session_id FROM session_events WHERE event_id = ?)",
                           (event_id,)).fetchone()[0]
    e["session_event_id"] = session
    older = conn.execute("SELECT id FROM events WHERE start_ts < ? ORDER BY start_ts DESC LIMIT 1",
                         (e["start_ts"],)).fetchone()
    newer = conn.execute("SELECT id FROM events WHERE start_ts > ? ORDER BY start_ts LIMIT 1",
                         (e["start_ts"],)).fetchone()
    e["older_id"] = older[0] if older else None
    e["newer_id"] = newer[0] if newer else None
    return e


# --- the blind label queue ---------------------------------------------------

def blind_event(conn: sqlite3.Connection, event_id: int) -> dict | None:
    """What the Label page may know about an event: its frames and its times.
    Deliberately no join to judgments, so nothing the model said can reach
    the page. Includes the existing label only when it is a blind one."""
    row = conn.execute(
        """SELECT e.id, e.path, e.start_ts, e.end_ts, e.n_frames, e.frames,
                  l.label AS human_label, l.source AS label_source,
                  l.drink_start_s AS human_start_s, l.drink_end_s AS human_end_s
           FROM events e LEFT JOIN labels l ON l.event_id = e.id WHERE e.id = ?""",
        (event_id,)).fetchone()
    if row is None:
        return None
    e = dict(row)
    e["duration_s"] = e["end_ts"] - e["start_ts"]
    e["frame_list"] = frame_list(e["path"], e["frames"])
    e["pruned"] = not e["frame_list"]       # nothing to look at: cannot be labelled
    return e


def next_unlabelled(conn: sqlite3.Connection, after_ts: float | None = None) -> int | None:
    """The oldest event without any label, after after_ts when given; wraps
    round to the oldest one when nothing later is left. Events whose frames
    retention has deleted are skipped: there is nothing left to judge by."""
    sql = ("SELECT e.id FROM events e LEFT JOIN labels l ON l.event_id = e.id "
           "WHERE l.event_id IS NULL AND e.frames NOT IN ('[]', '') AND e.start_ts > ? "
           "ORDER BY e.start_ts LIMIT 1")
    row = conn.execute(sql, (after_ts if after_ts is not None else -1.0,)).fetchone()
    if row is None and after_ts is not None:
        row = conn.execute(sql, (-1.0,)).fetchone()
    return row[0] if row else None


def last_blind(conn: sqlite3.Connection, user_id: int) -> int | None:
    """The event this person labelled blind most recently (for "Back")."""
    row = conn.execute("SELECT event_id FROM labels WHERE source = 'blind' AND user_id = ? "
                       "ORDER BY updated_ts DESC LIMIT 1", (user_id,)).fetchone()
    return row[0] if row else None


# --- system ------------------------------------------------------------------

def heartbeat(data_dir: Path) -> dict | None:
    """The newest heartbeat frame the camera saved: {"url", "ts"}.

    pi/capture.py writes heartbeat/<YYYY-MM-DD>/<HHMMSS>.jpg in local time; the
    time comes from the name, falling back to the file's modification time."""
    root = data_dir / "heartbeat"
    try:
        days = sorted((d for d in root.iterdir() if d.is_dir()), reverse=True)
    except OSError:
        return None
    for day in days:
        try:
            files = sorted((f for f in day.iterdir() if f.suffix.lower() == ".jpg"), reverse=True)
        except OSError:
            continue
        if files:
            newest = files[0]
            try:
                ts = datetime.strptime(f"{day.name} {newest.stem}", "%Y-%m-%d %H%M%S").timestamp()
            except ValueError:
                ts = newest.stat().st_mtime
            return {"url": media_url(f"heartbeat/{day.name}/{newest.name}"), "ts": ts}
    return None
