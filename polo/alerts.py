"""Decides when the owner should be told something, and records it once.

Owned by the alerts feature. The worker calls `tick` at the end of every pass.

An alert is one row of the `alerts` table. Its `dedupe_key` names the
occurrence, so however often a rule is checked while the same thing is going
on, there is one row and one message. The rules:

  low_intake       <cat> has had well under its usual amount for this time of
                   day (the home page's own test: polo.stats.compare with the
                   setting alert_low_pct), and that has stayed true for
                   LOW_HOLD_S. Key low_intake:<cat>:<date>: once a day per cat.
  long_gap         <cat> has not drunk for more than alert_gap_hours (0 = off)
                   while the camera was watching. Key
                   long_gap:<cat>:<end of the last drink>:x<n>: once when the
                   gap passes the limit, again at twice and at three times the
                   limit (GAP_LEVELS), then no more for that gap.
  camera_quiet     an enabled camera has not been heard from for
                   alert_camera_quiet_min minutes (default 45, 0 = off). Key
                   camera_quiet:dev<id>:<its last sign of life>: once per outage.
  judging_stopped  the model server has been unusable for
                   alert_judge_stopped_min minutes (default 60, 0 = off) while
                   events wait. Key judging_stopped:<when it last worked>,
                   and judging_stopped:<when it last worked>:d<n> once on each
                   further day the same outage lasts (REPEAT_OUTAGE_S): while
                   it lasts no drink is counted and the two drinking rules
                   wait, so one message on the first day must not be the
                   only one.
  weekly_report    raised by polo.reports. test: the "send a test message" button.

What keeps the two drinking rules from crying wolf:

- They are not raised during quiet hours (polo.notify), so nobody is told at
  3 am and the message is about the morning's facts, not the night's. The
  exception is a gap at twice the limit or more, which is urgent.
- A gap must contain some waking hours (MIN_AWAKE_GAP_S): a gap that is
  simply the night is not news, whatever the limit is set to.
- No drinks is only news if the camera was looking: they wait while a camera
  is quiet or events are still to be judged, time the local camera was off
  does not count towards a gap, and a day the camera mostly missed is not
  called low.
- With several cats, drinks nobody could put a name to count for every cat
  before its day is called low or its gap long.
- The two do not repeat each other: a day without any drink is not also
  reported as "low" once its gap has been, and the first gap warning waits
  GAP_AFTER_LOW_S after a "low" one.

Delivery is by email (polo.notify), if an admin has set it up. It is tried as
soon as an alert exists and, when it fails, again after RETRY_S, for
MAX_DELIVERY_AGE_S at most. The reason is kept on the row (`error`). During
quiet hours only urgent alerts go out; the rest wait for the morning.

SD card: `tick` returns at once unless a check is due (rules every
CHECK_EVERY_S, deliveries every DELIVER_EVERY_S). A check reads; the
database is written only when an alert is created or the outcome of a
delivery changes. Rows older than KEEP_DAYS are deleted.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from . import db, notify, stats
from .web.formatting import clock, duration, moment, plural

log = logging.getLogger("polo.alerts")

CHECK_EVERY_S = 300.0
DELIVER_EVERY_S = 60.0
# Wait before the second try to send, the third try, ...; the last value repeats.
RETRY_S = (60.0, 300.0, 900.0, 3600.0, 3 * 3600.0)
# An alert that could not be sent for this long is left on the site.
MAX_DELIVERY_AGE_S = 48 * 3600.0
MAX_PER_PASS = 20
KEEP_DAYS = 400
KEEP_TEST_DAYS = 30
PRUNE_EVERY_S = 24 * 3600.0
MAX_BODY = 700

# "Low" must have been true for this long before anyone is told.
LOW_HOLD_S = 45 * 60.0
# A long gap is reported at 1x, 2x and 3x the limit.
GAP_LEVELS = 3
# From this level on a gap alert is urgent: it ignores quiet hours.
URGENT_GAP_LEVEL = 2
# A gap must include this much time outside the night (or the whole limit, if
# that is shorter) before it is worth a message.
MIN_AWAKE_GAP_S = 6 * 3600.0
# After a "drinking less" alert, the first warning about a gap waits this long:
# it would say the same thing again.
GAP_AFTER_LOW_S = 6 * 3600.0
# The night, when no quiet hours are set.
DEFAULT_NIGHT = notify.parse_quiet(notify.DEFAULT_QUIET_HOURS)

DEFAULT_CAMERA_QUIET_MIN = 45.0     # settings key alert_camera_quiet_min
DEFAULT_JUDGE_STOPPED_MIN = 60.0    # settings key alert_judge_stopped_min
# A model outage that goes on is reported again this often.
REPEAT_OUTAGE_S = 24 * 3600.0
# The capture script saves a heartbeat frame every 10 minutes. Two frames
# further apart than this were separated by an outage.
MAX_BEAT_GAP_S = 30 * 60.0
# A remote camera checks in every 5 minutes (polo.devices.QUIET_AFTER_S).
REMOTE_STALE_S = 15 * 60.0
HEARTBEAT_LOOKBACK_DAYS = 15
# Below this share of the day so far on camera, the day cannot be called low.
MIN_COVERAGE = 0.75
# The camera rule waits this long after the worker starts: after a power cut
# the worker is back before the camera's first heartbeat.
STARTUP_GRACE_S = 15 * 60.0
# polo.worker.MAX_ATTEMPTS: an event that failed this often is not waiting any more.
GIVEN_UP_AFTER = 3

KINDS = {
    # kind: (name on the site, tone, where its link goes)
    "low_intake": ("Drinking less", "crit", "/"),
    "long_gap": ("No drink", "crit", "/"),
    "camera_quiet": ("Camera", "warn", "/system"),
    "judging_stopped": ("Model", "warn", "/system"),
    "weekly_report": ("Weekly report", "info", "/reports"),
    "test": ("Test", "info", "/alerts"),
}


@dataclass(frozen=True)
class Found:
    """Something a rule wants the owner to know."""
    kind: str
    key: str
    title: str
    body: str
    cat_id: int | None = None
    device_id: int | None = None


@dataclass
class Trouble:
    """Sending is failing: how often in a row, when to try next, and why."""
    failures: int
    next_try: float
    error: str


@dataclass
class State:
    """What `tick` remembers between passes. Nothing here needs to survive a
    restart: the rows and their dedupe keys do."""
    started: float
    next_check: float = 0.0
    next_delivery: float = 0.0
    next_prune: float = 0.0
    low_since: dict[str, float] = field(default_factory=dict)
    trouble: Trouble | None = None


def state_of(worker, now: float) -> State:
    st = vars(worker).get("_alerts_state")
    if st is None:
        st = vars(worker)["_alerts_state"] = State(started=now)
    return st


def tick(worker, now: float) -> None:
    """Checks the alert rules (cheaply, and not on every pass) and sends what is new."""
    st = state_of(worker, now)
    if now >= st.next_check:
        st.next_check = now + CHECK_EVERY_S
        if check(worker.conn, worker.data_dir, now, st):
            st.next_delivery = now
        if now >= st.next_prune:
            st.next_prune = now + PRUNE_EVERY_S
            prune(worker.conn, now)
    if now >= st.next_delivery:
        st.next_delivery = now + DELIVER_EVERY_S
        deliver(worker.conn, now, st)


# --- settings ----------------------------------------------------------------

def _number(conn: sqlite3.Connection, key: str, default: float) -> float:
    try:
        return float(db.get_setting(conn, key, "") or default)
    except ValueError:
        return default


def thresholds(conn: sqlite3.Connection) -> dict:
    return {
        "low_pct": _number(conn, "alert_low_pct", stats.DEFAULT_LOW_PCT),
        "gap_hours": _number(conn, "alert_gap_hours", stats.DEFAULT_GAP_ALERT_H),
        "camera_quiet_min": _number(conn, "alert_camera_quiet_min", DEFAULT_CAMERA_QUIET_MIN),
        "judge_stopped_min": _number(conn, "alert_judge_stopped_min", DEFAULT_JUDGE_STOPPED_MIN),
        "weekly_report": (db.get_setting(conn, "alert_weekly_report", "1") or "1").strip() != "0",
    }


def cat_scopes(conn: sqlite3.Connection) -> list[dict]:
    """Whose drinking is watched: [{"id", "name", "filter", "key"}].

    `filter` is the cat_id to hand to polo.stats. With one cat in the home it
    is None (every drink is that cat's, named or not), which is also what the
    home page counts."""
    cats = [dict(r) for r in conn.execute(
        "SELECT id, name FROM cats WHERE active = 1 ORDER BY id")]
    if not cats:
        return [{"id": None, "name": "Your cat", "filter": None, "key": "all"}]
    if len(cats) == 1:
        return [{"id": cats[0]["id"], "name": cats[0]["name"], "filter": None,
                 "key": f"cat{cats[0]['id']}"}]
    return [{"id": c["id"], "name": c["name"], "filter": c["id"], "key": f"cat{c['id']}"}
            for c in cats]


# --- the cameras -------------------------------------------------------------

def heartbeats(data_dir: Path | str, t0: float, t1: float) -> list[float]:
    """When the local camera saved its check-in frames between t0 and t1,
    oldest first (DATA_DIR/heartbeat/<date>/<HHMMSS>.jpg, local time)."""
    root = Path(data_dir) / "heartbeat"
    out: list[float] = []
    day, last = stats.local_date(t0), stats.local_date(t1)
    if (last - day).days > 40:           # never list more folders than a report needs
        day = last - timedelta(days=40)
    while day <= last:
        try:
            names = os.listdir(root / day.isoformat())
        except OSError:
            names = []
        for name in names:
            stem, ext = os.path.splitext(name)
            if ext.lower() != ".jpg":
                continue
            try:
                ts = datetime.strptime(f"{day.isoformat()} {stem}", "%Y-%m-%d %H%M%S").timestamp()
            except ValueError:
                continue
            if t0 <= ts <= t1:
                out.append(ts)
        day += timedelta(days=1)
    out.sort()
    return out


def last_heartbeat(data_dir: Path | str, now: float) -> float | None:
    """The local camera's newest check-in at or before `now`; None if there
    is none in the last HEARTBEAT_LOOKBACK_DAYS."""
    day = stats.local_date(now)
    for _ in range(HEARTBEAT_LOOKBACK_DAYS + 1):
        beats = heartbeats(data_dir, stats.day_start(day),
                           min(now, stats.day_start(day + timedelta(days=1)) - 1))
        if beats:
            return beats[-1]
        day -= timedelta(days=1)
    return None


def watched_seconds(beats: list[float], t0: float, t1: float) -> float:
    """How much of t0..t1 the local camera was running, judged by its
    check-ins: a stretch between two check-ins counts unless it is longer
    than MAX_BEAT_GAP_S."""
    points = [t0] + [b for b in beats if t0 < b < t1] + [t1]
    return sum(b - a for a, b in zip(points, points[1:]) if b - a <= MAX_BEAT_GAP_S)


def cameras(conn: sqlite3.Connection, data_dir: Path | str, now: float) -> list[dict]:
    """Every enabled camera with its last sign of life (`seen_ts`, None =
    never heard from) and whether that is too long ago to trust that it is
    recording (`stale`)."""
    out = []
    for r in conn.execute("SELECT id, name, bowl, kind, last_seen_ts FROM devices "
                          "WHERE enabled = 1 ORDER BY id"):
        cam = dict(r)
        local = cam["kind"] == "local"
        cam["seen_ts"] = last_heartbeat(data_dir, now) if local else cam["last_seen_ts"]
        limit = MAX_BEAT_GAP_S if local else REMOTE_STALE_S
        cam["stale"] = cam["seen_ts"] is not None and now - cam["seen_ts"] > limit
        out.append(cam)
    return out


def _local_watch(cams: list[dict]) -> bool:
    """Can heartbeat frames say when the camera was on? Only when the local
    camera is in use and has ever saved one."""
    return any(c["kind"] == "local" and c["seen_ts"] is not None for c in cams)


def waiting_events(conn: sqlite3.Connection, t0: float, now: float) -> int:
    """Events since t0 that nobody has judged yet and the model still will."""
    return conn.execute(
        """SELECT COUNT(*) FROM events e
           WHERE e.start_ts >= ? AND e.start_ts <= ? AND e.frames != '[]'
             AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.event_id = e.id)
             AND NOT EXISTS (SELECT 1 FROM judgments j WHERE j.event_id = e.id
                             AND j.run = 'production' AND j.error IS NULL)
             AND (SELECT COUNT(*) FROM judgments j WHERE j.event_id = e.id
                  AND j.run = 'production' AND j.error IS NOT NULL) < ?""",
        (t0, now, GIVEN_UP_AFTER)).fetchone()[0]


def awake_seconds(night: tuple[int, int] | None, t0: float, t1: float) -> float:
    """The part of t0..t1 that lies outside the daily `night` span."""
    if night is None or t1 <= t0:
        return max(t1 - t0, 0.0)
    asleep = 0.0
    day = stats.local_date(t0) - timedelta(days=1)
    while stats.day_start(day) < t1:
        midnight = datetime(day.year, day.month, day.day)
        a = midnight + timedelta(minutes=night[0])
        b = midnight + timedelta(minutes=night[1])
        if b <= a:
            b += timedelta(days=1)
        asleep += max(min(b.timestamp(), t1) - max(a.timestamp(), t0), 0.0)
        day += timedelta(days=1)
    return max(t1 - t0 - asleep, 0.0)


# --- the rules ---------------------------------------------------------------

def _when(ts: float, now: float) -> str:
    """A time for a message that may be read days later: "at 09:46" on the
    day it is written, else "on Wed 9 Dec at 09:46"."""
    t = datetime.fromtimestamp(ts)
    if t.date() == stats.local_date(now):
        return f"at {t:%H:%M}"
    return f"on {t:%a} {t.day} {t:%b} at {t:%H:%M}"


def _camera_rule(cams: list[dict], limit_min: float, now: float, st: State) -> list[Found]:
    if limit_min <= 0 or now - st.started < STARTUP_GRACE_S:
        return []
    out = []
    for cam in cams:
        seen = cam["seen_ts"]
        if seen is None or now - seen <= limit_min * 60:
            continue
        where = f"{cam['name']} ({cam['bowl']})" if cam["bowl"] else cam["name"]
        out.append(Found(
            "camera_quiet", f"camera_quiet:dev{cam['id']}:{int(seen)}",
            f"{cam['name']} has gone quiet",
            f"{where} last checked in {_when(seen, now)}, "
            f"{duration(now - seen)} ago. Nothing at that bowl is being recorded until it is "
            "back, so drinks may be missing. Check that the camera and its Pi have power.",
            device_id=cam["id"]))
    return out


def _as_ts(value: str | None) -> float | None:
    try:
        return datetime.fromisoformat(value).timestamp() if value else None
    except ValueError:
        return None


def _judge_rule(conn: sqlite3.Connection, limit_min: float, now: float) -> list[Found]:
    if limit_min <= 0:
        return []
    status = db.get_status(conn)
    error = status.get("ollama_last_error", {}).get("value", "").strip()
    if not error:
        return []
    try:
        pending = int(float(status.get("queue_pending", {}).get("value", "0")))
    except ValueError:
        pending = 0
    if pending <= 0:
        return []
    # ollama_last_ok stops moving when the trouble starts; without it, the
    # time the error was first written has to do.
    since = _as_ts(status.get("ollama_last_ok", {}).get("value")) \
        or status["ollama_last_error"]["updated_ts"]
    if now - since < limit_min * 60:
        return []
    # The first message keeps the key it always had; each further day of the
    # same outage, counted from when that first message was due, gets its own.
    # A worker that was away for days reports the day it is, not one message
    # for each day it missed.
    day = int((now - since - limit_min * 60) // REPEAT_OUTAGE_S)
    return [Found(
        "judging_stopped", f"judging_stopped:{int(since)}" + (f":d{day}" if day else ""),
        "New events are still not being judged" if day else "New events are not being judged",
        f"The model on the PC has not answered since {_when(since, now).removeprefix('at ')} "
        f"({duration(now - since)}). {plural(pending, 'event')} "
        f"{'is' if pending == 1 else 'are'} waiting; until the PC is back, new drinks are not "
        f"counted. Nothing is lost: they are judged when it returns. Last error: {error[:160]}"
        + (" This reminder comes once a day for as long as the PC stays out of reach."
           if day else ""))]


def _unnamed_today(conn: sqlite3.Connection, today: dict, now: float) -> tuple[int, float]:
    """Today's drinks that have no cat's name on them: (count, seconds)."""
    row = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(duration_s), 0) FROM sessions "
        "WHERE cat_id IS NULL AND start_ts >= ? AND start_ts <= ?",
        (today["day_start_ts"], now)).fetchone()
    return row[0], row[1]


def _low_rule(conn: sqlite3.Connection, scope: dict, low_pct: float, now: float, st: State,
              watch: dict) -> Found | None:
    today = stats.today(conn, now, cat_id=scope["filter"])
    key = f"low_intake:{scope['key']}:{today['date'].isoformat()}"
    usual = stats.usual(conn, now, cat_id=scope["filter"])
    cmp = stats.compare(today, usual, low_pct)
    low = cmp["state"] == "low"
    unnamed = (0, 0.0)
    if low and scope["filter"] is not None:
        # Drinks nobody could name may be this cat's: count them in its favour.
        unnamed = _unnamed_today(conn, today, now)
        if unnamed[0]:
            generous = dict(today, count=today["count"] + unnamed[0],
                            drinking_s=today["drinking_s"] + unnamed[1])
            low = stats.compare(generous, usual, low_pct)["state"] == "low"
    if not low:
        st.low_since.pop(key, None)
        return None
    since = st.low_since.setdefault(key, now)
    if now - since < LOW_HOLD_S or watch["quiet_now"]:
        return None
    t0 = today["day_start_ts"]
    if watch["beats_known"]:
        seen = watched_seconds(heartbeats(watch["data_dir"], t0, now), t0, now)
        if seen < MIN_COVERAGE * (now - t0):
            return None
    if waiting_events(conn, t0, now):
        return None
    if not today["count"] and today["last_end_ts"] is not None and conn.execute(
            "SELECT 1 FROM alerts WHERE dedupe_key LIKE ?",
            (f"long_gap:{scope['key']}:{int(today['last_end_ts'])}:%",)).fetchone():
        return None             # "no drink since ..." has been said; this adds nothing
    body = (f"{plural(today['count'], 'drink')} and {duration(today['drinking_s'])} of drinking "
            f"so far today. By {clock(now)} it is usually about "
            f"{plural(round(cmp['expected_count']), 'drink')} and "
            f"{duration(cmp['expected_s'])} (the average of the last "
            f"{plural(usual['days_used'], 'recorded day')}).")
    if unnamed[0]:
        body += (f" {plural(unnamed[0], 'more drink')} today could not be matched to a cat; "
                 "even counting them, the day is low.")
    return Found("low_intake", key, f"{scope['name']} is drinking much less than usual today",
                 body, cat_id=scope["id"])


def gap_level(key: str) -> int:
    """The level (1..GAP_LEVELS) encoded in a long_gap dedupe key; 0 if none."""
    tail = key.rsplit(":x", 1)
    return int(tail[1]) if len(tail) == 2 and tail[1].isdigit() else 0


def _gap_rule(conn: sqlite3.Connection, scope: dict, gap_hours: float, now: float,
              watch: dict) -> Found | None:
    if gap_hours <= 0:
        return None
    today = stats.today(conn, now, cat_id=scope["filter"])
    if scope["filter"] is not None and today["last_end_ts"] is not None:
        # A later drink nobody could name may have been this cat's.
        unnamed = conn.execute("SELECT MAX(end_ts) FROM sessions WHERE cat_id IS NULL "
                               "AND start_ts <= ?", (now,)).fetchone()[0]
        if unnamed is not None and unnamed > today["last_end_ts"]:
            today = dict(today, last_end_ts=unnamed, since_last_s=max(now - unnamed, 0.0))
    if not stats.gap_alert(today, gap_hours):
        return None
    limit, since, last_end = gap_hours * 3600, today["since_last_s"], today["last_end_ts"]
    watched = since
    if watch["beats_known"]:
        watched = watched_seconds(heartbeats(watch["data_dir"], last_end, now), last_end, now)
    level = min(int(watched // limit), GAP_LEVELS)
    if level < 1:
        return None
    urgent = level >= URGENT_GAP_LEVEL
    if watch["quiet_now"] and not (urgent and watch["urgent_through"]):
        return None
    if awake_seconds(watch["night"], last_end, now) < min(limit, MIN_AWAKE_GAP_S):
        return None
    if waiting_events(conn, last_end, now):
        return None
    if level == 1 and conn.execute(
            "SELECT 1 FROM alerts WHERE kind = 'low_intake' AND dedupe_key LIKE ? "
            "AND created_ts > ?",
            (f"low_intake:{scope['key']}:%", now - GAP_AFTER_LOW_S)).fetchone():
        return None
    hours = int(since // 3600)
    title = f"{scope['name']} has not had a drink for {hours} hours" if level == 1 \
        else f"{scope['name']} has still not had a drink: {hours} hours now"
    body = (f"The last drink ended {_when(last_end, now)}. "
            f"The limit is set to {plural(gap_hours, 'hour')}.")
    if since - watched > 1800:
        body += (f" The camera was off for about {duration(since - watched)} of that time, "
                 "so a drink may have been missed.")
    if level == GAP_LEVELS:
        body += " This is the last warning about this gap."
    elif level > 1:
        body += f" This is warning {level} of {GAP_LEVELS} about this gap."
    return Found("long_gap", f"long_gap:{scope['key']}:{int(last_end)}:x{level}", title, body,
                 cat_id=scope["id"])


def evaluate(conn: sqlite3.Connection, data_dir: Path | str, now: float,
             st: State) -> list[Found]:
    """Everything the rules would report right now, raised before or not."""
    limits = thresholds(conn)
    cfg = notify.load(conn)
    cams = cameras(conn, data_dir, now)
    found = _camera_rule(cams, limits["camera_quiet_min"], now, st)
    found += _judge_rule(conn, limits["judge_stopped_min"], now)

    today_key = stats.local_date(now).isoformat()
    for key in [k for k in st.low_since if not k.endswith(today_key)]:
        del st.low_since[key]
    if any(c["stale"] for c in cams):
        return found        # no drinks recorded says nothing while a camera is out
    watch = {"data_dir": data_dir, "beats_known": _local_watch(cams),
             "quiet_now": notify.in_span(cfg.quiet, now), "urgent_through": cfg.urgent_through,
             "night": cfg.quiet or DEFAULT_NIGHT}
    for scope in cat_scopes(conn):
        for hit in (_low_rule(conn, scope, limits["low_pct"], now, st, watch),
                    _gap_rule(conn, scope, limits["gap_hours"], now, watch)):
            if hit is not None:
                found.append(hit)
    return found


def exists(conn: sqlite3.Connection, key: str) -> bool:
    return conn.execute("SELECT 1 FROM alerts WHERE dedupe_key = ?", (key,)).fetchone() is not None


def raise_alert(conn: sqlite3.Connection, found: Found, now: float) -> int | None:
    """Records the alert unless its occurrence is already on record. Returns
    the new row's id, or None."""
    if exists(conn, found.key):
        return None
    with conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO alerts(kind, cat_id, device_id, dedupe_key, title, body, "
            "created_ts) VALUES(?,?,?,?,?,?,?)",
            (found.kind, found.cat_id, found.device_id, found.key, found.title[:200],
             found.body[:MAX_BODY], now))
    if not cur.rowcount:
        return None
    log.info("alert raised: %s", found.key)
    return cur.lastrowid


def check(conn: sqlite3.Connection, data_dir: Path | str, now: float, st: State) -> list[int]:
    """Runs the rules and records what is new. Returns the new alert ids."""
    created = []
    for found in evaluate(conn, data_dir, now, st):
        alert_id = raise_alert(conn, found, now)
        if alert_id is not None:
            created.append(alert_id)
    return created


def prune(conn: sqlite3.Connection, now: float) -> int:
    """Deletes alerts older than KEEP_DAYS (test messages: KEEP_TEST_DAYS)."""
    where = "created_ts < ? OR (kind = 'test' AND created_ts < ?)"
    args = (now - KEEP_DAYS * 86400, now - KEEP_TEST_DAYS * 86400)
    if not conn.execute(f"SELECT 1 FROM alerts WHERE {where} LIMIT 1", args).fetchone():
        return 0
    with conn:
        return conn.execute(f"DELETE FROM alerts WHERE {where}", args).rowcount


# --- delivery ----------------------------------------------------------------

def is_urgent(alert: sqlite3.Row | dict) -> bool:
    return alert["kind"] == "long_gap" and gap_level(alert["dedupe_key"]) >= URGENT_GAP_LEVEL


def link_path(alert: sqlite3.Row | dict) -> str:
    """The page of the site an alert is about."""
    if alert["kind"] == "weekly_report":
        return "/reports/" + alert["dedupe_key"].partition(":")[2]
    return KINDS.get(alert["kind"], ("", "", "/alerts"))[2]


def _holds(alert: sqlite3.Row | dict, cfg: notify.Config, now: float) -> bool:
    """Do quiet hours keep this alert back right now?"""
    return notify.in_span(cfg.quiet, now) and not (is_urgent(alert) and cfg.urgent_through)


def _due(now: float, cfg: notify.Config) -> float:
    """Alerts raised before this are not mailed any more (or never were to be)."""
    return max(now - MAX_DELIVERY_AGE_S, cfg.since_ts)


def deliver(conn: sqlite3.Connection, now: float, st: State,
            cfg: notify.Config | None = None) -> int:
    """Mails the alerts that have not gone out yet. Returns how many did.

    While the mail server is in trouble it is asked once per RETRY_S step,
    however many alerts are waiting; each of them gets the reason on its row."""
    cfg = cfg or notify.load(conn)
    if not cfg.ready:
        return 0
    rows = conn.execute(
        "SELECT * FROM alerts WHERE kind != 'test' AND delivered_ts IS NULL "
        "AND created_ts >= ? AND created_ts <= ? ORDER BY created_ts LIMIT ?",
        (_due(now, cfg), now, MAX_PER_PASS)).fetchall()
    sent = 0
    for row in rows:
        if _holds(row, cfg, now):
            continue
        trouble = st.trouble
        if trouble is not None and now < trouble.next_try:
            error = trouble.error                     # not asked again yet
        else:
            link = cfg.site_url + link_path(row) if cfg.site_url else ""
            error = notify.send(cfg, row["title"], row["body"], link,
                                raised_ts=row["created_ts"], now=now)
            if error is None:
                st.trouble = None
                sent += 1
                with conn:
                    conn.execute("UPDATE alerts SET channels = ?, error = NULL, delivered_ts = ? "
                                 "WHERE id = ?", (notify.CHANNEL, now, row["id"]))
                continue
            failures = (trouble.failures if trouble else 0) + 1
            wait = RETRY_S[min(failures, len(RETRY_S)) - 1]
            st.trouble = Trouble(failures, now + wait, error)
            if failures == 1 or trouble.error != error:
                log.warning("could not mail an alert (next try in %d min): %s", wait // 60, error)
        if error != row["error"]:                     # the same reason is not written twice
            with conn:
                conn.execute("UPDATE alerts SET error = ? WHERE id = ?", (error, row["id"]))
    return sent


def send_test(conn: sqlite3.Connection, now: float) -> tuple[bool, str]:
    """Mails a test message with the saved settings, now, whatever the hour,
    and records it. Returns (sent, why not). Nothing is recorded when email
    is not set up."""
    cfg = notify.load(conn)
    if not cfg.ready:
        return False, "email is not set up"
    title = "Test message from Polo Water"
    body = "If you can read this, alerts about your cat's drinking will reach you here."
    error = notify.send(cfg, title, body, cfg.site_url + "/alerts" if cfg.site_url else "")
    with conn:
        conn.execute(
            "INSERT INTO alerts(kind, dedupe_key, title, body, created_ts, delivered_ts, "
            "channels, error, seen_ts) VALUES('test', ?, ?, ?, ?, ?, ?, ?, ?)",
            (f"test:{now:.3f}", title, body, now, None if error else now,
             "" if error else notify.CHANNEL, error, now))
    return error is None, error or ""


# --- for the pages -----------------------------------------------------------

def unseen_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM alerts WHERE seen_ts IS NULL").fetchone()[0]


def mark_seen(conn: sqlite3.Connection, ids: list[int], now: float) -> int:
    """Marks these alerts seen. Writes only if one of them was not."""
    if not ids:
        return 0
    marks = ",".join("?" * len(ids))
    with conn:
        return conn.execute(f"UPDATE alerts SET seen_ts = ? WHERE seen_ts IS NULL "
                            f"AND id IN ({marks})", (now, *ids)).rowcount


def delivery(alert: sqlite3.Row | dict, cfg: notify.Config, now: float) -> dict:
    """How an alert's delivery stands, for the page: {"state", "text", "error"}.
    state: sent | failed | held | trying | waiting | site."""
    error = alert["error"] or ""
    if alert["delivered_ts"]:
        when = moment(alert["delivered_ts"], stats.local_date(now))
        return {"state": "sent", "text": f"Sent by email · {when}", "error": ""}
    if alert["kind"] == "test":
        return {"state": "failed", "text": "Not sent", "error": error}
    if not cfg.ready or alert["created_ts"] < _due(now, cfg):
        if error:
            return {"state": "failed", "text": "Could not be sent", "error": error}
        return {"state": "site", "text": "On the site only", "error": ""}
    if _holds(alert, cfg, now):
        ends = notify.span_end(cfg.quiet, now)
        return {"state": "held", "text": f"Held for quiet hours, goes out at {clock(ends)}",
                "error": ""}
    if error:
        return {"state": "trying", "text": "Not sent yet, will be tried again", "error": error}
    return {"state": "waiting", "text": "Going out now", "error": ""}


def listing(conn: sqlite3.Connection, now: float, limit: int = 40,
            before: float | None = None) -> tuple[list[dict], float | None]:
    """Alerts, newest first, each with its delivery state: (rows, cursor for
    the next page or None)."""
    cfg = notify.load(conn)
    rows = conn.execute(
        "SELECT a.*, c.name AS cat_name FROM alerts a LEFT JOIN cats c ON c.id = a.cat_id "
        "WHERE (:before IS NULL OR a.created_ts < :before) "
        "ORDER BY a.created_ts DESC, a.id DESC LIMIT :n",
        {"before": before, "n": limit + 1}).fetchall()
    out = []
    for r in rows[:limit]:
        a = dict(r)
        name, tone, _ = KINDS.get(a["kind"], (a["kind"], "info", "/alerts"))
        a.update(kind_name=name, tone=tone, link=link_path(a), urgent=is_urgent(a),
                 delivery=delivery(a, cfg, now))
        out.append(a)
    return out, (out[-1]["created_ts"] if len(rows) > limit and out else None)


def in_range(conn: sqlite3.Connection, t0: float, t1: float) -> list[dict]:
    """The alerts raised in [t0, t1), oldest first, without tests and reports."""
    rows = conn.execute(
        "SELECT * FROM alerts WHERE created_ts >= ? AND created_ts < ? "
        "AND kind NOT IN ('test', 'weekly_report') ORDER BY created_ts", (t0, t1)).fetchall()
    return [dict(r, kind_name=KINDS.get(r["kind"], (r["kind"],))[0]) for r in rows]
