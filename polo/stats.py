"""The numbers the website shows.

Every function takes a connection (and `now` where the answer depends on the
clock, so tests can fix it) and returns plain dicts and lists.

Days and hours are in the Pi's local time. A session belongs to the day and
hour in which it started. Day boundaries come from the C library's local time
(the same source SQLite's 'localtime' uses), so a day is 23 or 25 hours long
when the clocks change.

"Drinks" are rows of the `sessions` table, which polo.sessions.rebuild derives
from the effective label of each event (a person's label when there is one,
otherwise the model's verdict).

Most functions take `cat_id`: None (the default) counts every drink, a cat's
id counts that cat's, and UNIDENTIFIED counts the drinks of a cat nobody could
name (sessions.cat_id IS NULL). With one cat in the household nothing is ever
unidentified and None is the only value used.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import date, datetime, timedelta

from . import config
from .cats import NOT_ASKED
from .core import LABELS

# --- "today against normal" --------------------------------------------------
BASELINE_DAYS = 7
# With fewer usable past days than this there is no "normal" to compare with.
MIN_BASELINE_DAYS = 3
# Until the cat has usually had this many drinks by the current time of day,
# the day is too young to call low or high.
MIN_EXPECTED_DRINKS = 2.0
DEFAULT_LOW_PCT = 50.0      # settings key alert_low_pct
HIGH_RATIO = 1.5
DEFAULT_GAP_ALERT_H = 18.0  # settings key alert_gap_hours; 0 turns it off

# `cat_id` value for "a cat was there, but which one is not known". Real cat
# ids start at 1.
UNIDENTIFIED = 0


def _cat_sql(column: str) -> str:
    """SQL condition for the named parameter :cat on `column` (see the module
    docstring for what None, an id and UNIDENTIFIED mean)."""
    return f"(:cat IS NULL OR {column} = :cat OR (:cat = {UNIDENTIFIED} AND {column} IS NULL))"


DURATION_BUCKETS = [  # (upper bound in seconds, label)
    (10, "<10 s"), (20, "10-20 s"), (30, "20-30 s"), (45, "30-45 s"),
    (60, "45-60 s"), (90, "60-90 s"), (120, "90-120 s"), (float("inf"), "2 min+"),
]


# --- local time --------------------------------------------------------------

def local_date(ts: float) -> date:
    return datetime.fromtimestamp(ts).date()


def day_start(d: date) -> float:
    """Epoch seconds of local midnight at the start of day d."""
    return datetime(d.year, d.month, d.day).timestamp()


def day_range(first: date, last: date) -> list[date]:
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def first_event_day(conn: sqlite3.Connection) -> date | None:
    ts = conn.execute("SELECT MIN(start_ts) FROM events").fetchone()[0]
    return None if ts is None else local_date(ts)


def _session_rows(conn: sqlite3.Connection, t0: float, t1: float,
                  cat_id: int | None = None) -> list[dict]:
    """Sessions that started in [t0, t1), oldest first, with the id of their
    first event (session ids do not survive a rebuild; event ids do).
    `cat_id` None means every cat, including sessions of an unidentified one."""
    # (UNIDENTIFIED selects only those.)
    rows = conn.execute(
        """SELECT s.id, s.start_ts, s.end_ts, s.duration_s, s.n_events, s.snapshot,
                  s.cat_id, s.device_id,
                  (SELECT MIN(se.event_id) FROM session_events se
                   WHERE se.session_id = s.id) AS event_id
           FROM sessions s WHERE s.start_ts >= :t0 AND s.start_ts < :t1
             AND """ + _cat_sql("s.cat_id") + """
           ORDER BY s.start_ts""", {"t0": t0, "t1": t1, "cat": cat_id}).fetchall()
    return [dict(r) for r in rows]


# --- home page ---------------------------------------------------------------

def today(conn: sqlite3.Connection, now: float | None = None,
          cat_id: int | None = None) -> dict:
    """Today so far: the drinks, their total, and the time since the last one.
    With `cat_id`, for that cat alone."""
    now = time.time() if now is None else now
    d = local_date(now)
    t0 = day_start(d)
    sessions = _session_rows(conn, t0, day_start(d + timedelta(days=1)), cat_id)
    last = conn.execute("SELECT start_ts, end_ts FROM sessions WHERE start_ts <= :now "
                        "AND " + _cat_sql("cat_id") + " "
                        "ORDER BY start_ts DESC LIMIT 1", {"now": now, "cat": cat_id}).fetchone()
    return {
        "date": d,
        "day_start_ts": t0,
        "day_length_s": day_start(d + timedelta(days=1)) - t0,
        "count": len(sessions),
        "drinking_s": sum(s["duration_s"] for s in sessions),
        "sessions": sessions,
        "last_start_ts": last["start_ts"] if last else None,
        "last_end_ts": last["end_ts"] if last else None,
        "since_last_s": max(now - last["end_ts"], 0.0) if last else None,
    }


def usual(conn: sqlite3.Connection, now: float | None = None,
          days: int = BASELINE_DAYS, cat_id: int | None = None) -> dict:
    """What a normal day looks like, from the previous `days` calendar days.

    Two averages are returned. `*_full` is over whole days. `*_by_now` counts,
    on each past day, only the drinks that had started by the current time of
    day; that is what today-so-far can fairly be compared with (a full-day
    average would make every morning look like a problem).

    A past day is used only if the camera saw anything at all that day (at
    least one event of any kind) and it is not the day recording began, which
    is almost always a partial day. Days that fail this are reported with
    used=False and left out of the averages.

    For one cat, recording "began" on the day of that cat's first drink: a cat
    that joined the household last week has no zero-drink days before that to
    drag its average down, and a cat with no drinks yet has no usable day.
    """
    now = time.time() if now is None else now
    today_d = local_date(now)
    clock = datetime.fromtimestamp(now).time()
    first_day = first_event_day(conn)
    if cat_id is not None:
        ts = conn.execute("SELECT MIN(start_ts) FROM sessions WHERE " + _cat_sql("cat_id"),
                          {"cat": cat_id}).fetchone()[0]
        first_day = None if ts is None or first_day is None else max(first_day, local_date(ts))
    window = [today_d - timedelta(days=i) for i in range(days, 0, -1)]
    t0, t1 = day_start(window[0]), day_start(today_d)
    event_days = {local_date(r[0]) for r in conn.execute(
        "SELECT start_ts FROM events WHERE start_ts >= ? AND start_ts < ?", (t0, t1))}
    by_day: dict[date, list[dict]] = {d: [] for d in window}
    for s in _session_rows(conn, t0, t1, cat_id):
        by_day[local_date(s["start_ts"])].append(s)

    per_day = []
    for d in window:
        cutoff = datetime.combine(d, clock).timestamp()
        rows = by_day[d]
        early = [s for s in rows if s["start_ts"] < cutoff]
        per_day.append({
            "date": d,
            "used": d in event_days and first_day is not None and d > first_day,
            "count": len(rows),
            "drinking_s": sum(s["duration_s"] for s in rows),
            "count_by_now": len(early),
            "drinking_s_by_now": sum(s["duration_s"] for s in early),
        })
    used = [p for p in per_day if p["used"]]
    n = len(used)

    def mean(key: str) -> float | None:
        return sum(p[key] for p in used) / n if n else None

    return {
        "days_used": n,
        "per_day": per_day,
        "count_full": mean("count"),
        "drinking_s_full": mean("drinking_s"),
        "count_by_now": mean("count_by_now"),
        "drinking_s_by_now": mean("drinking_s_by_now"),
    }


def compare(today_: dict, usual_: dict, low_pct: float = DEFAULT_LOW_PCT) -> dict:
    """Today so far against the usual amount by this time of day.

    state is one of:
      no_baseline  fewer than MIN_BASELINE_DAYS usable past days
      early        the cat has usually had fewer than MIN_EXPECTED_DRINKS by now
      low          both the number of drinks and the drinking time are below
                   low_pct percent of the usual-by-now amount
      high         both are at least HIGH_RATIO times the usual-by-now amount
      normal       anything else

    Requiring both measures keeps one long drink, or several short sips, from
    raising an alert on its own.
    """
    out = {"state": "normal", "count_ratio": None, "time_ratio": None,
           "expected_count": usual_["count_by_now"],
           "expected_s": usual_["drinking_s_by_now"]}
    if usual_["days_used"] < MIN_BASELINE_DAYS:
        out["state"] = "no_baseline"
        return out
    exp_n, exp_s = usual_["count_by_now"], usual_["drinking_s_by_now"]
    if exp_n < MIN_EXPECTED_DRINKS or exp_s <= 0:
        out["state"] = "early"
        return out
    out["count_ratio"] = today_["count"] / exp_n
    out["time_ratio"] = today_["drinking_s"] / exp_s
    low = low_pct / 100.0
    if out["count_ratio"] < low and out["time_ratio"] < low:
        out["state"] = "low"
    elif out["count_ratio"] >= HIGH_RATIO and out["time_ratio"] >= HIGH_RATIO:
        out["state"] = "high"
    return out


def gap_alert(today_: dict, gap_hours: float = DEFAULT_GAP_ALERT_H) -> bool:
    """True when the last drink ended more than gap_hours ago."""
    return bool(gap_hours and gap_hours > 0 and today_["since_last_s"] is not None
                and today_["since_last_s"] > gap_hours * 3600)


def recent_sessions(conn: sqlite3.Connection, limit: int = 6,
                    now: float | None = None, cat_id: int | None = None) -> list[dict]:
    now = time.time() if now is None else now
    rows = conn.execute(
        """SELECT s.id, s.start_ts, s.end_ts, s.duration_s, s.n_events, s.snapshot,
                  s.cat_id, s.device_id,
                  (SELECT MIN(se.event_id) FROM session_events se
                   WHERE se.session_id = s.id) AS event_id
           FROM sessions s WHERE s.start_ts <= :now AND """ + _cat_sql("s.cat_id") + """
           ORDER BY s.start_ts DESC LIMIT :limit""",
        {"now": now, "cat": cat_id, "limit": limit}).fetchall()
    return [dict(r) for r in rows]


# --- visits to the bowl ------------------------------------------------------

def visits(conn: sqlite3.Connection, t0: float, t1: float,
           gap_s: float | None = None, cat_id: int | None = None) -> list[dict]:
    """Visits to the bowl that started in [t0, t1).

    A visit is a run of events in which the cat is at the bowl (effective
    label drinking or sniffing) with pauses of at most gap_s between them. It
    counts as a drinking visit if any of its events is drinking, so a cat
    that sniffs and then drinks is one drinking visit, not a visit without
    drinking followed by a drink. With `cat_id`, only that cat's events count.
    """
    gap_s = config.SESSION_GAP_S if gap_s is None else gap_s
    rows = conn.execute(
        """SELECT e.id, e.start_ts, e.end_ts, x.label
           FROM event_effective x JOIN events e ON e.id = x.event_id
           WHERE x.label IN ('drinking', 'sniffing') AND e.start_ts >= :t0 AND e.start_ts < :t1
             AND """ + _cat_sql("x.cat_id") + """
           ORDER BY e.start_ts""", {"t0": t0, "t1": t1, "cat": cat_id}).fetchall()
    out: list[dict] = []
    for r in rows:
        if out and r["start_ts"] - out[-1]["end_ts"] <= gap_s:
            v = out[-1]
            v["end_ts"] = max(v["end_ts"], r["end_ts"])
            v["drank"] = v["drank"] or r["label"] == "drinking"
            v["event_ids"].append(r["id"])
        else:
            out.append({"start_ts": r["start_ts"], "end_ts": r["end_ts"],
                        "drank": r["label"] == "drinking", "event_ids": [r["id"]]})
    return out


# --- analytics ---------------------------------------------------------------

def analytics_range(conn: sqlite3.Connection, days: int,
                    now: float | None = None) -> tuple[date, date] | None:
    """The first and last local day of a "last N days" view ending today,
    trimmed so it does not start before the first recorded event. None when
    nothing has been recorded."""
    now = time.time() if now is None else now
    first = first_event_day(conn)
    if first is None:
        return None
    last = local_date(now)
    return max(first, last - timedelta(days=days - 1)), last


def daily(conn: sqlite3.Connection, first: date, last: date,
          gap_s: float | None = None, cat_id: int | None = None) -> list[dict]:
    """One row per local day from first to last, zero-filled.

    longest_gap_s is the longest stretch without drinking that ended on that
    day: from the end of one drink to the start of the next, where the next
    one started that day (so it includes the overnight gap). None when no
    drink started that day or there is no earlier drink to measure from.
    """
    t0, t1 = day_start(first), day_start(last + timedelta(days=1))
    out = {d: {"date": d, "count": 0, "drinking_s": 0.0, "longest_gap_s": None,
               "visits": 0, "visits_no_drink": 0} for d in day_range(first, last)}
    prev = conn.execute("SELECT MAX(end_ts) FROM sessions WHERE start_ts < :t0 AND "
                        + _cat_sql("cat_id"), {"t0": t0, "cat": cat_id}).fetchone()[0]
    for s in _session_rows(conn, t0, t1, cat_id):
        row = out[local_date(s["start_ts"])]
        row["count"] += 1
        row["drinking_s"] += s["duration_s"]
        if prev is not None:
            gap = max(s["start_ts"] - prev, 0.0)
            if row["longest_gap_s"] is None or gap > row["longest_gap_s"]:
                row["longest_gap_s"] = gap
        prev = s["end_ts"] if prev is None else max(prev, s["end_ts"])
    for v in visits(conn, t0, t1, gap_s, cat_id):
        row = out[local_date(v["start_ts"])]
        row["visits"] += 1
        row["visits_no_drink"] += 0 if v["drank"] else 1
    return list(out.values())


def by_hour(conn: sqlite3.Connection, first: date, last: date,
            cat_id: int | None = None) -> list[dict]:
    """24 rows: drinks that started in each hour of the day, summed over the range."""
    out = [{"hour": h, "count": 0, "drinking_s": 0.0} for h in range(24)]
    for s in _session_rows(conn, day_start(first), day_start(last + timedelta(days=1)), cat_id):
        row = out[datetime.fromtimestamp(s["start_ts"]).hour]
        row["count"] += 1
        row["drinking_s"] += s["duration_s"]
    return out


def heatmap(conn: sqlite3.Connection, first: date, last: date,
            cat_id: int | None = None) -> dict:
    """Drinks per day and hour: {"days": [date...], "counts": [[24 ints]...], "max": int}."""
    days = day_range(first, last)
    index = {d: i for i, d in enumerate(days)}
    counts = [[0] * 24 for _ in days]
    for s in _session_rows(conn, day_start(first), day_start(last + timedelta(days=1)), cat_id):
        t = datetime.fromtimestamp(s["start_ts"])
        counts[index[t.date()]][t.hour] += 1
    return {"days": days, "counts": counts, "max": max((max(r) for r in counts), default=0)}


def duration_histogram(conn: sqlite3.Connection, first: date, last: date,
                       cat_id: int | None = None) -> dict:
    """How long drinks last: counts per bucket, plus the median and the mean."""
    durations = sorted(s["duration_s"] for s in _session_rows(
        conn, day_start(first), day_start(last + timedelta(days=1)), cat_id))
    buckets = [{"label": label, "count": 0} for _, label in DURATION_BUCKETS]
    for d in durations:
        for i, (upper, _) in enumerate(DURATION_BUCKETS):
            if d < upper:
                buckets[i]["count"] += 1
                break
    return {"buckets": buckets, "n": len(durations),
            "median_s": percentile(durations, 50),
            "mean_s": sum(durations) / len(durations) if durations else None}


def longest_gap(conn: sqlite3.Connection, first: date, last: date,
                cat_id: int | None = None) -> dict | None:
    """The longest stretch between two consecutive drinks that both started in
    the range: {"gap_s", "from_ts", "to_ts"}. None with fewer than two drinks.

    A stretch runs from the latest end of the drinks so far to the start of
    the next one: with several cats or bowls two drinks can overlap, and the
    time between them is then nothing, not a negative number."""
    rows = _session_rows(conn, day_start(first), day_start(last + timedelta(days=1)), cat_id)
    best = None
    end = rows[0]["end_ts"] if rows else None
    for b in rows[1:]:
        gap = max(b["start_ts"] - end, 0.0)
        if best is None or gap > best["gap_s"]:
            best = {"gap_s": gap, "from_ts": end, "to_ts": b["start_ts"]}
        end = max(end, b["end_ts"])
    return best


def visit_share(conn: sqlite3.Connection, first: date, last: date,
                gap_s: float | None = None, cat_id: int | None = None) -> dict:
    """Bowl visits with and without drinking over the range."""
    vs = visits(conn, day_start(first), day_start(last + timedelta(days=1)), gap_s, cat_id)
    drank = sum(1 for v in vs if v["drank"])
    total = len(vs)
    return {"visits": total, "drank": drank, "no_drink": total - drank,
            "no_drink_pct": 100.0 * (total - drank) / total if total else None}


def by_cat(conn: sqlite3.Connection, first: date, last: date) -> list[dict]:
    """The drinks of the range split by cat, for a household with several:
    one row per cat that had any, in cat order, then one with cat_id None for
    the drinks of a cat nobody could name.
    Each row: {"cat_id", "count", "drinking_s", "median_s", "last_start_ts"}."""
    groups: dict[int | None, list[dict]] = {}
    for s in _session_rows(conn, day_start(first), day_start(last + timedelta(days=1))):
        groups.setdefault(s["cat_id"], []).append(s)
    out = []
    for cat_id in sorted(groups, key=lambda c: (c is None, c or 0)):
        rows = groups[cat_id]
        out.append({"cat_id": cat_id, "count": len(rows),
                    "drinking_s": sum(s["duration_s"] for s in rows),
                    "median_s": percentile(sorted(s["duration_s"] for s in rows), 50),
                    "last_start_ts": rows[-1]["start_ts"]})
    return out


def cat_metrics(conn: sqlite3.Connection, first: date, last: date) -> dict:
    """How the model did at telling the cats apart, on events in the range
    that show a cat at the bowl (by their effective label).

    Only events for which the identity step ran count, which it does when the
    household has two or more cats: those are the verdicts with a cat_note
    (polo.cats always stores one then). Drinks from the time there was one cat
    were never a question and would make the model look better than it is.

    asked      events the model was asked about
    named      of those, the ones it named a cat for
    unknown    of those, the ones it answered "cannot tell" for
    not_asked  events it could not be asked about (no description or photo,
               the server did not answer, ...)
    checked    asked events for which a person said which cat it was
    agreed     of those, the ones where the model had named the same cat
    corrected  of those, the rest: the model had named another cat or none

    There is no "percent right" here on purpose. Confirming a drink does not
    name its cat (the model's answer just stands), so people mostly name a cat
    when the model was wrong, and agreed / checked would understate the model.
    """
    rows = conn.execute(
        """SELECT v.cat_id AS model_cat, v.cat_note, l.cat_id AS human_cat
           FROM event_effective x JOIN events e ON e.id = x.event_id
           JOIN event_verdict v ON v.event_id = x.event_id
           LEFT JOIN labels l ON l.event_id = x.event_id
           WHERE x.label IN ('drinking', 'sniffing') AND v.cat_note != ''
             AND e.start_ts >= ? AND e.start_ts < ?""",
        (day_start(first), day_start(last + timedelta(days=1)))).fetchall()
    asked = [r for r in rows if not r["cat_note"].startswith(NOT_ASKED)]
    named = sum(1 for r in asked if r["model_cat"] is not None)
    checked = [r for r in asked if r["human_cat"] is not None]
    agreed = sum(1 for r in checked if r["model_cat"] == r["human_cat"])
    return {"asked": len(asked), "named": named, "unknown": len(asked) - named,
            "not_asked": len(rows) - len(asked), "checked": len(checked), "agreed": agreed,
            "corrected": len(checked) - agreed}


def model_metrics(conn: sqlite3.Connection, first: date, last: date) -> dict:
    """How the production model did on events in the range, as far as people
    have checked it.

    "Checked" events have both a usable production verdict and a person's
    label (blind or review). The model was "corrected" when the two differ.
    Confidence is binned into ten steps of 0.1; verdicts without a confidence
    are counted in no_confidence.
    """
    rows = conn.execute(
        """SELECT v.label AS model, v.confidence, l.label AS human
           FROM event_verdict v JOIN events e ON e.id = v.event_id
           LEFT JOIN labels l ON l.event_id = v.event_id
           WHERE e.start_ts >= ? AND e.start_ts < ?""",
        (day_start(first), day_start(last + timedelta(days=1)))).fetchall()
    bins = [{"lo": i / 10, "hi": (i + 1) / 10, "agreed": 0, "corrected": 0, "unchecked": 0}
            for i in range(10)]
    matrix = {m: {h: 0 for h in LABELS} for m in LABELS}
    by_label = {m: 0 for m in LABELS}
    checked = agreed = no_conf = 0
    for r in rows:
        if r["model"] in by_label:
            by_label[r["model"]] += 1
        if r["human"] is None:
            kind = "unchecked"
        else:
            checked += 1
            kind = "agreed" if r["human"] == r["model"] else "corrected"
            agreed += kind == "agreed"
            if r["model"] in matrix:
                matrix[r["model"]][r["human"]] += 1
        if r["confidence"] is None:
            no_conf += 1
        else:
            c = min(max(float(r["confidence"]), 0.0), 1.0)
            bins[min(int(c * 10), 9)][kind] += 1
    return {"judged": len(rows), "checked": checked, "agreed": agreed,
            "corrected": checked - agreed,
            "agree_pct": 100.0 * agreed / checked if checked else None,
            "bins": bins, "no_confidence": no_conf, "matrix": matrix, "by_label": by_label}


# --- system ------------------------------------------------------------------

def queue(conn: sqlite3.Connection) -> dict:
    """Events without a usable production verdict.

    pending is all of them and failed those with at least one failed attempt,
    both counted from the tables. gave_up is the worker's own report (status
    key queue_failed) of events that used up their attempts and are no longer
    tried; waiting = pending - gave_up is what will still be judged.
    """
    row = conn.execute(
        """SELECT COUNT(*) AS pending, MIN(e.start_ts) AS oldest_ts,
                  SUM(EXISTS (SELECT 1 FROM judgments j WHERE j.event_id = e.id
                              AND j.run = 'production' AND j.error IS NOT NULL)) AS failed
           FROM events e
           WHERE e.frames != '[]'  -- frames pruned by retention: nothing left to judge
             AND NOT EXISTS (SELECT 1 FROM judgments j WHERE j.event_id = e.id
                             AND j.run = 'production' AND j.error IS NULL)""").fetchone()
    reported = conn.execute("SELECT value FROM status WHERE key = 'queue_failed'").fetchone()
    try:
        gave_up = min(max(int(float(reported[0])), 0), row["pending"]) if reported else 0
    except ValueError:
        gave_up = 0
    return {"pending": row["pending"], "failed": row["failed"] or 0,
            "gave_up": gave_up, "waiting": row["pending"] - gave_up,
            "oldest_ts": row["oldest_ts"]}


def latency(conn: sqlite3.Connection, last_n: int = 100) -> dict:
    """Median and 95th-percentile judging time over the newest production verdicts."""
    values = sorted(r[0] for r in conn.execute(
        "SELECT latency_ms FROM judgments WHERE run = 'production' AND error IS NULL "
        "ORDER BY id DESC LIMIT ?", (last_n,)))
    return {"n": len(values), "median_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95)}


def counts(conn: sqlite3.Connection) -> dict:
    """Totals for the System and Label pages."""
    row = conn.execute(
        """SELECT (SELECT COUNT(*) FROM events) AS events,
                  (SELECT COUNT(*) FROM sessions) AS sessions,
                  (SELECT COUNT(*) FROM labels WHERE source = 'blind') AS blind,
                  (SELECT COUNT(*) FROM labels WHERE source = 'review') AS review,
                  (SELECT COUNT(*) FROM events e WHERE e.frames IN ('[]', '')
                   AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.event_id = e.id))
                      AS frames_gone,
                  (SELECT MAX(end_ts) FROM events) AS newest_event_ts""").fetchone()
    out = dict(row)
    # Still to label: no label yet, and frames to look at. Events whose frames
    # retention deleted before anyone labelled them (frames_gone) never can be.
    out["unlabelled"] = out["events"] - out["blind"] - out["review"] - out["frames_gone"]
    return out


def percentile(sorted_values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile of an already sorted list; None if empty."""
    if not sorted_values:
        return None
    k = (len(sorted_values) - 1) * pct / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)
