"""The weekly health report.

Owned by the reports feature. The worker calls `tick` at the end of every pass.

A week is an ISO week, Monday to Sunday in the Pi's local time, named like
"2026-W50". `build` works out everything the report page shows for one week;
`tick` raises one alert of kind `weekly_report` on the Monday morning after a
week has ended, with a short summary and the link, and polo.alerts sends it.

What the numbers are, since this page may be handed to a vet:

- A "drink" is a row of the `sessions` table: drinking events the model (or a
  person who corrected it) saw, merged when they are close together.
- Drinking *time* is the span of frames labelled as drinking, at two frames a
  second. It has not been checked against a stopwatch and it is not a volume.
- Per-day averages use full days only: not the day recording began, not a
  day still in progress, and not a day the camera mostly missed.
- Whether the camera was on is known from its check-in frames (one every 10
  minutes), which are kept for 14 days. For an older week a day counts as
  recorded when the camera saved at least one event that day.

Nothing here writes to the database except the one alert a week.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

from . import alerts, sessions, stats
from .web.formatting import duration, number, plural

# The report goes out on Monday at this hour, local time ...
REPORT_HOUR = 8
# ... or later that day if events of the week are still waiting to be judged,
# or on a later day if the worker was not running; but not after this long.
WAIT_FOR_JUDGING_S = 12 * 3600.0
LATE_LIMIT_S = 3 * 86400.0
CHECK_EVERY_S = 600.0
# sessions.cat_id value used here for "a cat nobody could name".
UNNAMED = 0

_WEEK_RE = re.compile(r"(\d{4})-W(\d{2})")


# --- weeks -------------------------------------------------------------------

def week_monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def week_id(monday: date) -> str:
    year, week, _ = monday.isocalendar()
    return f"{year}-W{week:02d}"


def parse_week(text: str) -> date | None:
    """The Monday of "2026-W50"; None if that is not a week."""
    m = _WEEK_RE.fullmatch(text or "")
    if not m or not 2000 <= int(m.group(1)) <= 2200:
        return None
    try:
        return date.fromisocalendar(int(m.group(1)), int(m.group(2)), 1)
    except ValueError:
        return None


def week_span(monday: date) -> tuple[float, float]:
    return stats.day_start(monday), stats.day_start(monday + timedelta(days=7))


def weeks(conn: sqlite3.Connection, now: float) -> list[dict]:
    """The weeks in which the camera recorded anything, newest first:
    [{"id", "first", "last", "days_recorded", "drinks", "drinking_s", "in_progress"}]."""
    out: dict[date, dict] = {}

    def week(day_text: str) -> dict:
        monday = week_monday(date.fromisoformat(day_text))
        return out.setdefault(monday, {
            "id": week_id(monday), "first": monday, "last": monday + timedelta(days=6),
            "days_recorded": 0, "drinks": 0, "drinking_s": 0.0})

    for r in conn.execute("SELECT DISTINCT strftime('%Y-%m-%d', start_ts, 'unixepoch', "
                          "'localtime') FROM events"):
        week(r[0])["days_recorded"] += 1
    for r in conn.execute("SELECT strftime('%Y-%m-%d', start_ts, 'unixepoch', 'localtime'), "
                          "COUNT(*), SUM(duration_s) FROM sessions GROUP BY 1"):
        if week_monday(date.fromisoformat(r[0])) in out:
            w = week(r[0])
            w["drinks"] += r[1]
            w["drinking_s"] += r[2]
    today = stats.local_date(now)
    for w in out.values():
        w["in_progress"] = w["first"] <= today <= w["last"]
    return [out[m] for m in sorted(out, reverse=True)]


# --- the days of a week ------------------------------------------------------

def _heartbeat_days(data_dir: Path | str) -> tuple[date, date] | None:
    """The first and last day for which check-in frames are on disk."""
    days = []
    try:
        for entry in (Path(data_dir) / "heartbeat").iterdir():
            try:
                days.append(date.fromisoformat(entry.name))
            except ValueError:
                continue
    except OSError:
        return None
    return (min(days), max(days)) if days else None


def _local_camera_on(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM devices WHERE kind = 'local' AND enabled = 1").fetchone() \
        is not None


def day_meta(conn: sqlite3.Connection, data_dir: Path | str, monday: date,
             now: float) -> list[dict]:
    """The seven days of a week with how well each was recorded:
    {"date", "events", "coverage", "status", "why"}.

    status: full | partial | none (nothing recorded) | future.
    coverage: the share of the day (so far) the local camera was on, or None
    when its check-in frames for that day are no longer kept."""
    t0, t1 = week_span(monday)
    events: dict[date, int] = {}
    for r in conn.execute("SELECT start_ts FROM events WHERE start_ts >= ? AND start_ts < ?",
                          (t0, t1)):
        d = stats.local_date(r[0])
        events[d] = events.get(d, 0) + 1
    known = _heartbeat_days(data_dir) if _local_camera_on(conn) else None
    first_day, today = stats.first_event_day(conn), stats.local_date(now)
    out = []
    for i in range(7):
        d = monday + timedelta(days=i)
        row = {"date": d, "events": events.get(d, 0), "coverage": None, "status": "full",
               "why": ""}
        if d > today:
            row["status"] = "future"
            out.append(row)
            continue
        a, b = stats.day_start(d), min(stats.day_start(d + timedelta(days=1)), now)
        if known and known[0] <= d <= known[1] and b > a:
            beats = alerts.heartbeats(data_dir, a, b)
            row["coverage"] = alerts.watched_seconds(beats, a, b) / (b - a)
        if row["coverage"] is not None:
            if row["coverage"] < 0.05 and not row["events"]:
                row["status"], row["why"] = "none", "the camera was off"
            elif row["coverage"] < alerts.MIN_COVERAGE:
                row["status"] = "partial"
                row["why"] = f"the camera was on for about {row['coverage'] * 100:.0f}% of the day"
        elif not row["events"]:
            row["status"], row["why"] = "none", "nothing was recorded"
        if row["status"] != "none" and d == first_day:
            row["status"], row["why"] = "partial", "recording began on this day"
        elif row["status"] == "full" and d == today:
            row["status"], row["why"] = "partial", "still in progress"
        out.append(row)
    return out


# --- one cat's week ----------------------------------------------------------

_CAT_SQL = "(:cat IS NULL OR {col} = :cat OR (:cat = 0 AND {col} IS NULL))"


def _sessions(conn: sqlite3.Connection, t0: float, t1: float, cat: int | None) -> list[dict]:
    """Drinks that started in [t0, t1), oldest first. cat None = every cat,
    UNNAMED = those without a name."""
    return [dict(r) for r in conn.execute(
        "SELECT start_ts, end_ts, duration_s, cat_id, device_id FROM sessions "
        f"WHERE start_ts >= :t0 AND start_ts < :t1 AND {_CAT_SQL.format(col='cat_id')} "
        "ORDER BY start_ts", {"t0": t0, "t1": t1, "cat": cat})]


def _visits(conn: sqlite3.Connection, t0: float, t1: float, cat: int | None,
            gap_s: float) -> list[dict]:
    """Visits to a bowl that started in [t0, t1): runs of events with the cat
    at the bowl (drinking or sniffing), same cat and same camera, at most
    gap_s apart. A visit "drank" if any of its events is drinking."""
    rows = conn.execute(
        "SELECT e.start_ts, e.end_ts, e.device_id, x.label, x.cat_id "
        "FROM event_effective x JOIN events e ON e.id = x.event_id "
        "WHERE x.label IN ('drinking', 'sniffing') AND e.start_ts >= :t0 AND e.start_ts < :t1 "
        f"AND {_CAT_SQL.format(col='x.cat_id')} ORDER BY e.start_ts",
        {"t0": t0, "t1": t1, "cat": cat}).fetchall()
    out: list[dict] = []
    current: dict[tuple, dict] = {}
    for r in rows:
        key = (r["cat_id"] if cat is not None else None, r["device_id"])
        visit = current.get(key)
        if visit is not None and r["start_ts"] - visit["end_ts"] <= gap_s:
            visit["end_ts"] = max(visit["end_ts"], r["end_ts"])
            visit["drank"] = visit["drank"] or r["label"] == "drinking"
        else:
            current[key] = {"start_ts": r["start_ts"], "end_ts": r["end_ts"],
                            "drank": r["label"] == "drinking"}
            out.append(current[key])
    return out


def _per_day(conn: sqlite3.Connection, meta: list[dict], cat: int | None, gap_s: float) -> dict:
    """A week's drinks and visits for one cat, by day and in total."""
    monday = meta[0]["date"]
    t0, t1 = week_span(monday)
    rows = _sessions(conn, t0, t1, cat)
    days = {m["date"]: dict(m, count=0, drinking_s=0.0, visits=0, visits_no_drink=0,
                            longest_gap_s=None) for m in meta}
    hours = [0] * 24
    before = conn.execute(
        f"SELECT MAX(end_ts) FROM sessions WHERE start_ts < :t0 AND "
        f"{_CAT_SQL.format(col='cat_id')}", {"t0": t0, "cat": cat}).fetchone()[0]
    prev_end, longest = before, None
    for s in rows:
        day = days[stats.local_date(s["start_ts"])]
        day["count"] += 1
        day["drinking_s"] += s["duration_s"]
        hours[datetime.fromtimestamp(s["start_ts"]).hour] += 1
        if prev_end is not None:
            gap = max(s["start_ts"] - prev_end, 0.0)
            if day["longest_gap_s"] is None or gap > day["longest_gap_s"]:
                day["longest_gap_s"] = gap
            if longest is None or gap > longest["gap_s"]:
                longest = {"gap_s": gap, "from_ts": prev_end, "to_ts": s["start_ts"]}
        prev_end = s["end_ts"] if prev_end is None else max(prev_end, s["end_ts"])
    visits = _visits(conn, t0, t1, cat, gap_s)
    for v in visits:
        day = days[stats.local_date(v["start_ts"])]
        day["visits"] += 1
        day["visits_no_drink"] += 0 if v["drank"] else 1
    full = [d for d in days.values() if d["status"] == "full"]
    durations = sorted(s["duration_s"] for s in rows)
    n_visits, no_drink = len(visits), sum(1 for v in visits if not v["drank"])
    return {
        "days": list(days.values()), "hours": hours, "longest_gap": longest,
        "total_count": len(rows), "total_s": sum(durations),
        "median_s": stats.percentile(durations, 50),
        "mean_s": sum(durations) / len(durations) if durations else None,
        "full_days": len(full),
        "per_day_count": sum(d["count"] for d in full) / len(full) if full else None,
        "per_day_s": sum(d["drinking_s"] for d in full) / len(full) if full else None,
        "visits": {"visits": n_visits, "no_drink": no_drink, "drank": n_visits - no_drink,
                   "no_drink_pct": 100.0 * no_drink / n_visits if n_visits else None},
    }


def _change(new: float | None, old: float | None) -> float | None:
    """Percent change from old to new; None when there is nothing to compare."""
    if new is None or old is None or old <= 0:
        return None
    return 100.0 * (new - old) / old


def busiest_hours(hours: list[int]) -> dict | None:
    """The three-hour window with the most drinks: {"from", "to", "share"}."""
    total = sum(hours)
    if not total:
        return None
    best = max(range(24), key=lambda h: sum(hours[(h + i) % 24] for i in range(3)))
    return {"from": best, "to": (best + 3) % 24,
            "share": 100.0 * sum(hours[(best + i) % 24] for i in range(3)) / total}


def _cats_of_week(conn: sqlite3.Connection, t0: float, t1: float) -> list[dict]:
    """The cats a week's report has a section for: [{"id", "name", "filter"}].

    The active cats, plus any cat with drinks in that week. With one such cat
    its section counts every drink (filter None), as the home page does; with
    several, each cat gets its own drinks and the unnamed ones a section too."""
    cats = [dict(r) for r in conn.execute(
        "SELECT id, name FROM cats WHERE active = 1 OR id IN "
        "(SELECT cat_id FROM sessions WHERE start_ts >= ? AND start_ts < ?) ORDER BY id",
        (t0, t1))]
    if not cats:
        return [{"id": None, "name": "Your cat", "filter": None}]
    if len(cats) == 1:
        return [{"id": cats[0]["id"], "name": cats[0]["name"], "filter": None}]
    out = [{"id": c["id"], "name": c["name"], "filter": c["id"]} for c in cats]
    unnamed = conn.execute("SELECT 1 FROM sessions WHERE cat_id IS NULL AND start_ts >= ? "
                           "AND start_ts < ? LIMIT 1", (t0, t1)).fetchone()
    if unnamed:
        out.append({"id": None, "name": "Not identified", "filter": UNNAMED})
    return out


def _checks(conn: sqlite3.Connection, t0: float, t1: float) -> dict:
    """What people and the model have said about a week's events."""
    rows = conn.execute(
        "SELECT e.frames != '[]' AS has_frames, v.label AS model, l.label AS human "
        "FROM events e LEFT JOIN event_verdict v ON v.event_id = e.id "
        "LEFT JOIN labels l ON l.event_id = e.id "
        "WHERE e.start_ts >= ? AND e.start_ts < ?", (t0, t1)).fetchall()
    out = {"events": len(rows), "judged": 0, "checked": 0, "corrected": 0, "added": 0,
           "removed": 0, "waiting": 0, "lost": 0, "drinks_model_only": 0, "drinks_checked": 0}
    for r in rows:
        model, human = r["model"], r["human"]
        out["judged"] += model is not None
        if human is not None:
            out["checked"] += 1
            if model is not None and human != model:
                out["corrected"] += 1
                out["added"] += human == "drinking"
                out["removed"] += model == "drinking"
        elif model is None:
            out["waiting" if r["has_frames"] else "lost"] += 1
        if (human or model) == "drinking":
            out["drinks_checked" if human is not None else "drinks_model_only"] += 1
    return out


def has_data(conn: sqlite3.Connection, monday: date) -> bool:
    t0, t1 = week_span(monday)
    return conn.execute("SELECT 1 FROM events WHERE start_ts >= ? AND start_ts < ? LIMIT 1",
                        (t0, t1)).fetchone() is not None


def build(conn: sqlite3.Connection, data_dir: Path | str, monday: date,
          now: float) -> dict:
    """Everything the report page for the week starting `monday` shows."""
    t0, t1 = week_span(monday)
    gap_s = sessions.gap_setting(conn)
    meta = day_meta(conn, data_dir, monday, now)
    prev_monday = monday - timedelta(days=7)
    prev_meta = day_meta(conn, data_dir, prev_monday, now) if has_data(conn, prev_monday) else None
    raised = alerts.in_range(conn, t0, t1)
    today = stats.local_date(now)
    known = _heartbeat_days(data_dir) if _local_camera_on(conn) else None

    cats = []
    for cat in _cats_of_week(conn, t0, t1):
        week = _per_day(conn, meta, cat["filter"], gap_s)
        prev = _per_day(conn, prev_meta, cat["filter"], gap_s) if prev_meta else None
        if prev is not None and not prev["full_days"]:
            prev = None
        gap = week["longest_gap"]
        if gap is not None and known and known[0] <= stats.local_date(gap["from_ts"]) \
                and stats.local_date(gap["to_ts"]) <= known[1]:
            # Only when check-in frames are kept for the whole of the gap.
            gap["camera_off_s"] = gap["gap_s"] - alerts.watched_seconds(
                alerts.heartbeats(data_dir, gap["from_ts"], gap["to_ts"]),
                gap["from_ts"], gap["to_ts"])
        mine = [a for a in raised if a["kind"] in ("low_intake", "long_gap")
                and (cat["filter"] is None or a["cat_id"] == cat["id"])]
        cats.append({
            **cat, **week,
            "prev": prev and {k: prev[k] for k in ("full_days", "per_day_count", "per_day_s",
                                                    "total_count")},
            "change_count": _change(week["per_day_count"], prev and prev["per_day_count"]),
            "change_s": _change(week["per_day_s"], prev and prev["per_day_s"]),
            "busiest": busiest_hours(week["hours"]),
            "alerts": mine,
        })

    recorded = [m for m in meta if m["status"] in ("full", "partial")]
    elapsed = [m for m in meta if m["status"] != "future"]
    all_weeks = [w["id"] for w in weeks(conn, now)]
    return {
        "id": week_id(monday), "first": monday, "last": monday + timedelta(days=6),
        "week_no": monday.isocalendar()[1],
        "in_progress": monday <= today <= monday + timedelta(days=6),
        "future": monday > today,
        "generated_ts": now,
        "days": meta, "cats": cats, "multi": len(cats) > 1,
        "days_recorded": len(recorded), "days_full": sum(m["status"] == "full" for m in meta),
        "days_elapsed": len(elapsed),
        "coverage_known": any(m["coverage"] is not None for m in meta),
        "checks": _checks(conn, t0, t1),
        "system_alerts": [a for a in raised if a["kind"] not in ("low_intake", "long_gap")],
        "n_alerts": len(raised),
        "cameras": [dict(r) for r in conn.execute(
            "SELECT d.id, d.name, d.bowl, d.kind, (SELECT COUNT(*) FROM events e "
            "WHERE e.device_id = d.id AND e.start_ts >= ? AND e.start_ts < ?) AS events "
            "FROM devices d ORDER BY d.id", (t0, t1))],
        "has_data": bool(recorded),
        "prev_id": week_id(prev_monday) if week_id(prev_monday) in all_weeks else None,
        "next_id": week_id(monday + timedelta(days=7))
        if week_id(monday + timedelta(days=7)) in all_weeks else None,
        "session_gap_s": gap_s,
    }


# --- the Monday message ------------------------------------------------------

def period_text(first: date, last: date) -> str:
    """"7 to 13 December" / "28 December to 3 January"."""
    if first.month == last.month:
        return f"{first.day} to {last.day} {last:%B}"
    return f"{first.day} {first:%B} to {last.day} {last:%B}"


def _signed(pct: float) -> str:
    return f"{'+' if pct >= 0 else '−'}{abs(pct):.0f}%"


def summary_text(report: dict) -> str:
    """The week in a few sentences, for the message that carries the link."""
    lines = []
    for cat in report["cats"]:
        if not cat["total_count"] and cat["filter"] == UNNAMED:
            continue
        text = f"{cat['name']}: {plural(cat['total_count'], 'drink')}"
        if cat["per_day_count"] is not None:
            text += (f", {number(cat['per_day_count'])} a day and about "
                     f"{duration(cat['per_day_s'])} of drinking a day "
                     f"(over {plural(cat['full_days'], 'full day')})")
        text += "."
        if cat["change_count"] is not None:
            text += (f" Against the week before: drinks {_signed(cat['change_count'])}, "
                     f"drinking time {_signed(cat['change_s'])}.")
        if cat["longest_gap"]:
            text += f" Longest gap between drinks: {duration(cat['longest_gap']['gap_s'])}."
        lines.append(text)
    tail = (f"The camera recorded on {report['days_recorded']} of "
            f"{plural(report['days_elapsed'], 'day')}")
    partial = report["days_recorded"] - report["days_full"]
    tail += f" ({plural(partial, 'partial day')})." if partial else "."
    if report["n_alerts"]:
        tail += f" {plural(report['n_alerts'], 'alert')} this week."
    tail += " Drinking time is the camera's estimate, not a measured amount."
    return "\n".join(lines + [tail])


def report_title(report: dict) -> str:
    names = [c["name"] for c in report["cats"] if c["filter"] != UNNAMED]
    who = f"{names[0]}'s week" if len(names) == 1 else "The cats' week"
    return f"{who}: {period_text(report['first'], report['last'])}"


def tick(worker, now: float) -> None:
    """Sends the report for a week that has just ended, once."""
    st = vars(worker).setdefault("_reports_state", {"next": 0.0})
    if now < st["next"]:
        return
    st["next"] = now + CHECK_EVERY_S
    this_monday = week_monday(stats.local_date(now))
    due = datetime.combine(this_monday, dtime(REPORT_HOUR)).timestamp()
    if now < due:
        st["next"] = due
        return
    next_due = datetime.combine(this_monday + timedelta(days=7), dtime(REPORT_HOUR)).timestamp()
    conn = worker.conn
    ended = this_monday - timedelta(days=7)
    key = f"weekly_report:{week_id(ended)}"
    if now > due + LATE_LIMIT_S or alerts.exists(conn, key) or not has_data(conn, ended):
        st["next"] = next_due
        return
    if not alerts.thresholds(conn)["weekly_report"]:
        return                      # switched off; it may be switched on later today
    t0, t1 = week_span(ended)
    if now < due + WAIT_FOR_JUDGING_S and alerts.waiting_events(conn, t0, t1):
        return                      # the week's last events are still being judged
    report = build(conn, worker.data_dir, ended, now)
    found = alerts.Found("weekly_report", key, report_title(report), summary_text(report))
    if alerts.raise_alert(conn, found, now) is not None:
        alerts.deliver(conn, now, alerts.state_of(worker, now))
    st["next"] = next_due

