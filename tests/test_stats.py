"""Tests for polo.stats: known inputs, known outputs.

The whole file runs with the process time zone set to America/New_York, so
"local day" is not UTC and the answers do not depend on the machine running
the tests. 2026-11-01 is the day US clocks go back (a 25-hour day).
"""

import json
import os
import time
from datetime import date, datetime, timezone

import pytest

from polo import db, sessions, stats


@pytest.fixture(autouse=True, scope="module")
def new_york_time():
    old = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    yield
    if old is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = old
    time.tzset()


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    yield c
    c.close()


def at(day: str, clock: str = "00:00:00") -> float:
    """Epoch seconds of a local (New York) wall-clock time."""
    return datetime.strptime(f"{day} {clock}", "%Y-%m-%d %H:%M:%S").timestamp()


def add_event(conn, start_ts: float, length: float = 20.0, label: str | None = "drinking",
              confidence: float | None = 0.9, human: str | None = None,
              source: str = "review", error: str | None = None, latency_ms: int = 1000) -> int:
    """An event with a production verdict (label=None: not judged) and
    optionally a person's label."""
    frames = [{"file": f"f_{i:04d}.jpg", "t": i * 0.5} for i in range(int(length * 2) + 1)]
    event_id = conn.execute(
        "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
        "ingested_at) VALUES(?,?,?,?,?,?,?,?)",
        (f"events/x/{start_ts}", "", "", start_ts, start_ts + length, len(frames),
         json.dumps(frames), start_ts)).lastrowid
    if label is not None or error is not None:
        conn.execute(
            "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, confidence, "
            "latency_ms, error, created_ts) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (event_id, "production", "m", "p", 0, label, confidence, latency_ms, error, start_ts))
    if human is not None:
        conn.execute("INSERT INTO labels(event_id, label, source, updated_ts) VALUES(?,?,?,?)",
                     (event_id, human, source, start_ts))
    return event_id


def drinks(conn, day: str, *clocks: str, length: float = 20.0) -> None:
    for clock in clocks:
        add_event(conn, at(day, clock), length)


def build(conn) -> None:
    sessions.rebuild(conn, gap_s=60)


# --- local time --------------------------------------------------------------

def test_day_boundary_is_local_midnight_not_utc(conn):
    # 23:59:30 and 00:00:30 New York time fall on the same UTC date (04:59 and
    # 05:00 UTC) but on different local days.
    late, early = at("2026-12-01", "23:59:30"), at("2026-12-02", "00:00:30")
    assert datetime.fromtimestamp(late, timezone.utc).date() \
        == datetime.fromtimestamp(early, timezone.utc).date()
    add_event(conn, late, 10)
    add_event(conn, early + 600, 10)
    build(conn)
    rows = stats.daily(conn, date(2026, 12, 1), date(2026, 12, 2))
    assert [(r["date"], r["count"]) for r in rows] == [(date(2026, 12, 1), 1), (date(2026, 12, 2), 1)]
    # The same grouping as SQLite's own 'localtime', which db.py tells readers to use.
    sql_days = [r[0] for r in conn.execute(
        "SELECT strftime('%Y-%m-%d', start_ts, 'unixepoch', 'localtime') FROM sessions "
        "ORDER BY start_ts")]
    assert sql_days == ["2026-12-01", "2026-12-02"]


def test_a_session_belongs_to_the_day_it_started(conn):
    add_event(conn, at("2026-12-01", "23:59:50"), 30)   # runs past midnight
    build(conn)
    today = stats.today(conn, now=at("2026-12-02", "08:00:00"))
    assert today["count"] == 0
    assert today["since_last_s"] == pytest.approx(8 * 3600 - 20)
    assert stats.daily(conn, date(2026, 12, 1), date(2026, 12, 2))[0]["count"] == 1


def test_clock_change_day_is_25_hours():
    assert stats.day_start(date(2026, 11, 2)) - stats.day_start(date(2026, 11, 1)) == 25 * 3600
    assert stats.local_date(at("2026-11-01", "23:30:00")) == date(2026, 11, 1)


# --- home page ---------------------------------------------------------------

def test_today_counts_only_today(conn):
    drinks(conn, "2026-12-06", "09:00:00", "21:00:00")
    drinks(conn, "2026-12-07", "07:00:00", "08:30:00", length=30)
    build(conn)
    today = stats.today(conn, now=at("2026-12-07", "09:00:00"))
    assert today["date"] == date(2026, 12, 7)
    assert today["count"] == 2
    assert today["drinking_s"] == 60
    assert today["since_last_s"] == pytest.approx(30 * 60 - 30)
    assert today["last_end_ts"] == at("2026-12-07", "08:30:30")
    assert [s["start_ts"] for s in today["sessions"]] == [at("2026-12-07", "07:00:00"),
                                                         at("2026-12-07", "08:30:00")]


def test_today_with_nothing_recorded(conn):
    today = stats.today(conn, now=at("2026-12-07", "09:00:00"))
    assert (today["count"], today["drinking_s"], today["since_last_s"]) == (0, 0, None)
    usual = stats.usual(conn, now=at("2026-12-07", "09:00:00"))
    assert usual["days_used"] == 0 and usual["count_by_now"] is None
    assert stats.compare(today, usual)["state"] == "no_baseline"
    assert not stats.gap_alert(today)


FIVE_A_DAY = ("07:00:00", "08:00:00", "09:00:00", "15:00:00", "20:00:00")


def week_of_five(conn, today_clocks=()):
    """Recording starts 2026-11-29; 30 Nov to 6 Dec each have five 20 s drinks."""
    add_event(conn, at("2026-11-29", "18:00:00"), 5, label="other")
    for d in range(30, 31):
        drinks(conn, f"2026-11-{d}", *FIVE_A_DAY)
    for d in range(1, 7):
        drinks(conn, f"2026-12-0{d}", *FIVE_A_DAY)
    drinks(conn, "2026-12-07", *today_clocks)
    build(conn)


def test_usual_compares_like_with_like(conn):
    week_of_five(conn, today_clocks=("07:10:00", "08:10:00"))
    now = at("2026-12-07", "10:00:00")
    usual = stats.usual(conn, now)
    assert usual["days_used"] == 7
    assert usual["count_full"] == 5 and usual["drinking_s_full"] == 100
    # By 10:00 a normal day has had three of its five drinks.
    assert usual["count_by_now"] == 3 and usual["drinking_s_by_now"] == 60
    today = stats.today(conn, now)
    cmp = stats.compare(today, usual, low_pct=50)
    # 2 against the usual 3 by now is fine. Against the full-day 5 it would
    # be 40%, a false alarm every morning.
    assert cmp["state"] == "normal"
    assert cmp["count_ratio"] == pytest.approx(2 / 3)
    assert today["count"] / usual["count_full"] < 0.5


def test_low_needs_both_measures_below_the_threshold(conn):
    week_of_five(conn, today_clocks=("07:10:00",))
    now = at("2026-12-07", "16:00:00")                 # usual by now: 4 drinks, 80 s
    today, usual = stats.today(conn, now), stats.usual(conn, now)
    assert usual["count_by_now"] == 4
    assert stats.compare(today, usual, low_pct=50)["state"] == "low"      # 1 of 4, 20 s of 80 s
    assert stats.compare(today, usual, low_pct=20)["state"] == "normal"   # threshold is a setting
    # One long drink: few visits but plenty of water. Not an alert.
    conn.execute("UPDATE sessions SET duration_s = 75 WHERE start_ts >= ?", (at("2026-12-07"),))
    today = stats.today(conn, now)
    assert stats.compare(today, usual, low_pct=50)["state"] == "normal"


def test_too_early_in_the_day_to_judge(conn):
    week_of_five(conn)
    now = at("2026-12-07", "07:30:00")                 # usually 1 drink by now
    cmp = stats.compare(stats.today(conn, now), stats.usual(conn, now))
    assert cmp["state"] == "early"


def test_more_than_usual(conn):
    week_of_five(conn, today_clocks=("06:00:00", "06:30:00", "07:00:00", "07:30:00", "08:00:00",
                                     "09:00:00"))
    now = at("2026-12-07", "10:00:00")                 # 6 against the usual 3
    assert stats.compare(stats.today(conn, now), stats.usual(conn, now))["state"] == "high"


def test_days_without_recording_and_the_first_day_are_left_out(conn):
    add_event(conn, at("2026-12-03", "20:00:00"), 20)          # the day recording began
    drinks(conn, "2026-12-04", *FIVE_A_DAY)
    # 5 Dec: the camera was off, nothing at all was captured.
    add_event(conn, at("2026-12-06", "12:00:00"), 5, label="other")   # a day seen, zero drinks
    build(conn)
    now = at("2026-12-07", "23:00:00")
    usual = stats.usual(conn, now)
    used = {p["date"]: p["used"] for p in usual["per_day"]}
    assert used[date(2026, 12, 3)] is False      # first day: partial
    assert used[date(2026, 12, 4)] is True
    assert used[date(2026, 12, 5)] is False      # no events: no evidence the camera ran
    assert used[date(2026, 12, 6)] is True       # zero drinks, but really observed
    assert usual["days_used"] == 2 and usual["count_full"] == 2.5
    assert stats.compare(stats.today(conn, now), usual)["state"] == "no_baseline"


def test_gap_alert(conn):
    drinks(conn, "2026-12-06", "08:00:00")
    build(conn)
    today = stats.today(conn, now=at("2026-12-07", "08:00:00"))    # 24 h later
    assert stats.gap_alert(today, gap_hours=18)
    assert not stats.gap_alert(today, gap_hours=30)
    assert not stats.gap_alert(today, gap_hours=0)                  # 0 = switched off


# --- analytics ---------------------------------------------------------------

def test_daily_is_zero_filled_and_measures_gaps(conn):
    drinks(conn, "2026-12-01", "08:00:00", "20:00:00", length=30)
    drinks(conn, "2026-12-03", "06:00:00", length=10)
    build(conn)
    rows = stats.daily(conn, date(2026, 12, 1), date(2026, 12, 4))
    assert [r["count"] for r in rows] == [2, 0, 1, 0]
    assert [r["drinking_s"] for r in rows] == [60, 0, 10, 0]
    assert rows[0]["longest_gap_s"] == 12 * 3600 - 30        # 08:00:30 to 20:00
    assert rows[1]["longest_gap_s"] is None
    assert rows[2]["longest_gap_s"] == 34 * 3600 - 30        # from 1 Dec 20:00:30, over a whole day
    assert stats.longest_gap(conn, date(2026, 12, 1), date(2026, 12, 4)) == {
        "gap_s": 34 * 3600 - 30, "from_ts": at("2026-12-01", "20:00:30"),
        "to_ts": at("2026-12-03", "06:00:00")}
    assert stats.longest_gap(conn, date(2026, 12, 3), date(2026, 12, 4)) is None


def test_by_hour_and_heatmap(conn):
    drinks(conn, "2026-12-01", "07:05:00", "07:50:00", "19:00:00")
    drinks(conn, "2026-12-02", "07:59:59")
    build(conn)
    hours = stats.by_hour(conn, date(2026, 12, 1), date(2026, 12, 2))
    assert len(hours) == 24
    assert {h["hour"]: h["count"] for h in hours if h["count"]} == {7: 3, 19: 1}
    heat = stats.heatmap(conn, date(2026, 12, 1), date(2026, 12, 2))
    assert heat["days"] == [date(2026, 12, 1), date(2026, 12, 2)]
    assert heat["counts"][0][7] == 2 and heat["counts"][0][19] == 1 and heat["counts"][1][7] == 1
    assert heat["max"] == 2 and sum(map(sum, heat["counts"])) == 4


def test_duration_histogram(conn):
    for i, length in enumerate((5, 9.5, 10, 29, 44, 61, 200)):
        add_event(conn, at("2026-12-01", f"{8 + i}:00:00"), length)
    build(conn)
    hist = stats.duration_histogram(conn, date(2026, 12, 1), date(2026, 12, 1))
    assert [b["count"] for b in hist["buckets"]] == [2, 1, 1, 1, 0, 1, 0, 1]
    assert hist["buckets"][0]["label"] == "<10 s" and hist["buckets"][-1]["label"] == "2 min+"
    assert hist["n"] == 7 and hist["median_s"] == 29


def test_visits_group_events_and_know_whether_the_cat_drank(conn):
    t = at("2026-12-01", "09:00:00")
    add_event(conn, t, 10, label="sniffing")            # sniffs...
    add_event(conn, t + 30, 20, label="drinking")       # ...then drinks: one drinking visit
    add_event(conn, t + 600, 8, label="sniffing")       # comes back, leaves without drinking
    add_event(conn, t + 630, 8, label="sniffing")       # same visit, second clip
    add_event(conn, t + 900, 5, label="other")          # a person: not a visit
    add_event(conn, t + 1200, 5, label="drinking", human="sniffing")   # a person overrules
    add_event(conn, t + 1500, 5, label=None)            # not judged: not a visit yet
    build(conn)
    vs = stats.visits(conn, at("2026-12-01"), at("2026-12-02"), gap_s=60)
    assert [(v["drank"], len(v["event_ids"])) for v in vs] == [(True, 2), (False, 2), (False, 1)]
    share = stats.visit_share(conn, date(2026, 12, 1), date(2026, 12, 1), gap_s=60)
    assert share == {"visits": 3, "drank": 1, "no_drink": 2,
                     "no_drink_pct": pytest.approx(200 / 3)}
    day = stats.daily(conn, date(2026, 12, 1), date(2026, 12, 1), gap_s=60)[0]
    assert (day["visits"], day["visits_no_drink"]) == (3, 2)


def test_model_metrics(conn):
    t = at("2026-12-01", "09:00:00")
    add_event(conn, t, label="drinking", confidence=0.95, human="drinking", source="blind")
    add_event(conn, t + 100, label="drinking", confidence=0.91, human="sniffing")
    add_event(conn, t + 200, label="other", confidence=0.55)
    add_event(conn, t + 300, label="no_cat", confidence=1.0, human="no_cat")
    add_event(conn, t + 400, label="sniffing", confidence=None)
    add_event(conn, t + 500, label=None, human="other")          # labelled, never judged
    add_event(conn, t + 600, label=None, error="timeout")        # only a failed attempt
    m = stats.model_metrics(conn, date(2026, 12, 1), date(2026, 12, 1))
    assert (m["judged"], m["checked"], m["agreed"], m["corrected"]) == (5, 3, 2, 1)
    assert m["agree_pct"] == pytest.approx(200 / 3)
    assert m["no_confidence"] == 1
    assert m["bins"][9] == {"lo": 0.9, "hi": 1.0, "agreed": 2, "corrected": 1, "unchecked": 0}
    assert m["bins"][5]["unchecked"] == 1
    assert m["matrix"]["drinking"] == {"drinking": 1, "sniffing": 1, "other": 0, "no_cat": 0}
    assert m["by_label"] == {"drinking": 2, "sniffing": 1, "other": 1, "no_cat": 1}
    empty = stats.model_metrics(conn, date(2026, 11, 1), date(2026, 11, 2))
    assert empty["judged"] == 0 and empty["agree_pct"] is None


def test_analytics_range_is_trimmed_to_the_first_event(conn):
    now = at("2026-12-07", "12:00:00")
    assert stats.analytics_range(conn, 30, now) is None
    add_event(conn, at("2026-12-01", "10:00:00"))
    assert stats.analytics_range(conn, 30, now) == (date(2026, 12, 1), date(2026, 12, 7))
    assert stats.analytics_range(conn, 3, now) == (date(2026, 12, 5), date(2026, 12, 7))


# --- system ------------------------------------------------------------------

def test_queue_and_latency(conn):
    t = at("2026-12-01", "09:00:00")
    assert stats.queue(conn) == {"pending": 0, "failed": 0, "gave_up": 0, "waiting": 0,
                                 "oldest_ts": None}
    assert stats.latency(conn) == {"n": 0, "median_ms": None, "p95_ms": None}
    for i, ms in enumerate((1000, 2000, 3000, 4000, 5000)):
        add_event(conn, t + i * 100, latency_ms=ms)
    add_event(conn, t + 1000, label=None)                           # never tried
    failed = add_event(conn, t + 1100, label=None, error="timeout") # tried, failed
    assert stats.queue(conn) == {"pending": 2, "failed": 1, "gave_up": 0, "waiting": 2,
                                 "oldest_ts": t + 1000}
    # The worker reports how many it has stopped retrying; those are not "waiting".
    db.set_status(conn, "queue_failed", "1")
    q = stats.queue(conn)
    assert (q["pending"], q["gave_up"], q["waiting"]) == (2, 1, 1)
    for nonsense, gave_up in (("many", 0), ("99", 2), ("-4", 0)):
        db.set_status(conn, "queue_failed", nonsense)
        assert stats.queue(conn)["gave_up"] == gave_up
    db.set_status(conn, "queue_failed", "0")
    conn.execute("INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, "
                 "latency_ms, created_ts) VALUES(?, 'production', 'm', 'p', 0, 'other', 9000, 0)",
                 (failed,))                                         # the retry worked
    assert stats.queue(conn)["pending"] == 1
    conn.execute("INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, "
                 "latency_ms, created_ts) VALUES(?, 'eval-1', 'm', 'p', 0, 'other', 99000, 0)",
                 (failed,))                                         # evaluation runs do not count
    lat = stats.latency(conn)
    assert lat["n"] == 6 and lat["median_ms"] == 3500
    assert lat["p95_ms"] == pytest.approx(8000)


def test_counts(conn):
    t = at("2026-12-01", "09:00:00")
    add_event(conn, t, human="drinking", source="blind")
    add_event(conn, t + 100, human="other", source="review")
    add_event(conn, t + 200)
    build(conn)
    c = stats.counts(conn)
    assert (c["events"], c["blind"], c["review"], c["unlabelled"]) == (3, 1, 1, 1)
    assert c["newest_event_ts"] == t + 220
    # Retention deleted the frames of two events: the labelled one keeps its
    # label, the unlabelled one can no longer be labelled.
    conn.execute("UPDATE events SET frames = '[]' WHERE start_ts IN (?, ?)", (t, t + 200))
    c = stats.counts(conn)
    assert (c["events"], c["blind"], c["frames_gone"], c["unlabelled"]) == (3, 1, 1, 0)


def test_percentile():
    assert stats.percentile([], 50) is None
    assert stats.percentile([7], 95) == 7
    assert stats.percentile([1, 2, 3, 4], 50) == 2.5
    assert stats.percentile([0, 10], 95) == pytest.approx(9.5)
