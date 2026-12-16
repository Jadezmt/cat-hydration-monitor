"""Tests for polo.reports (what a week's report says, and the Monday message)
and for the /reports pages. Nothing is sent anywhere: the SMTP connection of
polo.notify is replaced by a fake mailbox."""

import json
import re
import time
import types
from datetime import date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from polo import alerts, auth, db, notify, reports
from polo.web.app import create_app

MONDAY = date(2026, 12, 7)              # the Monday of 2026-W50


def at(day, hour=0, minute=0) -> float:
    """Local time on MONDAY + `day` days, as epoch seconds."""
    return (datetime(MONDAY.year, MONDAY.month, MONDAY.day)
            + timedelta(days=day, hours=hour, minutes=minute)).timestamp()


class Mailbox:
    """Stands in for the mail server: keeps what was mailed."""

    def __init__(self):
        self.mails = []

    def __call__(self, host, port):          # used as notify._smtp
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def ehlo(self):
        pass

    def has_extn(self, name):
        return True

    def starttls(self, context=None):
        pass

    def login(self, user, password):
        pass

    def send_message(self, msg, from_addr=None, to_addrs=None):
        self.mails.append(msg)
        return {}


@pytest.fixture(autouse=True)
def outbox(monkeypatch):
    box = Mailbox()
    monkeypatch.setattr(notify, "_smtp", box)
    return box


class Home:
    def __init__(self, data):
        self.data = data
        self.data.mkdir(exist_ok=True)
        self.conn = db.connect(self.data / "polo.db")
        self.worker = types.SimpleNamespace(conn=self.conn, data_dir=self.data)
        self.n = 0

    def event(self, ts, label="other", cat_id=None, judged=True, human=None, length=10.0) -> int:
        """An event with the model's verdict `label`, and a person's `human` label if given."""
        self.n += 1
        with self.conn:
            event_id = self.conn.execute(
                "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, "
                "frames, ingested_at) VALUES(?,?,?,?,?,?,?,?)",
                (f"events/x/{self.n}", "", "", ts, ts + length, 1,
                 json.dumps([{"file": "f_0000.jpg", "t": 0.0}]), ts)).lastrowid
            at_bowl = label in ("drinking", "sniffing")
            if judged:
                self.conn.execute(
                    "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, "
                    "created_ts, cat_id) VALUES(?, 'production', 'm', 'p', 0, ?, ?, ?)",
                    (event_id, label, ts + 20, (cat_id or 1) if at_bowl else None))
            if human:
                self.conn.execute(
                    "INSERT INTO labels(event_id, label, source, updated_ts, cat_id) "
                    "VALUES(?, ?, 'review', ?, ?)",
                    (event_id, human, ts + 99,
                     (cat_id or 1) if human in ("drinking", "sniffing") else None))
        return event_id

    def drink(self, ts, seconds=30.0, cat_id=1, **event) -> None:
        """A drinking event and the session it makes."""
        self.event(ts, "drinking", cat_id=cat_id, length=seconds, **event)
        with self.conn:
            self.conn.execute(
                "INSERT INTO sessions(started_at, ended_at, start_ts, end_ts, duration_s, "
                "n_events, cat_id, device_id) VALUES('', '', ?, ?, ?, 1, ?, 1)",
                (ts, ts + seconds, seconds, cat_id))

    def beats(self, start, end, every=600) -> None:
        ts = start
        while ts <= end:
            t = datetime.fromtimestamp(ts)
            folder = self.data / "heartbeat" / t.strftime("%Y-%m-%d")
            folder.mkdir(parents=True, exist_ok=True)
            (folder / (t.strftime("%H%M%S") + ".jpg")).write_bytes(b"")
            ts += every

    def week(self):
        """Recording begins Monday evening. Tue 4 drinks, Wed 2, Thu none (the
        camera saw other things), Fri 4, Sat nothing recorded at all, Sun 6."""
        self.event(at(0, 20))
        self.drink(at(0, 21), 20)
        for day, hours in ((1, (7, 9, 13, 19)), (2, (8, 19)), (4, (7, 8, 18, 19)),
                           (6, (6, 7, 8, 18, 19, 19.5))):
            for hour in hours:
                self.drink(at(day, int(hour), int(hour % 1 * 60)), 30 if day != 6 else 60)
        self.event(at(3, 12), "other")
        self.event(at(1, 10), "sniffing")           # two visits without a drink
        self.event(at(4, 12), "sniffing")
        self.event(at(4, 7, 1), "sniffing")         # part of the 07:00 visit, which drank

    def build(self, monday=MONDAY, now=None):
        return reports.build(self.conn, self.data, monday, at(8, 12) if now is None else now)


@pytest.fixture
def home(tmp_path):
    h = Home(tmp_path / "data")
    yield h
    h.conn.close()


# --- weeks -------------------------------------------------------------------

def test_week_names():
    assert reports.week_id(MONDAY) == "2026-W50"
    assert reports.parse_week("2026-W50") == MONDAY
    assert reports.week_monday(date(2026, 12, 13)) == MONDAY
    assert reports.week_monday(date(2026, 12, 14)) == date(2026, 12, 14)
    assert reports.parse_week("2027-W01") == date(2027, 1, 4)
    assert reports.week_id(date(2026, 12, 28)) == "2026-W53"       # ISO years have 52 or 53 weeks
    for bad in ("", "2026-W54", "2026-W00", "2026-50", "2026-W5", "W50", "1999-W10",
                "2026-W50/../x", "2026-W50 "):
        assert reports.parse_week(bad) is None
    assert reports.period_text(MONDAY, date(2026, 12, 13)) == "7 to 13 December"
    assert reports.period_text(date(2026, 12, 28), date(2027, 1, 3)) == "28 December to 3 January"


def test_weeks_lists_the_weeks_with_data_newest_first(home):
    assert reports.weeks(home.conn, at(8, 12)) == []
    home.week()
    home.drink(at(7, 9), 40)                        # Monday of the next week
    weeks = reports.weeks(home.conn, at(8, 12))
    assert [w["id"] for w in weeks] == ["2026-W51", "2026-W50"]
    assert weeks[0]["in_progress"] and not weeks[1]["in_progress"]
    assert weeks[1]["drinks"] == 17 and weeks[1]["days_recorded"] == 6
    assert weeks[1]["first"] == MONDAY and weeks[1]["last"] == date(2026, 12, 13)
    assert weeks[0]["drinks"] == 1 and weeks[0]["drinking_s"] == 40


# --- one week ----------------------------------------------------------------

def test_days_totals_and_averages_over_full_days_only(home):
    home.week()
    r = home.build()
    assert r["id"] == "2026-W50" and not r["in_progress"] and not r["multi"]
    assert [d["status"] for d in r["days"]] == \
        ["partial", "full", "full", "full", "full", "none", "full"]
    assert r["days"][0]["why"] == "recording began on this day"
    assert r["days"][5]["why"] == "nothing was recorded"
    assert (r["days_recorded"], r["days_full"], r["days_elapsed"]) == (6, 5, 7)
    assert not r["coverage_known"]

    cat, = r["cats"]
    assert cat["name"] == "Polo"
    assert [d["count"] for d in cat["days"]] == [1, 4, 2, 0, 4, 0, 6]
    assert cat["total_count"] == 17
    assert cat["total_s"] == 20 + 10 * 30 + 6 * 60
    assert cat["full_days"] == 5
    assert cat["per_day_count"] == pytest.approx(16 / 5)          # Monday's drink is not in it
    assert cat["per_day_s"] == pytest.approx((300 + 360) / 5)
    assert cat["median_s"] == 30
    assert sum(cat["hours"]) == 17 and cat["hours"][19] == 5 and cat["hours"][7] == 3
    assert cat["busiest"] == {"from": 6, "to": 9, "share": pytest.approx(100 * 7 / 17)}
    assert cat["prev"] is None and cat["change_count"] is None


def test_longest_gap_and_the_wait_before_each_days_first_drink(home):
    home.week()
    cat, = home.build()["cats"]
    gap = cat["longest_gap"]
    # Wed 19:00:30 to Fri 07:00: nothing on Thursday.
    assert gap["from_ts"] == at(2, 19) + 30 and gap["to_ts"] == at(4, 7)
    assert gap["gap_s"] == 36 * 3600 - 30
    by_day = [d["longest_gap_s"] for d in cat["days"]]
    assert by_day[0] is None                        # nothing before the first drink
    assert by_day[1] == pytest.approx(10 * 3600 - 20)
    assert by_day[3] is None and by_day[4] == gap["gap_s"]


def test_the_gap_reaches_back_into_the_week_before(home):
    home.drink(at(-1, 20))                          # Sunday of the week before
    home.drink(at(1, 8))
    cat, = home.build()["cats"]
    assert cat["longest_gap"]["from_ts"] == at(-1, 20) + 30
    assert cat["longest_gap"]["gap_s"] == 36 * 3600 - 30


def test_visits_without_a_drink(home):
    home.week()
    cat, = home.build()["cats"]
    # 17 drinks (Sunday's 19:00 and 19:30 are separate visits) + 3 sniffing
    # events, one of which belongs to a visit that drank.
    assert cat["visits"] == {"visits": 19, "no_drink": 2, "drank": 17,
                             "no_drink_pct": pytest.approx(100 * 2 / 19)}
    assert [d["visits_no_drink"] for d in cat["days"]] == [0, 1, 0, 0, 1, 0, 0]
    assert cat["days"][4]["visits"] == 5


def test_change_against_the_week_before(home):
    for day in range(-8, 7):                        # two drinks a day, then four
        for hour in ((8, 18) if day < 0 else (8, 12, 16, 20)):
            home.drink(at(day, hour), 30 if day < 0 else 45)
    cat, = home.build()["cats"]
    assert cat["prev"]["full_days"] == 7 and cat["prev"]["per_day_count"] == 2
    assert cat["change_count"] == pytest.approx(100.0)
    assert cat["change_s"] == pytest.approx(200.0)
    r = home.build()
    assert r["prev_id"] == "2026-W49" and r["next_id"] is None
    text = reports.summary_text(r)
    assert "Polo: 28 drinks, 4 a day and about 3 min of drinking a day (over 7 full days)." in text
    assert "drinks +100%, drinking time +200%" in text
    assert "The camera recorded on 7 of 7 days." in text
    assert "not a measured amount" in text
    assert reports.report_title(r) == "Polo's week: 7 to 13 December"


def test_what_people_checked_and_corrected(home):
    home.drink(at(1, 8), human="drinking")           # confirmed
    home.drink(at(1, 9))                             # the model's word alone
    home.event(at(1, 10), "sniffing", human="drinking")     # a drink the model missed
    home.event(at(1, 11), "drinking", human="other")        # a mistaken drink
    home.event(at(1, 12), "other", human="other")
    home.event(at(1, 13), judged=False)                      # still waiting
    with home.conn:
        home.conn.execute("UPDATE events SET frames = '[]' WHERE id = ?",
                          (home.event(at(1, 14), judged=False),))   # never judged, frames gone
    checks = home.build()["checks"]
    assert checks == {"events": 7, "judged": 5, "checked": 4, "corrected": 2, "added": 1,
                      "removed": 1, "waiting": 1, "lost": 1, "drinks_checked": 2,
                      "drinks_model_only": 1}


def test_camera_coverage_makes_a_day_partial_or_empty(home):
    home.week()
    home.beats(at(1), at(2, 12))                    # Tue all day, Wed until noon
    home.beats(at(4), at(7))                        # Fri to Sun
    r = home.build()
    days = r["days"]
    assert r["coverage_known"]
    assert days[0]["coverage"] is None              # before the first check-in frame
    assert days[1]["coverage"] == pytest.approx(1.0, abs=0.01)
    assert days[2]["status"] == "partial" and "50%" in days[2]["why"]
    assert days[3]["status"] == "partial" and days[3]["coverage"] == 0    # an event, no check-ins
    assert days[5]["status"] == "full" and days[5]["events"] == 0         # on all day, nothing moved
    cat, = r["cats"]
    assert cat["full_days"] == 4                    # Tue, Fri, Sat, Sun
    assert cat["per_day_count"] == pytest.approx((4 + 4 + 0 + 6) / 4)
    # Wed 19:00 to Fri 07:00 again: 36 hours, of which the camera saw the last 7.
    assert cat["longest_gap"]["camera_off_s"] == pytest.approx(29 * 3600 - 30, abs=700)


def test_a_week_in_progress(home):
    home.week()
    home.drink(at(7, 9))
    home.drink(at(8, 9))
    r = home.build(date(2026, 12, 14), now=at(8, 12))
    assert r["in_progress"] and r["id"] == "2026-W51"
    assert [d["status"] for d in r["days"]] == ["full", "partial"] + ["future"] * 5
    assert r["days"][1]["why"] == "still in progress" and r["days_elapsed"] == 2
    cat, = r["cats"]
    assert cat["full_days"] == 1 and cat["per_day_count"] == 1 and cat["total_count"] == 2
    assert cat["prev"]["full_days"] == 5
    assert r["prev_id"] == "2026-W50"


def test_each_cat_gets_its_own_section_and_unnamed_drinks_one_too(home):
    with home.conn:
        home.conn.execute("INSERT INTO cats(id, name, created_ts) VALUES(2, 'Mochi', 0)")
        home.conn.execute("INSERT INTO cats(id, name, active, created_ts) VALUES(3, 'Gone', 0, 0)")
    home.event(at(-2, 12))
    for day in range(0, 7):
        home.drink(at(day, 8), cat_id=1)
        home.drink(at(day, 9), cat_id=2)
        home.drink(at(day, 10), cat_id=2)
    home.drink(at(3, 15), cat_id=None)
    with home.conn:
        home.conn.execute("UPDATE judgments SET cat_id = NULL WHERE event_id = "
                          "(SELECT MAX(id) FROM events)")
        home.conn.execute("INSERT INTO alerts(kind, cat_id, dedupe_key, title, body, created_ts) "
                          "VALUES('long_gap', 2, 'k', 'Mochi gap', 'b', ?)", (at(2, 9),))
    r = home.build()
    assert r["multi"]
    assert [(c["name"], c["total_count"]) for c in r["cats"]] == \
        [("Polo", 7), ("Mochi", 14), ("Not identified", 1)]
    polo, mochi, unnamed = r["cats"]
    assert polo["per_day_count"] == 1 and mochi["per_day_count"] == 2
    assert polo["visits"]["visits"] == 7 and mochi["visits"]["visits"] == 14
    assert unnamed["visits"]["visits"] == 1
    assert [a["title"] for a in mochi["alerts"]] == ["Mochi gap"] and polo["alerts"] == []
    assert reports.report_title(r) == "The cats' week: 7 to 13 December"
    text = reports.summary_text(r)
    assert "Polo: 7 drinks" in text and "Mochi: 14 drinks" in text and "1 alert this week" in text


def test_alerts_of_the_week_are_listed(home):
    home.week()
    with home.conn:
        for kind, key, when in (("long_gap", "a", at(3, 13)), ("camera_quiet", "b", at(5, 3)),
                                ("test", "c", at(5, 4)), ("weekly_report", "d", at(0, 8)),
                                ("low_intake", "e", at(7, 15))):
            home.conn.execute("INSERT INTO alerts(kind, cat_id, dedupe_key, title, body, "
                              "created_ts) VALUES(?, 1, ?, ?, 'b', ?)", (kind, key, key, when))
    r = home.build()
    assert [a["dedupe_key"] for a in r["cats"][0]["alerts"]] == ["a"]
    assert [a["dedupe_key"] for a in r["system_alerts"]] == ["b"]
    assert r["n_alerts"] == 2


# --- the Monday message --------------------------------------------------------

def run(home, start, end, step=600):
    now = start
    while now <= end:
        alerts.tick(home.worker, now)
        reports.tick(home.worker, now)
        now += step


def weekly(home):
    return home.conn.execute("SELECT * FROM alerts WHERE kind = 'weekly_report' "
                             "ORDER BY created_ts").fetchall()


def test_the_report_is_raised_once_on_monday_morning_and_mailed(home, outbox):
    home.week()
    for key, value in (("notify_email_host", "smtp.example.com"),
                       ("notify_email_from", "polo@example.com"),
                       ("notify_email_to", "owner@example.com, vet@example.com"),
                       ("notify_site_url", "http://pi.test:8000")):
        db.set_setting(home.conn, key, value)
    db.set_setting(home.conn, "alert_gap_hours", "0")
    run(home, at(6, 12), at(7, 7, 50))              # Sunday noon to Monday 07:50
    assert weekly(home) == []
    run(home, at(7, 8), at(15, 7, 50))              # Monday 08:00 through the week after
    row, = [r for r in weekly(home) if r["dedupe_key"] == "weekly_report:2026-W50"]
    assert row["created_ts"] == at(7, 8)
    assert row["title"] == "Polo's week: 7 to 13 December"
    assert "Polo: 17 drinks, 3.2 a day" in row["body"]
    assert row["delivered_ts"] == at(7, 8) and row["channels"] == "email"
    mail, = [m for m in outbox.mails if "week" in m["Subject"]]
    assert mail["Subject"] == "Polo Water: Polo's week: 7 to 13 December"
    assert mail["To"] == "owner@example.com, vet@example.com"
    text = mail.get_content().strip()
    assert "Polo: 17 drinks, 3.2 a day" in text and "not a measured amount" in text
    assert text.endswith("http://pi.test:8000/reports/2026-W50")
    assert alerts.link_path(row) == "/reports/2026-W50"
    assert len(weekly(home)) == 1                   # W51 had no data, so no report for it


def test_tick_is_idle_between_mondays(home):
    home.week()
    reports.tick(home.worker, at(7, 8))
    before = home.conn.total_changes
    state = vars(home.worker)["_reports_state"]
    assert state["next"] == at(14, 8)
    for hours in range(1, 100):
        reports.tick(home.worker, at(7, 8) + hours * 3600)
    assert home.conn.total_changes == before and len(weekly(home)) == 1


def test_a_restarted_worker_does_not_send_it_again(home):
    home.week()
    reports.tick(home.worker, at(7, 8))
    fresh = types.SimpleNamespace(conn=home.conn, data_dir=home.data)
    reports.tick(fresh, at(7, 9))
    assert len(weekly(home)) == 1


def test_the_report_waits_for_the_weeks_last_events_to_be_judged(home):
    home.week()
    late = home.event(at(6, 23), judged=False)
    run(home, at(7, 8), at(7, 11))
    assert weekly(home) == []
    with home.conn:
        home.conn.execute("INSERT INTO judgments(event_id, run, model, prompt_id, thinking, "
                          "label, created_ts) VALUES(?, 'production', 'm', 'p', 0, 'other', 0)",
                          (late,))
    run(home, at(7, 11, 10), at(7, 12))
    assert weekly(home)[0]["created_ts"] == at(7, 11, 10)


def test_the_report_does_not_wait_for_ever(home):
    home.week()
    home.event(at(6, 23), judged=False)
    run(home, at(7, 8), at(7, 19, 50))
    assert weekly(home) == []
    run(home, at(7, 20), at(7, 21))
    assert len(weekly(home)) == 1


def test_a_worker_that_was_down_on_monday_sends_it_late_but_not_a_week_late(home):
    home.week()
    reports.tick(home.worker, at(9, 15))            # Wednesday afternoon
    assert len(weekly(home)) == 1
    other = Home(home.data.parent / "other")
    try:
        other.week()
        reports.tick(other.worker, at(11, 15))      # Friday: too late to be news
        assert weekly(other) == []
    finally:
        other.conn.close()


def test_no_report_when_switched_off_or_when_nothing_was_recorded(home):
    reports.tick(home.worker, at(7, 8))             # an empty database
    assert weekly(home) == []
    home2 = Home(home.data.parent / "two")
    try:
        home2.week()
        db.set_setting(home2.conn, "alert_weekly_report", "0")
        run(home2, at(7, 8), at(7, 10))
        assert weekly(home2) == []
        db.set_setting(home2.conn, "alert_weekly_report", "1")   # switched on later that day
        run(home2, at(7, 10, 10), at(7, 11))
        assert len(weekly(home2)) == 1
    finally:
        home2.conn.close()


# --- the pages ---------------------------------------------------------------

@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    monkeypatch.setattr(auth, "_dummy", None)
    home = Home(tmp_path / "site")
    app = create_app(db_path=home.data / "polo.db", data_dir=home.data,
                     ollama_url="http://127.0.0.1:9")
    auth.create_user(home.conn, "jade", "correct horse battery", is_admin=False)
    client = TestClient(app, follow_redirects=False)
    token = re.search(r'name="csrf_token" value="([^"]+)"', client.get("/login").text).group(1)
    assert client.post("/login", data={"username": "jade", "password": "correct horse battery",
                                       "csrf_token": token}).status_code == 303
    home.client, home.app = client, app
    # The pages use the real clock: make "now" the Tuesday after the week.
    monkeypatch.setattr(time, "time", lambda: at(8, 12))
    yield home
    home.conn.close()
    app.state.pool.close()


def test_reports_list_page(site):
    page = site.client.get("/reports")
    assert page.status_code == 200 and "No reports yet" in page.text
    site.week()
    site.drink(at(7, 9))
    page = site.client.get("/reports").text
    assert page.index('href="/reports/2026-W51"') < page.index('href="/reports/2026-W50"')
    assert "7 to 13 December 2026" in page and "17 drinks" in page
    assert "In progress" in page and "Latest full week" in page


def test_report_page_shows_the_week_and_is_honest_about_it(site):
    site.week()
    with site.conn:
        site.conn.execute("INSERT INTO alerts(kind, cat_id, dedupe_key, title, body, created_ts) "
                          "VALUES('long_gap', 1, 'k', 'Polo has not had a <drink>', 'b', ?)",
                          (at(3, 13),))
    reply = site.client.get("/reports/2026-W50")
    assert reply.status_code == 200
    html = reply.text
    assert "Polo: 7 to 13 December 2026" in html and "2026-W50" in html
    assert "<dd>3.2<small>average of 5 full days" in html
    assert "no earlier week to compare with" in html
    assert "<dd>17 drinks<small>" in html
    assert "<dd>35 h 59 min<small>between two drinks: Wed 9 Dec, 19:00 to Fri 11 Dec, 07:00" in html
    assert "Thu 10 Dec, 13:00</span><b>Polo has not had a &lt;drink&gt;</b>" in html
    assert "Days recorded: 6 of 7" in html and "Sat 12: nothing was recorded" in html
    assert "no longer kept" in html
    assert "It has not been checked against a stopwatch" in html
    assert "not an amount of water" in html
    assert "Print or save as PDF" in html and "reports.css" in html and "reports.js" in html
    assert "<script>" not in html and "onclick" not in html           # the CSP allows neither
    assert 'href="/reports/2026-W49"' not in html
    # Seven day columns in each of the two daily charts, 24 in the hourly one.
    assert html.count('<div class="rbar is-') == 7 + 7 + 24
    assert html.count("<em>no data</em>") == 2
    assert 'title="Sunday: 6 drinks"' in html


def test_report_page_with_a_week_before_draws_the_reference_line(site):
    for day in range(-8, 7):
        for hour in ((8, 18) if day < 0 else (8, 12, 16, 20)):
            site.drink(at(day, hour))
    html = site.client.get("/reports/2026-W50").text
    assert html.count('class="rbars-ref"') == 2
    assert "Week before: 2 a day on average" in html
    assert "100% more than the week before" in html
    assert 'href="/reports/2026-W49"' in html


def test_report_addresses_that_do_not_exist(site):
    site.week()
    for path in ("/reports/2026-W49", "/reports/2026-W54", "/reports/nonsense",
                 "/reports/2031-W01"):
        assert site.client.get(path, headers={"accept": "text/html"}).status_code == 404
    assert "Nothing was recorded in that week" in \
        site.client.get("/reports/2026-W49", headers={"accept": "text/html"}).text


def test_report_pages_need_a_sign_in_and_write_nothing(site):
    site.week()
    anonymous = TestClient(site.app, follow_redirects=False)
    assert anonymous.get("/reports").status_code in (303, 401)
    assert anonymous.get("/reports/2026-W50").status_code in (303, 401)
    snapshot = lambda: [tuple(r) for r in site.conn.execute(
        "SELECT name, (SELECT COUNT(*) FROM pragma_table_info(name)) FROM sqlite_master")] + \
        [site.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
         for t in ("alerts", "settings", "status", "sessions")]
    before = snapshot()
    site.client.get("/reports")
    site.client.get("/reports/2026-W50")
    assert snapshot() == before
