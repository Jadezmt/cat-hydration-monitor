"""Tests for polo.alerts (the rules, exactly-once recording, delivery by email
with retries and quiet hours) and for the /alerts pages.

Nothing is sent anywhere: the SMTP connection of polo.notify is replaced by
a fake mailbox."""

import json
import logging
import re
import types
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from polo import alerts, auth, db, notify
from polo.web.app import create_app

PASSWORD = "hunter2-app-password"
TODAY = datetime(2026, 12, 16)          # a Wednesday


def at(hour, minute=0, day=0) -> float:
    """Local time on TODAY + `day` days, as epoch seconds."""
    return (TODAY + timedelta(days=day, hours=hour, minutes=minute)).timestamp()


class Mailbox:
    """Stands in for the mail server: keeps what was mailed; `fail` makes it
    refuse the connection."""

    def __init__(self):
        self.mails = []
        self.logins = []
        self.fail = None
        self.calls = 0

    def __call__(self, host, port):          # used as notify._smtp
        self.calls += 1
        if self.fail:
            raise self.fail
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
        self.logins.append((user, password))

    def send_message(self, msg, from_addr=None, to_addrs=None):
        self.mails.append(msg)
        return {}

    @property
    def texts(self):
        return [m.get_content().strip() for m in self.mails]


@pytest.fixture(autouse=True)
def outbox(monkeypatch):
    box = Mailbox()
    monkeypatch.setattr(notify, "_smtp", box)
    return box


class Home:
    """A data folder and its database, with helpers to put history into it."""

    def __init__(self, tmp_path):
        self.data = tmp_path / "data"
        self.data.mkdir()
        self.conn = db.connect(self.data / "polo.db")
        self.worker = types.SimpleNamespace(conn=self.conn, data_dir=self.data)
        self.n = 0

    def event(self, ts, judged=True, label="other", device_id=1, frames=True) -> int:
        self.n += 1
        with self.conn:
            event_id = self.conn.execute(
                "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, "
                "frames, ingested_at, device_id) VALUES(?,?,?,?,?,?,?,?,?)",
                (f"events/x/{self.n}", "", "", ts, ts + 10, 1,
                 json.dumps([{"file": "f_0000.jpg", "t": 0.0}] if frames else []), ts,
                 device_id)).lastrowid
            if judged:
                self.conn.execute(
                    "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, "
                    "created_ts, cat_id) VALUES(?,?,?,?,?,?,?,?)",
                    (event_id, "production", "m", "p", 0, label, ts + 20,
                     1 if label in ("drinking", "sniffing") else None))
        return event_id

    def drink(self, ts, seconds=30.0, cat_id=1, device_id=1) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO sessions(started_at, ended_at, start_ts, end_ts, duration_s, "
                "n_events, cat_id, device_id) VALUES('', '', ?, ?, ?, 1, ?, ?)",
                (ts, ts + seconds, seconds, cat_id, device_id))

    def usual_week(self, hours=(7, 8, 9, 10, 11, 12), cat_id=1) -> None:
        """Eight earlier days of recording with a drink at each of `hours`."""
        for day in range(-8, 0):
            if cat_id == 1:
                self.event(at(6, day=day))
            for hour in hours:
                self.drink(at(hour, day=day), cat_id=cat_id)

    def beats(self, start, end, every=600) -> None:
        """Heartbeat frames from `start` to `end` (epoch seconds)."""
        ts = start
        while ts <= end:
            t = datetime.fromtimestamp(ts)
            folder = self.data / "heartbeat" / t.strftime("%Y-%m-%d")
            folder.mkdir(parents=True, exist_ok=True)
            (folder / (t.strftime("%H%M%S") + ".jpg")).write_bytes(b"")
            ts += every

    def set(self, **settings) -> None:
        for key, value in settings.items():
            db.set_setting(self.conn, key, str(value))

    def email(self) -> None:
        self.set(notify_email_host="smtp.example.com", notify_email_user="polo@example.com",
                 notify_email_password=PASSWORD, notify_email_to="owner@example.com",
                 notify_site_url="http://pi.test:8000")

    def tick(self, now) -> None:
        alerts.tick(self.worker, now)

    def run(self, start, end, step=300) -> None:
        """Ticks like the worker would, every `step` seconds from start to end."""
        now = start
        while now <= end:
            self.tick(now)
            now += step

    def rows(self, kind=None):
        return self.conn.execute(
            "SELECT * FROM alerts WHERE (:k IS NULL OR kind = :k) ORDER BY created_ts, id",
            {"k": kind}).fetchall()

    def keys(self, kind=None):
        return [r["dedupe_key"] for r in self.rows(kind)]


@pytest.fixture
def home(tmp_path):
    h = Home(tmp_path)
    yield h
    h.conn.close()


# --- low intake --------------------------------------------------------------

def test_low_intake_is_raised_once_after_it_has_held(home):
    home.usual_week()
    home.event(at(8))
    home.drink(at(8), 20)
    home.tick(at(13))
    assert home.rows() == []                       # low, but only just noticed
    home.run(at(13, 5), at(18))
    row, = home.rows()
    assert row["kind"] == "low_intake" and row["dedupe_key"] == "low_intake:cat1:2026-12-16"
    assert row["cat_id"] == 1
    assert row["title"] == "Polo is drinking much less than usual today"
    assert "1 drink and 20 s" in row["body"] and "usually about 6 drinks" in row["body"]
    assert row["created_ts"] == at(13, 45)
    assert row["seen_ts"] is None and row["delivered_ts"] is None


def test_low_intake_needs_a_baseline_and_a_day_old_enough(home):
    for day in (-2, -1):                           # two usable days: no "usual" yet
        home.event(at(6, day=day))
        for hour in (7, 8, 9, 10):
            home.drink(at(hour, day=day))
    home.event(at(6, day=-3))
    home.drink(at(8), 5)
    home.run(at(9), at(20))
    assert home.rows() == []


def test_a_slow_morning_is_not_an_alert(home):
    home.usual_week(hours=(9, 12, 15, 18, 20))     # usually one drink by 10:00
    home.run(at(7), at(11, 55))
    assert home.rows() == []
    home.run(at(12), at(13, 55))                   # by 13:00 it is two: now it counts
    assert home.keys() == ["low_intake:cat1:2026-12-16"]


def test_low_intake_is_dropped_when_the_cat_catches_up(home):
    home.usual_week()
    home.drink(at(7), 20)
    home.run(at(13), at(13, 30))
    for minute in (31, 32, 33):
        home.drink(at(13, minute))
    home.run(at(13, 35), at(18))
    assert home.rows() == []


def test_low_intake_waits_for_the_camera_and_the_model(home):
    home.usual_week()
    home.drink(at(7), 20)
    waiting = home.event(at(9), judged=False)
    home.run(at(13), at(15))
    assert home.rows() == []                       # an event is still to be judged
    with home.conn:
        home.conn.execute("INSERT INTO judgments(event_id, run, model, prompt_id, thinking, "
                          "label, created_ts) VALUES(?, 'production', 'm', 'p', 0, 'other', ?)",
                          (waiting, at(15)))
    home.run(at(15, 5), at(15, 30))
    assert home.keys() == ["low_intake:cat1:2026-12-16"]


def test_an_event_the_model_gave_up_on_does_not_silence_the_day(home):
    home.usual_week()
    home.drink(at(7), 20)
    stuck = home.event(at(9), judged=False)
    with home.conn:
        for i in range(3):
            home.conn.execute(
                "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, error, "
                "created_ts) VALUES(?, 'production', 'm', 'p', 0, 'bad answer', ?)",
                (stuck, at(9, i + 1)))
    home.run(at(13), at(14))
    assert home.keys() == ["low_intake:cat1:2026-12-16"]


def test_a_day_the_camera_mostly_missed_is_not_called_low(home):
    home.usual_week()
    home.drink(at(2), 20)
    home.beats(at(0, day=-1), at(3))               # ...then nothing until 12:00
    home.beats(at(12), at(18))
    home.run(at(13), at(18))
    assert home.rows() == []


def test_low_intake_with_the_camera_on_all_day(home):
    home.usual_week()
    home.drink(at(2), 20)
    home.beats(at(0, day=-1), at(18))
    home.run(at(13), at(14))
    assert home.keys() == ["low_intake:cat1:2026-12-16"]


def test_with_two_cats_unnamed_drinks_count_in_each_cats_favour(home):
    with home.conn:
        home.conn.execute("INSERT INTO cats(id, name, created_ts) VALUES(2, 'Mochi', 0)")
    home.usual_week(cat_id=1)
    home.usual_week(cat_id=2)
    for hour in (8, 9, 10, 11):
        home.drink(at(hour), cat_id=2)             # Mochi is fine
    home.drink(at(7), cat_id=1)                    # Polo: one drink, usually six by now
    for hour in (8, 9, 10):
        home.drink(at(hour, 30), cat_id=None)      # and three drinks nobody could name
    home.run(at(13), at(14))
    assert home.rows() == []                       # they may be Polo's
    with home.conn:
        home.conn.execute("DELETE FROM sessions WHERE cat_id IS NULL")
    home.run(at(14, 5), at(15, 30))
    row, = home.rows()
    assert row["dedupe_key"] == "low_intake:cat1:2026-12-16" and row["cat_id"] == 1
    assert row["title"].startswith("Polo ")


# --- long gap ----------------------------------------------------------------

def test_long_gap_is_raised_at_one_two_and_three_times_the_limit_then_stops(home):
    home.set(notify_quiet_hours="")
    home.event(at(6, day=-5))
    home.drink(at(12, day=-1), 30)                 # ended 12:00:30 yesterday
    home.run(at(0), at(23, 55, day=4))
    rows = home.rows("long_gap")
    end = int(at(12, day=-1) + 30)
    assert [r["dedupe_key"] for r in rows] == [f"long_gap:cat1:{end}:x{n}" for n in (1, 2, 3)]
    assert [datetime.fromtimestamp(r["created_ts"]).strftime("%d %H:%M") for r in rows] == \
        ["16 06:05", "17 00:05", "17 18:05"]
    assert rows[0]["title"] == "Polo has not had a drink for 18 hours"
    assert "ended on Tue 15 Dec at 12:00" in rows[0]["body"]
    assert rows[1]["title"] == "Polo has still not had a drink: 36 hours now"
    assert "last warning" in rows[2]["body"]
    assert [alerts.is_urgent(r) for r in rows] == [False, True, True]


def test_a_new_drink_starts_a_new_gap(home):
    home.set(notify_quiet_hours="")
    home.event(at(6, day=-5))
    home.drink(at(12, day=-1))
    home.run(at(5), at(8))
    home.drink(at(8, 2))
    home.run(at(8, 5), at(12, day=1))
    assert len(home.rows("long_gap")) == 2
    assert len(set(home.keys("long_gap"))) == 2


def test_gap_alerts_wait_for_the_morning_unless_urgent(home):
    home.event(at(6, day=-5))
    home.drink(at(8, day=-1))                      # 18 h are up at 02:00
    home.run(at(0), at(6, 55))
    assert home.rows() == []
    home.run(at(7), at(8))
    row, = home.rows()
    assert row["created_ts"] == at(7) and row["title"].endswith("for 22 hours")
    # Twice the limit would be up at 20:00, which is not night. Move the limit
    # so that it falls in the night instead.
    home.set(alert_gap_hours=20)                   # twice that is up at midnight
    home.run(at(8, 5), at(5, day=1))
    urgent = home.rows()[-1]
    assert len(home.rows()) == 2 and alerts.is_urgent(urgent)
    assert urgent["created_ts"] == at(0, 5, day=1)


def test_urgent_gap_also_waits_when_the_owner_wants_no_exceptions(home):
    home.set(notify_quiet_urgent="0", alert_gap_hours=20)
    home.event(at(6, day=-5))
    home.drink(at(8, day=-1))
    home.run(at(22), at(6, 55, day=1))             # 40 h are up at 00:00
    assert home.rows() == []
    home.tick(at(7, day=1))
    assert [alerts.gap_level(k) for k in home.keys()] == [2]


def test_a_gap_that_is_only_the_night_is_not_news(home):
    home.set(alert_gap_hours=8)
    home.event(at(6, day=-5))
    home.drink(at(22, 30, day=-1))
    home.run(at(0), at(12, 55))                    # awake since 07:00: under six hours
    assert home.rows() == []
    home.run(at(13), at(14))
    assert len(home.rows("long_gap")) == 1


def test_gap_off_and_no_drink_ever(home):
    home.event(at(6, day=-5))
    home.run(at(8), at(20))                        # no drink ever recorded: nothing to measure
    assert home.rows() == []
    home.drink(at(8, day=-3))
    home.set(alert_gap_hours=0)
    home.run(at(8), at(20))
    assert home.rows() == []


def test_time_the_camera_was_off_does_not_count_towards_a_gap(home):
    home.set(notify_quiet_hours="")
    home.event(at(6, day=-5))
    home.drink(at(12, day=-1))
    home.beats(at(0, day=-1), at(14, day=-1))      # off from 14:00 to 08:00
    home.beats(at(8), at(3, day=1))
    home.run(at(9), at(3, day=1))
    row, = home.rows()
    # 2 h were watched yesterday, so 16 more are needed from 08:00.
    assert row["created_ts"] == at(0, 5, day=1)
    assert row["title"].endswith("for 36 hours")
    assert "camera was off for about 18 h" in row["body"]


def test_no_drinking_alerts_while_a_camera_is_out(home):
    home.set(notify_quiet_hours="", alert_camera_quiet_min=0)
    home.usual_week()
    home.beats(at(0, day=-2), at(9))               # then silence
    home.run(at(10), at(20))
    assert home.rows() == []


def test_a_day_without_any_drink_is_reported_as_a_gap_not_also_as_low(home):
    home.usual_week()                              # last drink 12:00 yesterday
    home.run(at(5), at(21, 55))
    assert [r["kind"] for r in home.rows()] == ["long_gap"]
    assert home.rows()[0]["created_ts"] == at(7)


def test_the_first_gap_warning_waits_after_a_low_one(home):
    home.usual_week(hours=(9, 12, 15, 18, 20))     # last drink 20:00 yesterday
    home.run(at(7), at(21, 55))
    low, gap = home.rows()
    assert (low["kind"], gap["kind"]) == ("low_intake", "long_gap")
    assert low["created_ts"] == at(12, 50)         # 18 h without a drink are up at 14:00,
    assert gap["created_ts"] == at(18, 50)         # but that message waits six hours
    assert gap["title"].endswith("for 22 hours")


def test_with_two_cats_an_unnamed_drink_ends_every_cats_gap(home):
    home.set(notify_quiet_hours="")
    with home.conn:
        home.conn.execute("INSERT INTO cats(id, name, created_ts) VALUES(2, 'Mochi', 0)")
    home.event(at(6, day=-5))
    home.drink(at(8, day=-1), cat_id=1)
    home.drink(at(9, day=-1), cat_id=2)
    home.drink(at(20, day=-1), cat_id=None)        # one of them drank in the evening
    home.run(at(0), at(13, 55))
    assert home.rows() == []
    home.run(at(14), at(14, 10))
    assert sorted(r["cat_id"] for r in home.rows("long_gap")) == [1, 2]
    assert all("ended on Tue 15 Dec at 20:00" in r["body"] for r in home.rows())


# --- camera quiet ------------------------------------------------------------

def test_camera_quiet_once_per_outage(home):
    home.beats(at(0), at(9))
    home.run(at(8), at(9, 40))
    assert home.rows() == []
    home.run(at(9, 45), at(12))
    row, = home.rows()
    assert row["dedupe_key"] == f"camera_quiet:dev1:{int(at(9))}" and row["device_id"] == 1
    assert row["title"] == "Pi camera has gone quiet"
    assert "last checked in at 09:00" in row["body"] and row["created_ts"] == at(9, 50)
    home.beats(at(12, 10), at(14))                 # back, then out again
    home.run(at(12, 10), at(17))
    assert home.keys() == [f"camera_quiet:dev1:{int(at(9))}", f"camera_quiet:dev1:{int(at(14))}"]


def test_camera_rule_gives_a_restarted_worker_time(home):
    home.beats(at(0), at(9))
    home.tick(at(12))                              # the worker has only just started
    assert home.rows() == []
    home.tick(at(12, 16))
    assert len(home.rows()) == 1


def test_camera_rule_off_no_heartbeats_and_disabled_cameras(home):
    home.run(at(8), at(12))                        # no heartbeat folder at all
    assert home.rows() == []
    home.beats(at(0), at(9))
    home.set(alert_camera_quiet_min=0)
    home.run(at(12, 5), at(14))
    assert home.rows() == []
    home.set(alert_camera_quiet_min=45)
    with home.conn:
        home.conn.execute("UPDATE devices SET enabled = 0 WHERE id = 1")
    home.run(at(14, 5), at(16))
    assert home.rows() == []


def test_a_remote_camera_is_judged_by_when_it_last_called(home):
    with home.conn:
        home.conn.execute(
            "INSERT INTO devices(id, name, bowl, kind, created_ts, last_seen_ts) "
            "VALUES(2, 'Kitchen cam', 'Kitchen', 'remote', 0, ?)", (at(9),))
        home.conn.execute(
            "INSERT INTO devices(id, name, kind, created_ts) VALUES(3, 'New cam', 'remote', 0)")
    home.run(at(9), at(11))
    row, = home.rows()
    assert row["dedupe_key"] == f"camera_quiet:dev2:{int(at(9))}"
    assert row["title"] == "Kitchen cam has gone quiet" and "Kitchen cam (Kitchen)" in row["body"]


# --- judging stopped ---------------------------------------------------------

def status(home, key, value, updated=None):
    with home.conn:
        home.conn.execute("INSERT OR REPLACE INTO status(key, value, updated_ts) VALUES(?,?,?)",
                          (key, str(value), updated or 0))


def test_judging_stopped_once_per_outage_and_only_with_events_waiting(home):
    last_ok = datetime.fromtimestamp(at(9)).astimezone().isoformat(timespec="seconds")
    status(home, "ollama_last_ok", last_ok)
    status(home, "ollama_last_error", "ConnectError: no route to host", at(9, 1))
    status(home, "queue_pending", 0)
    home.run(at(9), at(12))
    assert home.rows() == []                       # nothing is waiting: nobody is missing out
    status(home, "queue_pending", 4)
    home.run(at(12, 5), at(15))
    row, = home.rows()
    assert row["dedupe_key"] == f"judging_stopped:{int(at(9))}"
    assert "4 events are waiting" in row["body"] and "no route to host" in row["body"]
    assert "since 09:00" in row["body"]
    status(home, "ollama_last_error", "")
    home.run(at(15, 5), at(16))
    assert len(home.rows()) == 1


def test_a_judging_outage_that_lasts_is_reported_again_once_a_day(home):
    last_ok = datetime.fromtimestamp(at(9)).astimezone().isoformat(timespec="seconds")
    first = f"judging_stopped:{int(at(9))}"
    status(home, "ollama_last_ok", last_ok)
    status(home, "ollama_last_error", "ConnectTimeout: timed out", at(9, 1))
    status(home, "queue_pending", 3)
    home.run(at(9), at(9, 55, day=1))
    assert home.keys() == [first]                  # a day from the first message: only that one
    home.run(at(10), at(9, 55, day=2))
    assert home.keys() == [first, first + ":d1"]
    again = home.rows()[-1]
    assert again["title"] == "New events are still not being judged"
    assert "3 events are waiting" in again["body"] and "once a day" in again["body"]
    assert "once a day" not in home.rows()[0]["body"]
    assert not alerts.is_urgent(again)             # it waits for the morning like the first
    # A worker that was itself away for days says what day it is, once.
    home.tick(at(12, day=5))
    assert home.keys() == [first, first + ":d1", first + ":d5"]
    # The PC is back: nothing more, and the next outage starts from its own first message.
    status(home, "ollama_last_error", "")
    home.run(at(12, 5, day=5), at(12, day=7))
    assert len(home.rows()) == 3


def test_judging_rule_needs_a_long_outage_and_can_be_switched_off(home):
    status(home, "ollama_last_error", "boom", at(11, 30))
    status(home, "queue_pending", 2)
    home.run(at(11, 30), at(12, 25))
    assert home.rows() == []                       # under an hour
    home.set(alert_judge_stopped_min=0)
    home.run(at(12, 30), at(15))
    assert home.rows() == []
    home.set(alert_judge_stopped_min=60)
    home.tick(at(15, 5))
    assert home.keys() == [f"judging_stopped:{int(at(11, 30))}"]


# --- the tick: cheap, and silent when nothing is new --------------------------

class Counting:
    """A connection that counts the statements run on it."""

    def __init__(self, conn):
        self._conn = conn
        self.statements = 0

    def execute(self, *args):
        self.statements += 1
        return self._conn.execute(*args)

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def __enter__(self):
        return self._conn.__enter__()

    def __exit__(self, *exc):
        return self._conn.__exit__(*exc)


def test_tick_returns_at_once_between_checks(home):
    home.email()
    counting = Counting(home.conn)
    worker = types.SimpleNamespace(conn=counting, data_dir=home.data)
    alerts.tick(worker, at(10))
    assert counting.statements > 0
    counting.statements = 0
    for seconds in range(10, 60, 10):              # the worker's passes
        alerts.tick(worker, at(10) + seconds)
    assert counting.statements == 0
    alerts.tick(worker, at(10, 1))                 # a delivery check: reads only
    assert 0 < counting.statements <= 3
    counting.statements = 0
    alerts.tick(worker, at(10, 5))
    assert counting.statements > 3                 # the rules again


def test_a_lasting_condition_writes_once(home):
    home.email()
    home.beats(at(0), at(9))
    home.run(at(9, 30), at(10, 30))
    assert len(home.rows()) == 1
    before = home.conn.total_changes
    home.run(at(10, 35), at(21, 55), step=10 * 60)
    assert home.conn.total_changes == before
    assert len(home.rows()) == 1


def test_old_alerts_and_tests_are_pruned(home):
    now = at(12)
    with home.conn:
        for key, kind, age in (("old", "long_gap", 401), ("kept", "long_gap", 399),
                               ("old-test", "test", 31), ("new-test", "test", 2)):
            home.conn.execute("INSERT INTO alerts(kind, dedupe_key, title, body, created_ts) "
                              "VALUES(?, ?, 't', 'b', ?)", (kind, key, now - age * 86400))
    assert alerts.prune(home.conn, now) == 2
    assert home.keys() == ["kept", "new-test"]
    before = home.conn.total_changes
    assert alerts.prune(home.conn, now) == 0 and home.conn.total_changes == before


# --- delivery ----------------------------------------------------------------

def camera_alert(home, hour=9):
    """Heartbeats that stop at `hour`; the camera alert follows 50 minutes later."""
    home.beats(at(0), at(hour))


def test_a_new_alert_is_mailed_at_once_with_its_link(home, outbox):
    home.email()
    camera_alert(home)
    home.run(at(9, 30), at(10))
    row, = home.rows()
    assert row["delivered_ts"] == at(9, 50) and row["channels"] == "email"
    assert row["error"] is None
    mail, = outbox.mails
    assert mail["Subject"] == "Polo Water: Pi camera has gone quiet"
    assert mail["To"] == "owner@example.com" and mail["From"] == "polo@example.com"
    assert outbox.logins == [("polo@example.com", PASSWORD)]
    text, = outbox.texts
    assert text.startswith("Pi camera has gone quiet\n\n")
    assert text.endswith("http://pi.test:8000/system") and "Raised" not in text
    home.run(at(10, 5), at(14))
    assert outbox.calls == 1                       # and never again


def test_without_email_alerts_stay_on_the_site(home, outbox):
    camera_alert(home)
    home.run(at(9, 30), at(12))
    row, = home.rows()
    assert row["delivered_ts"] is None and row["channels"] == "" and row["error"] is None
    assert outbox.calls == 0
    assert alerts.delivery(row, notify.load(home.conn), at(12))["state"] == "site"
    # Setting email up later does not send what was raised before.
    home.email()
    home.set(notify_since_ts=at(12, 30))
    home.run(at(12, 30), at(14))
    assert outbox.calls == 0
    assert alerts.delivery(home.rows()[0], notify.load(home.conn), at(14))["state"] == "site"


def test_a_failed_delivery_is_recorded_and_retried_with_growing_delays(home, outbox, caplog):
    home.email()
    camera_alert(home)
    outbox.fail = ConnectionRefusedError(f"refused, password was {PASSWORD}")
    with caplog.at_level(logging.INFO, logger="polo"):
        home.run(at(9, 30), at(9, 50), step=10)
        row, = home.rows()
        assert row["delivered_ts"] is None and row["channels"] == ""
        assert row["error"] == \
            "could not reach the mail server smtp.example.com:587 (ConnectionRefusedError)"
        assert outbox.calls == 1
        state = alerts.delivery(row, notify.load(home.conn), at(9, 50))
        assert state["state"] == "trying" and state["error"] == row["error"]
        tries = []
        now = at(9, 50)
        while now <= at(18):
            before = outbox.calls
            home.tick(now)
            if outbox.calls > before:
                tries.append(round((now - at(9, 50)) / 60))
            now += 10
    # 1, 5, 15, 60 minutes after each failure, then every 3 hours.
    assert tries == [1, 6, 21, 81, 261, 441]
    assert PASSWORD not in caplog.text and "could not mail an alert" in caplog.text
    assert len(home.rows()) == 1 and home.rows()[0]["error"] == row["error"]

    outbox.fail = None
    changes = home.conn.total_changes
    home.run(at(18), at(21, 30), step=60)
    row, = home.rows()
    assert row["channels"] == "email" and row["error"] is None
    assert row["delivered_ts"] == at(20, 11)
    assert home.conn.total_changes == changes + 1
    assert "Raised Wed 16 Dec, 09:50." in outbox.texts[0]


def test_failed_retries_do_not_write_the_same_error_again(home, outbox):
    home.email()
    camera_alert(home)
    outbox.fail = TimeoutError()
    home.run(at(9, 30), at(10), step=10)
    before = home.conn.total_changes
    home.run(at(10), at(16), step=30)
    assert outbox.calls > 3 and home.conn.total_changes == before
    assert home.rows()[0]["error"] == "the mail server smtp.example.com:587 did not answer in time"


def test_delivery_is_given_up_after_two_days_and_the_error_stays(home, outbox):
    home.email()
    camera_alert(home)
    outbox.fail = ConnectionRefusedError()
    home.run(at(9, 30), at(10, day=2), step=60)
    calls = outbox.calls
    outbox.fail = None
    home.run(at(10, day=2), at(20, day=2), step=60)
    row = home.rows()[0]
    assert outbox.calls == calls and row["delivered_ts"] is None and row["error"]
    state = alerts.delivery(row, notify.load(home.conn), at(20, day=2))
    assert state["state"] == "failed" and "could not reach the mail server" in state["error"]


def test_a_dead_mail_server_is_asked_once_per_pass_whatever_waits(home, outbox):
    home.email()
    with home.conn:
        for i in range(5):
            home.conn.execute("INSERT INTO alerts(kind, dedupe_key, title, body, created_ts) "
                              "VALUES('camera_quiet', ?, 't', 'b', ?)", (f"k{i}", at(10) + i))
    outbox.fail = ConnectionRefusedError()
    state = alerts.state_of(home.worker, at(10, 1))
    assert alerts.deliver(home.conn, at(10, 1), state) == 0
    assert outbox.calls == 1
    assert all(r["error"] for r in home.rows())    # each row says why it has not gone out
    outbox.fail = None
    assert alerts.deliver(home.conn, at(10, 1, ) + 30, state) == 0      # too soon to ask again
    assert alerts.deliver(home.conn, at(10, 2), state) == 5
    assert all(r["channels"] == "email" and r["error"] is None for r in home.rows())


def test_quiet_hours_hold_an_alert_until_the_morning(home, outbox):
    home.email()
    home.beats(at(0, day=-1), at(1))               # the camera stops at 01:00
    home.run(at(0), at(6, 59), step=60)
    row, = home.rows()
    assert row["created_ts"] == at(1, 50) and row["delivered_ts"] is None
    assert outbox.calls == 0
    held = alerts.delivery(row, notify.load(home.conn), at(3))
    assert held == {"state": "held", "text": "Held for quiet hours, goes out at 07:00",
                    "error": ""}
    home.run(at(7), at(7, 5), step=60)
    row, = home.rows()
    assert row["delivered_ts"] == at(7) and outbox.calls == 1
    assert "Raised Wed 16 Dec, 01:50." in outbox.texts[0]
    sent = alerts.delivery(row, notify.load(home.conn), at(8))
    assert sent == {"state": "sent", "text": "Sent by email · 07:00", "error": ""}


def test_an_urgent_alert_goes_out_in_quiet_hours(home, outbox):
    home.email()
    home.set(alert_gap_hours=20)
    home.event(at(6, day=-5))
    home.drink(at(8, day=-2))                      # 40 h are up at 00:00 today
    home.run(at(22, day=-1), at(1), step=60)
    row = home.rows()[-1]
    assert alerts.is_urgent(row) and row["delivered_ts"] == row["created_ts"]
    assert datetime.fromtimestamp(row["created_ts"]).strftime("%H:%M") == "00:05"
    assert "still not had a drink: 40 hours now" in outbox.texts[-1]


def test_send_test_ignores_quiet_hours_and_is_recorded_as_seen(home, outbox):
    assert alerts.send_test(home.conn, at(3)) == (False, "email is not set up")
    assert home.rows() == []
    home.email()
    assert alerts.send_test(home.conn, at(3)) == (True, "")
    row, = home.rows()
    assert row["kind"] == "test" and row["seen_ts"] == at(3) and row["channels"] == "email"
    assert alerts.unseen_count(home.conn) == 0
    outbox.fail = ConnectionRefusedError()
    sent, why = alerts.send_test(home.conn, at(3, 1))
    assert not sent and why.startswith("could not reach the mail server")
    assert home.rows()[-1]["error"] == why and home.rows()[-1]["delivered_ts"] is None
    # A test message is never retried by the worker.
    outbox.fail = None
    home.run(at(8), at(9))
    assert len(outbox.mails) == 1


# --- small pieces ------------------------------------------------------------

def test_watched_seconds_ignores_long_silences():
    beats = [0, 600, 1200, 9000, 9600]
    assert alerts.watched_seconds(beats, 0, 9600) == 1800
    assert alerts.watched_seconds([], 0, 900) == 900
    assert alerts.watched_seconds([], 0, 7200) == 0


def test_awake_seconds():
    night = (22 * 60, 7 * 60)
    assert alerts.awake_seconds(night, at(20, day=-1), at(8)) == 3 * 3600
    assert alerts.awake_seconds(night, at(23, day=-1), at(6)) == 0
    assert alerts.awake_seconds(night, at(8), at(20)) == 12 * 3600
    assert alerts.awake_seconds(night, at(12, day=-2), at(12)) == 2 * 15 * 3600
    assert alerts.awake_seconds(None, at(1), at(2)) == 3600


def test_one_cat_counts_every_drink_two_cats_their_own(home):
    scope, = alerts.cat_scopes(home.conn)
    assert scope == {"id": 1, "name": "Polo", "filter": None, "key": "cat1"}
    with home.conn:
        home.conn.execute("INSERT INTO cats(id, name, created_ts) VALUES(2, 'Mochi', 0)")
        home.conn.execute("INSERT INTO cats(id, name, active, created_ts) VALUES(3, 'Gone', 0, 0)")
    assert [(s["name"], s["filter"]) for s in alerts.cat_scopes(home.conn)] == \
        [("Polo", 1), ("Mochi", 2)]


def test_link_paths():
    assert alerts.link_path({"kind": "weekly_report", "dedupe_key": "weekly_report:2026-W50"}) \
        == "/reports/2026-W50"
    assert alerts.link_path({"kind": "low_intake", "dedupe_key": "x"}) == "/"
    assert alerts.link_path({"kind": "camera_quiet", "dedupe_key": "x"}) == "/system"
    assert alerts.link_path({"kind": "something_new", "dedupe_key": "x"}) == "/alerts"


# --- the pages ---------------------------------------------------------------

ADMIN = ("jade", "correct horse battery")


class Site:
    def __init__(self, tmp_path):
        self.data = tmp_path / "data"
        self.data.mkdir()
        self.app = create_app(db_path=self.data / "polo.db", data_dir=self.data,
                              ollama_url="http://127.0.0.1:9")
        self.conn = db.connect(self.data / "polo.db")

    def client(self, name, password) -> TestClient:
        client = TestClient(self.app, follow_redirects=False)
        page = client.get("/login")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        assert client.post("/login", data={"username": name, "password": password,
                                           "csrf_token": token}).status_code == 303
        client.csrf = re.search(r'name="csrf_token" value="([^"]+)"',
                                client.get("/account").text).group(1)
        return client

    def alert(self, kind="camera_quiet", key="k1", title="Pi camera has gone quiet",
              body="It stopped.", age_s=600.0, **columns) -> int:
        import time
        columns = {"kind": kind, "dedupe_key": key, "title": title, "body": body,
                   "created_ts": time.time() - age_s, **columns}
        names = ", ".join(columns)
        with self.conn:
            return self.conn.execute(
                f"INSERT INTO alerts({names}) VALUES({', '.join('?' * len(columns))})",
                tuple(columns.values())).lastrowid


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    monkeypatch.setattr(auth, "_dummy", None)
    s = Site(tmp_path)
    auth.create_user(s.conn, *ADMIN, is_admin=True)
    auth.create_user(s.conn, "guest", "guest password 1", is_admin=False)
    yield s
    s.conn.close()
    s.app.state.pool.close()


@pytest.fixture
def admin(site):
    return site.client(*ADMIN)


@pytest.fixture
def guest(site):
    return site.client("guest", "guest password 1")


def test_alerts_page_lists_them_and_opening_it_marks_them_seen(site, guest):
    site.alert(key="a", title="Pi camera has gone quiet")
    site.alert(kind="low_intake", key="b", title="Polo is drinking <b>less</b>", cat_id=1,
               age_s=60)
    assert ">2<" in guest.get("/alerts/unseen").text
    page = guest.get("/alerts")
    assert page.status_code == 200
    assert "Pi camera has gone quiet" in page.text
    assert "Polo is drinking &lt;b&gt;less&lt;/b&gt;" in page.text      # escaped
    assert page.text.count("is-new") == 2 and "2 new alerts" in page.text
    assert page.text.index("Polo is drinking") < page.text.index("Pi camera has gone quiet")
    assert "On the site only" in page.text
    assert "/alerts/settings" not in page.text                           # not an admin
    assert site.conn.execute("SELECT COUNT(*) FROM alerts WHERE seen_ts IS NULL").fetchone()[0] == 0
    assert "hidden" in guest.get("/alerts/unseen").text
    again = guest.get("/alerts")
    assert "is-new" not in again.text
    before = site.conn.total_changes
    guest.get("/alerts")
    guest.get("/alerts/unseen")
    check = db.connect(site.data / "polo.db")
    try:
        assert check.execute("SELECT COUNT(*) FROM alerts WHERE seen_ts IS NULL").fetchone()[0] == 0
    finally:
        check.close()
    assert site.conn.total_changes == before


def test_every_page_has_the_bell(admin):
    for path in ("/", "/sessions", "/reports", "/alerts"):
        html = admin.get(path).text
        assert 'class="alerts-link" href="/alerts"' in html
        assert 'hx-get="/alerts/unseen"' in html


def test_alerts_page_is_empty_and_paged_gracefully(site, admin):
    assert "No alerts so far" in admin.get("/alerts").text
    for i in range(45):
        site.alert(key=f"k{i}", title=f"Alert number {i:02d}", age_s=i * 60)
    first = admin.get("/alerts")
    assert "Alert number 00" in first.text and "Alert number 44" not in first.text
    cursor = re.search(r'href="(/alerts\?before=[0-9.]+)"', first.text).group(1)
    second = admin.get(cursor)
    assert "Alert number 44" in second.text and "Alert number 00" not in second.text
    assert second.text.count("is-new") == 5        # those were not shown before


def test_alerts_pages_need_a_sign_in_and_settings_an_admin(site, guest):
    anonymous = TestClient(site.app, follow_redirects=False)
    for path in ("/alerts", "/alerts/unseen", "/alerts/settings"):
        assert anonymous.get(path).status_code in (303, 401)
    assert guest.get("/alerts/settings").status_code == 403
    assert guest.post("/alerts/settings", data={"csrf_token": guest.csrf}).status_code == 403
    assert guest.post("/alerts/settings/test", data={"csrf_token": guest.csrf}).status_code == 403


FORM = {"email_host": "smtp.example.com", "email_port": "587", "email_user": "polo@example.com",
        "email_password": PASSWORD, "email_from": "", "email_to": "owner@example.com",
        "quiet_on": "1", "quiet_start": "23:00", "quiet_end": "06:30", "quiet_urgent": "1",
        "site_url": "http://192.168.6.132:8000/", "camera_quiet_min": "30",
        "judge_stopped_min": "90", "weekly_report": "1"}


def save(client, **changes):
    data = {**FORM, **changes, "csrf_token": client.csrf}
    return client.post("/alerts/settings", data={k: v for k, v in data.items() if v is not None})


def test_settings_are_saved_and_the_password_never_comes_back(site, admin):
    assert save(admin).status_code == 303
    cfg = notify.load(site.conn)
    assert cfg.ready and cfg.email_password == PASSWORD and cfg.email_port == 587
    assert cfg.quiet == (23 * 60, 6 * 60 + 30) and cfg.site_url == "http://192.168.6.132:8000"
    assert cfg.since_ts > 0
    limits = alerts.thresholds(site.conn)
    assert limits["camera_quiet_min"] == 30 and limits["judge_stopped_min"] == 90

    page = admin.get("/alerts/settings?ok=1").text
    assert PASSWORD not in page
    assert "Saved. Leave empty to keep it." in page
    assert "Alerts are now sent by email" in page
    assert 'value="polo@example.com"' in page and 'value="owner@example.com"' in page
    for path in ("/alerts", "/settings", "/system"):
        assert PASSWORD not in admin.get(path).text

    # An empty password field keeps what is saved; nothing else changed, so nothing is written.
    def settings():
        check = db.connect(site.data / "polo.db")
        try:
            return {r["key"]: r["value"] for r in check.execute("SELECT * FROM settings")}
        finally:
            check.close()
    before = settings()
    assert save(admin, email_password="").status_code == 303
    assert settings() == before and before["notify_email_password"] == PASSWORD

    # Emptying the server switches email off; the password can be removed too.
    assert save(admin, email_host="", email_password="", email_password_remove="1",
                quiet_on=None, weekly_report=None).status_code == 303
    cfg = notify.load(site.conn)
    assert not cfg.ready and cfg.email_password == "" and cfg.quiet is None
    assert alerts.thresholds(site.conn)["weekly_report"] is False


def test_switching_email_on_again_does_not_mail_old_alerts(site, admin):
    assert save(admin).status_code == 303
    first = notify.load(site.conn).since_ts
    assert save(admin, email_host="").status_code == 303
    with site.conn:
        site.conn.execute("UPDATE settings SET value = '1' WHERE key = 'notify_since_ts'")
    assert save(admin).status_code == 303
    assert notify.load(site.conn).since_ts >= first > 1


@pytest.mark.parametrize("changes, message", [
    ({"email_host": "http://smtp.example.com"}, "mail server is a name"),
    ({"email_port": "0"}, "port"),
    ({"email_port": "smtp"}, "port"),
    ({"email_to": "nobody"}, "recipient should be an email address"),
    ({"email_to": "a@example.com; b@example.com"}, "recipient should be an email address"),
    ({"email_to": ""}, "which address the mails should go to"),
    ({"email_from": "polo"}, "sender should be an email address"),
    ({"email_user": "polo", "email_from": ""}, "which address the mails come from"),
    ({"quiet_start": "22:00", "quiet_end": "22:00"}, "Quiet hours need"),
    ({"site_url": "pi.local"}, "site's address"),
    ({"camera_quiet_min": "-5"}, "camera warning"),
    ({"judge_stopped_min": "soon"}, "model warning"),
])
def test_bad_settings_are_refused_and_nothing_is_saved(site, admin, changes, message):
    reply = save(admin, **changes)
    assert reply.status_code == 400
    assert message in reply.text
    assert PASSWORD not in reply.text
    assert site.conn.execute("SELECT COUNT(*) FROM settings WHERE key LIKE 'notify_%' "
                             "OR key LIKE 'alert_%'").fetchone()[0] == 0


def test_settings_forms_need_the_csrf_token(site, admin):
    assert admin.post("/alerts/settings", data=dict(FORM)).status_code == 403
    assert admin.post("/alerts/settings/test").status_code == 403
    assert not notify.load(site.conn).ready


def test_the_test_button_says_clearly_whether_it_worked(site, admin, outbox):
    reply = admin.post("/alerts/settings/test", data={"csrf_token": admin.csrf})
    assert reply.status_code == 200 and "Nothing to test yet" in reply.text
    assert outbox.calls == 0 and site.conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 0

    assert save(admin).status_code == 303
    reply = admin.post("/alerts/settings/test", data={"csrf_token": admin.csrf})
    assert "The test email was sent" in reply.text and "alert-good" in reply.text
    assert "It went to owner@example.com" in reply.text
    assert outbox.mails[0]["Subject"] == "Polo Water: Test message from Polo Water"
    assert outbox.texts[0].endswith("http://192.168.6.132:8000/alerts")

    outbox.fail = ConnectionRefusedError(f"with {PASSWORD}")
    reply = admin.post("/alerts/settings/test", data={"csrf_token": admin.csrf})
    assert "The test email could not be sent" in reply.text and "alert-crit" in reply.text
    assert "could not reach the mail server smtp.example.com:587" in reply.text
    assert PASSWORD not in reply.text
    rows = site.conn.execute("SELECT * FROM alerts ORDER BY id").fetchall()
    assert [r["kind"] for r in rows] == ["test", "test"]
    assert rows[0]["channels"] == "email" and rows[1]["error"].startswith("could not reach")
    assert "hidden" in admin.get("/alerts/unseen").text      # tests never light the bell
    listing = admin.get("/alerts").text
    assert "Sent by email" in listing and "Not sent" in listing

