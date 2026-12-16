"""Tests for the schema's views and for session building."""

import json
import time
import unittest

from polo import db, sessions

T0 = 1_800_000_000.0  # an arbitrary fixed moment


def add_event(conn, start, length=20.0):
    frames = [{"file": f"f_{i:04d}.jpg", "t": i * 0.5} for i in range(int(length * 2))]
    cur = conn.execute(
        "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
        "ingested_at) VALUES(?,?,?,?,?,?,?,?)",
        (f"events/x/{int(start)}", "", "", T0 + start, T0 + start + length, len(frames),
         json.dumps(frames), time.time()))
    return cur.lastrowid


def judge(conn, event_id, label, run="production", error=None, start=None, end=None):
    conn.execute(
        "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, drink_start_s, "
        "drink_end_s, error, created_ts) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (event_id, run, "m", "p", 0, label, start, end, error, time.time()))


def label(conn, event_id, value):
    conn.execute("INSERT OR REPLACE INTO labels(event_id, label, source, updated_ts) "
                 "VALUES(?,?,?,?)", (event_id, value, "review", time.time()))


class Sessions(unittest.TestCase):
    def setUp(self):
        self.conn = db.connect(":memory:")

    def all(self):
        return self.conn.execute("SELECT * FROM sessions ORDER BY start_ts").fetchall()

    def test_migration_is_recorded_and_repeatable(self):
        self.assertEqual(self.conn.execute("PRAGMA user_version").fetchone()[0], len(db.MIGRATIONS))
        db.migrate(self.conn)  # a second run must change nothing

    def test_newest_usable_production_judgment_wins(self):
        e = add_event(self.conn, 0)
        judge(self.conn, e, "other")
        judge(self.conn, e, "drinking")
        judge(self.conn, e, None, error="timeout")       # newer, but failed
        judge(self.conn, e, "no_cat", run="eval-1")      # newer, but not production
        row = self.conn.execute("SELECT label FROM event_verdict WHERE event_id=?", (e,)).fetchone()
        self.assertEqual(row["label"], "drinking")

    def test_unjudged_event_has_no_effective_label(self):
        add_event(self.conn, 0)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM event_effective").fetchone()[0], 0)

    def test_close_drinks_merge_and_far_ones_do_not(self):
        for start in (0, 40, 300):  # 20 s events: gaps of 20 s and 240 s
            judge(self.conn, add_event(self.conn, start), "drinking")
        judge(self.conn, add_event(self.conn, 600), "sniffing")
        self.assertEqual(sessions.rebuild(self.conn, gap_s=60), 2)
        first, second = self.all()
        self.assertEqual(first["n_events"], 2)
        self.assertEqual(first["duration_s"], 40.0)  # drinking time, not the 60 s wall span
        self.assertEqual(first["end_ts"] - first["start_ts"], 60.0)
        self.assertEqual(second["n_events"], 1)

    def test_gap_comes_from_settings_when_not_passed(self):
        for start in (0, 40):  # 20 s apart
            judge(self.conn, add_event(self.conn, start), "drinking")
        self.assertEqual(sessions.rebuild(self.conn), 1)
        db.set_setting(self.conn, "session_gap_s", "5")
        self.assertEqual(sessions.rebuild(self.conn), 2)
        db.set_setting(self.conn, "session_gap_s", "not a number")
        self.assertEqual(sessions.rebuild(self.conn), 1)  # falls back to the default

    def test_span_from_the_model_narrows_the_session(self):
        e = add_event(self.conn, 0, length=30)
        judge(self.conn, e, "drinking", start=5, end=17)
        sessions.rebuild(self.conn)
        s = self.all()[0]
        self.assertEqual((s["start_ts"] - T0, s["duration_s"]), (5.0, 12.0))
        self.assertEqual(s["snapshot"], "events/x/0/f_0022.jpg")  # frame at 11 s, mid-span

    def test_a_person_overrides_the_model_both_ways(self):
        wrong_yes = add_event(self.conn, 0)
        judge(self.conn, wrong_yes, "drinking")
        wrong_no = add_event(self.conn, 500)
        judge(self.conn, wrong_no, "other", start=None)
        label(self.conn, wrong_yes, "sniffing")
        label(self.conn, wrong_no, "drinking")
        self.assertEqual(sessions.rebuild(self.conn), 1)
        self.assertEqual(self.all()[0]["start_ts"], T0 + 500)

    def test_rebuild_replaces_old_sessions(self):
        e = add_event(self.conn, 0)
        judge(self.conn, e, "drinking")
        sessions.rebuild(self.conn)
        label(self.conn, e, "no_cat")
        self.assertEqual(sessions.rebuild(self.conn), 0)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM session_events").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
