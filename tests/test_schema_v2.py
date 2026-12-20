"""The second migration (cameras, cats, alerts): what happens to a database
that already holds a household's first week, and the rules built on it."""

import sqlite3
import time

import pytest

from polo import db, judge, sessions, stats

T0 = 1_800_000_000.0  # some day, mid-morning in most time zones


def v1(tmp_path, cat_name=None):
    """A database as the first migration left it, with a little history."""
    conn = sqlite3.connect(tmp_path / "polo.db")
    conn.row_factory = sqlite3.Row
    conn.executescript(f"BEGIN;\n{db.MIGRATIONS[0]}\nPRAGMA user_version = 1;\nCOMMIT;")
    if cat_name is not None:
        conn.execute("INSERT INTO settings VALUES('cat_name', ?)", (cat_name,))
    for i, (model_label, human_label) in enumerate(
            [("drinking", None), ("no_cat", "drinking"), ("sniffing", None), ("drinking", "no_cat"),
             ("other", None)], start=1):
        start = T0 + i * 600
        conn.execute("INSERT INTO events(id, path, started_at, ended_at, start_ts, end_ts, n_frames,"
                     " frames, ingested_at) VALUES(?,?,?,?,?,?,?,?,?)",
                     (i, f"events/d/{i}", "a", "b", start, start + 30, 2,
                      '[{"file":"f_0000.jpg","t":0.0},{"file":"f_0001.jpg","t":30.0}]', start))
        conn.execute("INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label,"
                     " created_ts) VALUES(?, 'production', 'm', 'p', 0, ?, ?)", (i, model_label, start))
        if human_label:
            conn.execute("INSERT INTO labels(event_id, label, source, updated_ts) "
                         "VALUES(?, ?, 'review', ?)", (i, human_label, start))
    conn.execute("INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, created_ts)"
                 " VALUES(1, 'eval-1', 'm', 'p', 0, 'drinking', ?)", (T0,))
    conn.execute("INSERT INTO sessions(started_at, ended_at, start_ts, end_ts, duration_s, n_events)"
                 " VALUES('a', 'b', ?, ?, 30, 1)", (T0 + 600, T0 + 630))
    conn.commit()
    conn.close()
    return db.connect(tmp_path / "polo.db")


def test_existing_household_becomes_one_camera_and_one_cat(tmp_path):
    conn = v1(tmp_path, cat_name="  Mochi ")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)
    device = conn.execute("SELECT * FROM devices").fetchall()
    assert [(d["id"], d["kind"], d["token_hash"]) for d in device] == [(1, "local", None)]
    assert [tuple(r) for r in conn.execute("SELECT id, name, active FROM cats")] == [(1, "Mochi", 1)]
    assert {r[0] for r in conn.execute("SELECT device_id FROM events")} == {1}
    # Production verdicts and labels that show a cat at the bowl get the cat;
    # nothing else does, and evaluation runs are left alone.
    assert dict(conn.execute("SELECT event_id, cat_id FROM judgments WHERE run='production'")) == \
        {1: 1, 2: None, 3: 1, 4: 1, 5: None}
    assert conn.execute("SELECT cat_id FROM judgments WHERE run='eval-1'").fetchone()[0] is None
    assert dict(conn.execute("SELECT event_id, cat_id FROM labels")) == {2: 1, 4: None}
    assert [tuple(r) for r in conn.execute("SELECT cat_id, device_id FROM sessions")] == [(1, 1)]


def test_a_household_that_never_named_its_cat_gets_polo(tmp_path):
    assert v1(tmp_path).execute("SELECT name FROM cats").fetchone()[0] == "Polo"
    fresh = db.connect(tmp_path / "fresh.db")
    assert [tuple(r) for r in fresh.execute("SELECT id, name FROM cats")] == [(1, "Polo")]
    assert fresh.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 0


def test_effective_cat_is_the_persons_choice_and_only_for_a_cat_at_the_bowl(tmp_path):
    conn = v1(tmp_path)
    conn.execute("INSERT INTO cats(id, name, created_ts) VALUES(2, 'Mochi', 0)")
    effective = lambda: {r["event_id"]: (r["label"], r["cat_id"], r["device_id"])  # noqa: E731
                         for r in conn.execute("SELECT * FROM event_effective")}
    assert effective() == {1: ("drinking", 1, 1), 2: ("drinking", 1, 1), 3: ("sniffing", 1, 1),
                           4: ("no_cat", None, 1), 5: ("other", None, 1)}
    # A person says event 3 was the other cat; the model's answer no longer counts.
    conn.execute("INSERT INTO labels(event_id, label, source, updated_ts, cat_id) "
                 "VALUES(3, 'sniffing', 'review', 0, 2)")
    # A person corrects only the label of event 1: the model's cat still stands.
    conn.execute("INSERT INTO labels(event_id, label, source, updated_ts) "
                 "VALUES(1, 'sniffing', 'review', 0)")
    assert effective()[3] == ("sniffing", 2, 1)
    assert effective()[1] == ("sniffing", 1, 1)


def drinking_event(conn, event_id, start, cat_id, device_id=1, length=20.0):
    conn.execute("INSERT INTO events(id, path, started_at, ended_at, start_ts, end_ts, n_frames,"
                 " frames, ingested_at, device_id) VALUES(?,?,?,?,?,?,?,?,?,?)",
                 (event_id, f"events/x/{event_id}", "a", "b", start, start + length, 1,
                  '[{"file":"f_0000.jpg","t":0.0}]', start, device_id))
    conn.execute("INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, cat_id,"
                 " created_ts) VALUES(?, 'production', 'm', 'p', 0, 'drinking', ?, ?)",
                 (event_id, cat_id, start))


def test_sessions_merge_only_the_same_cat_at_the_same_camera(tmp_path):
    conn = db.connect(tmp_path / "polo.db")
    conn.execute("INSERT INTO cats(id, name, created_ts) VALUES(2, 'Mochi', 0)")
    conn.execute("INSERT INTO devices(id, name, kind, created_ts) VALUES(2, 'Kitchen', 'remote', 0)")
    drinking_event(conn, 1, T0, cat_id=1)
    drinking_event(conn, 2, T0 + 10, cat_id=2)             # the other cat, overlapping in time
    drinking_event(conn, 3, T0 + 40, cat_id=1)             # same cat, 20 s after event 1 ended
    drinking_event(conn, 4, T0 + 45, cat_id=1, device_id=2)  # same cat at the other bowl
    drinking_event(conn, 5, T0 + 70, cat_id=None)          # nobody could tell which cat
    assert sessions.rebuild(conn, gap_s=60) == 4
    rows = [(r["cat_id"], r["device_id"], r["n_events"]) for r in conn.execute(
        "SELECT * FROM sessions ORDER BY start_ts")]
    assert rows == [(1, 1, 2), (2, 1, 1), (1, 2, 1), (None, 1, 1)]


def test_core_numbers_can_be_asked_for_one_cat(tmp_path):
    conn = db.connect(tmp_path / "polo.db")
    conn.execute("INSERT INTO cats(id, name, created_ts) VALUES(2, 'Mochi', 0)")
    now = time.time()
    day = stats.day_start(stats.local_date(now))
    drinking_event(conn, 1, day + 60, cat_id=1)
    drinking_event(conn, 2, day + 4000, cat_id=2)
    drinking_event(conn, 3, day + 8000, cat_id=None)
    sessions.rebuild(conn)
    later = day + 9000
    assert stats.today(conn, later)["count"] == 3
    assert stats.today(conn, later, cat_id=1)["count"] == 1
    assert stats.today(conn, later, cat_id=2)["last_start_ts"] == day + 4000
    assert [s["cat_id"] for s in stats.recent_sessions(conn, now=later, cat_id=2)] == [2]
    assert stats.usual(conn, later, cat_id=1)["per_day"]  # same shape as without a cat


def test_single_calls_use_the_judges_request_settings(monkeypatch, tmp_path):
    from PIL import Image
    frame = tmp_path / "f.jpg"
    Image.new("RGB", (64, 48), "grey").save(frame)
    seen = {}

    def fake(url, body, timeout_s):
        seen.update(body=body, timeout_s=timeout_s)
        return {"message": {"content": '{"note": "a cat laps", "label": "drinking", "confidence": 0.9}'},
                "done_reason": "stop"}

    monkeypatch.setattr(judge, "call_ollama", fake)
    assert judge.label_frame(frame, model="m", ollama_url="http://x") == \
        {"label": "drinking", "confidence": 0.9, "note": "a cat laps"}
    body = seen["body"]
    assert body["think"] is False and body["options"]["num_ctx"] == judge.NUM_CTX
    assert body["messages"][0]["content"] == judge.PROMPTS[judge.DEFAULT_PROMPT].prompt()
    assert len(body["messages"][0]["images"]) == 1
    with pytest.raises(ValueError):
        judge.label_frame(frame, model="m", prompt_id="seq-short-v1")
    assert judge.ask_json("m", "which cat?", [frame, frame], {"type": "object"},
                          ollama_url="http://x")["label"] == "drinking"
    assert len(seen["body"]["messages"][0]["images"]) == 2
    monkeypatch.setattr(judge, "call_ollama", lambda *a: {"message": {"content": "{"},
                                                           "done_reason": "length"})
    with pytest.raises(judge.JudgeError, match="truncated"):
        judge.ask_json("m", "q", [frame], {"type": "object"})
    with pytest.raises(judge.JudgeError, match="no_frames"):
        judge.ask_json("m", "q", [tmp_path / "missing.jpg"], {"type": "object"})


# --- migrating safely --------------------------------------------------------

def test_two_processes_starting_on_an_old_database_both_come_up(tmp_path):
    """The worker and the website are started together after a deploy."""
    import threading
    for attempt in range(8):
        path = tmp_path / f"race{attempt}.db"
        barrier, errors, versions = threading.Barrier(2), [], []

        def start():
            try:
                barrier.wait(timeout=5)
                conn = db.connect(path)
                versions.append(db.schema_version(conn))
                conn.close()
            except Exception as e:      # noqa: BLE001 - the test reports whatever went wrong
                errors.append(e)

        threads = [threading.Thread(target=start) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert errors == []
        assert versions == [len(db.MIGRATIONS)] * 2


def test_a_migration_already_applied_by_another_process_is_not_an_error(tmp_path):
    """This process read version 1, then waited for the lock while the other
    one migrated. Its own copy of migration 2 fails; the version says why."""
    conn = v1(tmp_path)
    conn.commit()
    other = db.connect(tmp_path / "polo.db")          # migrates to the newest schema
    assert db.schema_version(other) == len(db.MIGRATIONS)
    real, calls = db.schema_version, []

    def stale_once(c):
        calls.append(1)
        return 1 if len(calls) == 1 else real(c)

    try:
        db.schema_version = stale_once
        db.migrate(conn)                              # must not raise
    finally:
        db.schema_version = real
    assert db.schema_version(conn) == len(db.MIGRATIONS)
    assert not conn.in_transaction


def test_a_migration_that_fails_changes_nothing(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "polo.db")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS + [
        "CREATE TABLE half_done(id INTEGER); INSERT INTO no_such_table VALUES(1);"])
    with pytest.raises(sqlite3.Error):
        db.migrate(conn)
    assert db.schema_version(conn) == len(db.MIGRATIONS) - 1
    assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'half_done'").fetchone()[0] == 0
