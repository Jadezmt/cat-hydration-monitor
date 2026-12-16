"""Tests for polo.worker: the queue, retries, outages and what it writes."""

import json
import time
from datetime import datetime, timedelta

import pytest

from polo import core, db, ingest, retention, worker

T0 = datetime(2026, 12, 7, 8, 0, 0).astimezone()


def make_event(data_dir, minute, n=6):
    """An event folder that started `minute` minutes after T0."""
    start = T0 + timedelta(minutes=minute)
    folder = data_dir / "events" / start.strftime("%Y-%m-%d") / start.strftime("%H%M%S")
    folder.mkdir(parents=True)
    frames = []
    for i in range(n):
        (folder / f"f_{i:04d}.jpg").write_bytes(b"x" * 100)
        frames.append({"file": f"f_{i:04d}.jpg", "score": 0.02,
                       "time": (start + timedelta(seconds=i * 0.5)).isoformat(timespec="milliseconds")})
    (folder / "event.json").write_text(json.dumps({
        "start": frames[0]["time"], "end": frames[-1]["time"], "closed_by": "quiet",
        "peak_score": 0.02, "frames": frames}))
    return folder


def name_of(minute):
    return (T0 + timedelta(minutes=minute)).strftime("%H%M%S")


class FakeJudge:
    """Stands in for judge.judge_event. `plan` maps a folder name to a label,
    to an error text, or to a list of those used on successive attempts."""

    def __init__(self, plan=None, default="no_cat"):
        self.plan = dict(plan or {})
        self.default = default
        self.calls = []   # folder names, in the order judged
        self.kwargs = []
        self.hook = None

    def __call__(self, event_dir, *, model, prompt_id, thinking, ollama_url, timeout_s):
        self.calls.append(event_dir.name)
        self.kwargs.append({"model": model, "prompt_id": prompt_id, "thinking": thinking,
                            "timeout_s": timeout_s})
        if self.hook:
            self.hook(event_dir)
        outcome = self.plan.get(event_dir.name, self.default)
        if isinstance(outcome, list):
            outcome = outcome.pop(0) if len(outcome) > 1 else outcome[0]
        v = core.Verdict(model=model, prompt_id=prompt_id, thinking=thinking, latency_ms=1234)
        if outcome in core.LABELS:
            v.label, v.confidence, v.note = outcome, 0.9, "a note"
        else:
            v.error = outcome
        return v


class Clock:
    """Real time plus an offset the test moves forward."""

    def __init__(self):
        self.offset = 0.0

    def __call__(self):
        return time.time() + self.offset

    def forward(self, seconds):
        self.offset += seconds


class Server:
    """Stands in for judge.ping and judge.warm_up."""

    def __init__(self):
        self.trouble = None
        self.pings = 0
        self.checks = []

    def ping(self, url):
        self.pings += 1
        return self.trouble

    def check(self, model, url):
        self.checks.append(model)
        return self.trouble


@pytest.fixture
def env(tmp_path):
    ingest._seen.clear()
    retention._sizes.clear()
    conn = db.connect(":memory:")

    class Env:
        pass
    e = Env()
    e.dir, e.conn, e.judge, e.clock, e.server = tmp_path, conn, FakeJudge(), Clock(), Server()
    e.worker = worker.Worker(conn, tmp_path, "http://pc", judge_fn=e.judge, ping_fn=e.server.ping,
                             check_fn=e.server.check, clock=e.clock)
    e.status = lambda: {k: v["value"] for k, v in db.get_status(conn).items()}
    e.judgments = lambda: conn.execute(
        "SELECT j.*, e.path FROM judgments j JOIN events e ON e.id = j.event_id ORDER BY j.id"
    ).fetchall()
    yield e
    conn.close()


def test_judges_newest_first_and_stores_production_verdicts(env):
    for minute in (0, 30, 10):
        make_event(env.dir, minute)
    env.judge.plan = {name_of(30): "drinking"}
    assert env.worker.step() == 3

    assert env.judge.calls == [name_of(30), name_of(10), name_of(0)]
    rows = env.judgments()
    assert [r["run"] for r in rows] == [core.PRODUCTION_RUN] * 3
    assert [r["label"] for r in rows] == ["drinking", "no_cat", "no_cat"]
    assert env.conn.execute("SELECT COUNT(*) FROM event_verdict").fetchone()[0] == 3
    # The drinking verdict became a session.
    (session,) = env.conn.execute("SELECT * FROM sessions").fetchall()
    assert session["n_events"] == 1

    status = env.status()
    assert status["queue_pending"] == "0" and status["queue_failed"] == "0"
    assert status["judge_last_latency_ms"] == "1234"
    assert status["ollama_last_error"] == ""
    assert int(status["events_bytes"]) == retention.events_bytes(env.dir) > 1800
    for key in ("worker_last_run", "ollama_last_ok"):
        assert abs(datetime.fromisoformat(status[key]).timestamp() - time.time()) < 5
    assert env.server.pings == 0  # judging already showed the server is there


def test_idle_passes_write_nothing(env):
    make_event(env.dir, 0)
    env.worker.step()
    judged, pings = len(env.judge.calls), env.server.pings
    before = env.conn.total_changes
    for _ in range(5):
        env.clock.forward(10)
        assert env.worker.step() == 0
    assert env.conn.total_changes == before
    assert len(env.judge.calls) == judged and env.server.pings == pings


def test_idle_timestamps_move_once_a_minute(env):
    env.worker.step()  # nothing to judge: the server is pinged instead
    assert env.server.pings == 1
    first = env.status()
    assert first["queue_pending"] == "0" and first["ollama_last_error"] == ""
    before = env.conn.total_changes

    env.clock.forward(61)
    env.worker.step()
    assert env.server.pings == 2
    second = env.status()
    assert second["worker_last_run"] != first["worker_last_run"]
    assert second["ollama_last_ok"] != first["ollama_last_ok"]
    assert env.conn.total_changes - before == 2  # the two timestamps and nothing else


def test_failed_event_is_retried_with_backoff_then_left_alone(env):
    make_event(env.dir, 0)
    env.judge.default = "invalid_json: not json"
    assert env.worker.step() == 1
    assert env.status()["queue_pending"] == "1"
    (row,) = env.judgments()
    assert row["error"] == "invalid_json: not json" and row["label"] is None
    assert env.server.checks == []  # an unusable answer says nothing bad about the server

    env.clock.forward(30)
    assert env.worker.step() == 0          # too early for the second attempt
    env.clock.forward(31)
    assert env.worker.step() == 1          # one minute after the first
    env.clock.forward(300)
    assert env.worker.step() == 0          # the third waits ten minutes
    env.clock.forward(301)
    assert env.worker.step() == 1
    assert len(env.judge.calls) == worker.MAX_ATTEMPTS == 3

    env.clock.forward(100_000)
    assert env.worker.step() == 0          # never again
    assert len(env.judgments()) == 3
    status = env.status()
    assert status["queue_pending"] == "0" and status["queue_failed"] == "1"


def test_retry_that_succeeds_clears_the_event(env):
    make_event(env.dir, 0)
    env.judge.plan = {name_of(0): ["truncated: no answer after 4096 tokens", "sniffing"]}
    env.worker.step()
    env.clock.forward(61)
    assert env.worker.step() == 1
    assert [r["label"] for r in env.judgments()] == [None, "sniffing"]
    assert env.status()["queue_pending"] == "0" and env.status()["queue_failed"] == "0"
    env.clock.forward(100_000)
    assert env.worker.step() == 0


def test_one_bad_event_does_not_block_the_queue(env):
    for minute in (0, 10, 20):
        make_event(env.dir, minute)
    env.judge.plan = {name_of(20): "timeout: no reply in 120 s"}  # the newest one is the bad one
    assert env.worker.step() == 3
    assert env.judge.calls == [name_of(20), name_of(10), name_of(0)]
    assert env.server.checks == ["qwen3.5:4b"]  # asked the server; it was fine
    assert [r["label"] for r in env.judgments()] == [None, "no_cat", "no_cat"]
    assert env.status()["queue_pending"] == "1"
    assert env.status()["ollama_last_error"] == ""


def test_server_outage_counts_no_attempts_and_loses_nothing(env):
    for minute in (0, 10):
        make_event(env.dir, minute)
    env.judge.default = "network: ConnectError: refused"
    env.server.trouble = "network: ConnectError: refused"

    assert env.worker.step() == 0
    assert env.judge.calls == [name_of(10)]       # stopped at the first failure
    assert env.judgments() == []                  # nothing counted against the event
    status = env.status()
    assert status["ollama_last_error"] == "network: ConnectError: refused"
    assert status["queue_pending"] == "2" and "ollama_last_ok" not in status

    before = env.conn.total_changes
    env.clock.forward(5)
    assert env.worker.step() == 0
    assert len(env.judge.calls) == 1              # the queue is waiting
    env.clock.forward(6)                          # first wait is 10 s
    assert env.worker.step() == 0
    assert len(env.judge.calls) == 2
    env.clock.forward(20)                         # second wait is 30 s
    assert env.worker.step() == 0
    assert len(env.judge.calls) == 2
    # Hours of outage later, still no attempt has been counted.
    for _ in range(30):
        env.clock.forward(301)
        env.worker.step()
    assert env.judgments() == []
    assert env.conn.total_changes - before <= 31  # worker_last_run only, once a minute at most

    env.judge.default, env.server.trouble = "sniffing", None
    env.clock.forward(301)
    assert env.worker.step() == 2
    assert [r["label"] for r in env.judgments()] == ["sniffing", "sniffing"]
    status = env.status()
    assert status["ollama_last_error"] == "" and status["queue_pending"] == "0"
    assert "ollama_last_ok" in status


def test_missing_model_is_the_servers_trouble_not_the_events(env):
    make_event(env.dir, 0)
    env.judge.default = "http: 404 {\"error\":\"model 'nope' not found\"}"
    env.server.trouble = "http: 404 {\"error\":\"model 'nope' not found\"}"
    db.set_setting(env.conn, "judge_model", "nope")
    assert env.worker.step() == 0
    assert env.judgments() == [] and env.server.checks == ["nope"]
    assert "not found" in env.status()["ollama_last_error"]


def test_idle_ping_reports_an_outage_and_the_recovery(env):
    env.server.trouble = "network: ConnectError: refused"
    env.worker.step()
    assert env.status()["ollama_last_error"] == "network: ConnectError: refused"
    env.server.trouble = None
    env.clock.forward(61)
    env.worker.step()
    assert env.status()["ollama_last_error"] == ""


def test_settings_come_from_the_table_and_fall_back(env, monkeypatch):
    make_event(env.dir, 0)
    env.worker.step()
    assert env.judge.kwargs[-1] == {"model": worker.config.DEFAULT_MODEL,
                                    "prompt_id": worker.judge.DEFAULT_PROMPT, "thinking": False,
                                    "timeout_s": worker.JUDGE_TIMEOUT_S}

    db.set_setting(env.conn, "judge_model", "qwen3.5:2b")
    db.set_setting(env.conn, "judge_prompt", "seq-short-v1")
    db.set_setting(env.conn, "judge_thinking", "1")
    make_event(env.dir, 10)
    env.worker.step()
    assert env.judge.kwargs[-1] == {"model": "qwen3.5:2b", "prompt_id": "seq-short-v1",
                                    "thinking": True, "timeout_s": worker.JUDGE_TIMEOUT_S}
    row = env.judgments()[-1]
    assert (row["model"], row["prompt_id"], row["thinking"]) == ("qwen3.5:2b", "seq-short-v1", 1)

    db.set_setting(env.conn, "judge_prompt", "no-such-prompt")
    db.set_setting(env.conn, "judge_thinking", "false")
    make_event(env.dir, 20)
    env.worker.step()
    assert env.judge.kwargs[-1]["prompt_id"] == worker.judge.DEFAULT_PROMPT
    assert env.judge.kwargs[-1]["thinking"] is False


def test_changed_settings_give_a_failed_event_fresh_attempts(env):
    make_event(env.dir, 0)
    env.judge.default = "invalid_json: not json"
    for _ in range(3):
        env.worker.step()
        env.clock.forward(601)
    assert env.status()["queue_failed"] == "1"
    db.set_setting(env.conn, "judge_model", "qwen3.5:2b")
    env.judge.default = "other"
    assert env.worker.step() == 1
    assert env.judgments()[-1]["label"] == "other"
    assert env.status()["queue_failed"] == "0"


def test_event_arriving_during_a_backlog_goes_first(env):
    for minute in (0, 10, 20):
        make_event(env.dir, minute)

    def arrive(event_dir):
        if len(env.judge.calls) == 1:
            make_event(env.dir, 30)
    env.judge.hook = arrive
    assert env.worker.step() == 4
    assert env.judge.calls == [name_of(20), name_of(30), name_of(10), name_of(0)]


def test_events_with_a_verdict_or_without_frames_are_not_queued(env):
    make_event(env.dir, 0)
    make_event(env.dir, 10)
    ingest.scan(env.conn, env.dir)
    ids = [r["id"] for r in env.conn.execute("SELECT id FROM events ORDER BY start_ts")]
    env.conn.execute("UPDATE events SET frames = '[]' WHERE id = ?", (ids[0],))  # pruned
    env.conn.execute(
        "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, created_ts) "
        "VALUES(?, 'production', 'old-model', 'old-prompt', 0, 'other', 0)", (ids[1],))
    # A verdict from an evaluation run does not count as judged.
    make_event(env.dir, 20)
    ingest.scan(env.conn, env.dir)
    newest = env.conn.execute("SELECT MAX(id) FROM events").fetchone()[0]
    env.conn.execute(
        "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, created_ts) "
        "VALUES(?, 'eval-1', 'm', 'p', 0, 'other', 0)", (newest,))
    assert env.worker.step() == 1
    assert env.judge.calls == [name_of(20)]


def test_sessions_are_rebuilt_only_for_drinking_verdicts(env, monkeypatch):
    rebuilt = []
    monkeypatch.setattr(worker.sessions, "rebuild", lambda conn: rebuilt.append(1))
    make_event(env.dir, 0)
    env.worker.step()
    assert rebuilt == []
    make_event(env.dir, 10)
    env.judge.default = "drinking"
    env.worker.step()
    assert rebuilt == [1]


def test_retention_runs_about_once_a_day(env, monkeypatch):
    runs = []

    def fake_run(conn, data_dir, now):
        runs.append(now)
        return {"heartbeat_days_deleted": 0, "events_pruned": 0, "bytes_freed": 0,
                "events_bytes": 0, "over_cap": False}
    monkeypatch.setattr(worker.retention, "run", fake_run)
    env.worker.step()
    env.clock.forward(3600)
    env.worker.step()
    assert len(runs) == 1
    env.clock.forward(24 * 3600)
    env.worker.step()
    assert len(runs) == 2


def test_stop_ends_a_backlog_early_and_the_loop_survives_errors(env, monkeypatch):
    for minute in (0, 10, 20):
        make_event(env.dir, minute)
    env.judge.hook = lambda event_dir: env.worker.stop.set()
    assert env.worker.step() == 1  # finished the event in hand, started no other

    env.worker.stop.clear()
    passes = []

    def step():
        passes.append(1)
        if len(passes) == 1:
            raise RuntimeError("database is locked")
        env.worker.stop.set()
    monkeypatch.setattr(env.worker, "step", step)
    monkeypatch.setattr(worker, "LOOP_S", 0.0)
    env.worker.run()
    assert len(passes) == 2
