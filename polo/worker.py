"""The judging loop: `python -m polo.worker`.

Every few seconds it records new event folders, has the vision model judge
the events that have no usable production verdict (newest first, so the
website shows today before it catches up on a backlog), rebuilds the drinking
sessions when a new drinking verdict arrives, and reports its state in the
`status` table for the System page.

The queue is the database itself: an event is waiting as long as it has no
usable production verdict, so nothing is lost when this process or the PC
restarts. Two kinds of failure are kept apart:

- The server is in trouble: it cannot be reached, or it cannot load the model
  (missing, or no GPU memory). No event is to blame, so no attempt is counted
  and nothing is written but the status; the whole queue waits and is tried
  again with a growing delay.
- The server is fine but this event failed (unusable answer, timeout, bad
  frames). The failure is stored as a judgment row with `error` set, the next
  event is tried, and this one is retried later: MAX_ATTEMPTS times in all for
  one model, prompt and thinking setting, then left alone. Changing any of
  those three settings gives it fresh attempts.

Which of the two it is, is decided by asking: after a failed call the worker
has the server load the model with an empty request. If that fails too, the
server is the problem.

Status keys: worker_last_run, ollama_last_ok (ISO times, written at most once
a minute), ollama_last_error ("" when fine), queue_pending, queue_failed
(events that used up their attempts), judge_last_latency_ms, events_bytes,
retention_last_run. Each is written only when its value changes.
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import signal
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import (alerts, cats, config, core, db, ingest, judge, live, reports, retention, sessions,
               shadow)

log = logging.getLogger("polo.worker")

LOOP_S = 10.0
# Timestamps in the status table are refreshed no more often than this.
STAMP_EVERY_S = 60.0
# With nothing to judge, the server is still asked whether it is there.
PING_EVERY_S = 60.0
MAX_ATTEMPTS = 3
# Wait before an event's second attempt, third attempt, ...
RETRY_AFTER_S = (60.0, 600.0)
# Wait before trying the queue again while the server is in trouble.
OUTAGE_WAIT_S = (10.0, 30.0, 60.0, 120.0, 300.0)
RETENTION_EVERY_S = 24 * 3600.0
# Time allowed for each call to the model.
JUDGE_TIMEOUT_S = 120.0
# An unexpected error in the loop is logged again only after this long.
ERROR_LOG_EVERY_S = 600.0


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


class Status:
    """Writes status keys only when there is something new to say."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.last = {k: v["value"] for k, v in db.get_status(conn).items()}
        self.stamped: dict[str, float] = {}

    def set(self, key: str, value) -> None:
        value = str(value)
        if self.last.get(key) != value:
            db.set_status(self.conn, key, value)
            self.last[key] = value

    def stamp(self, key: str, now: float) -> None:
        """Sets `key` to the time `now`, at most once per STAMP_EVERY_S."""
        if now - self.stamped.get(key, float("-inf")) >= STAMP_EVERY_S:
            self.set(key, _iso(now))
            self.stamped[key] = now


@dataclass(frozen=True)
class JudgeSettings:
    model: str
    prompt_id: str
    thinking: bool


class Worker:
    def __init__(self, conn: sqlite3.Connection, data_dir: Path | str = config.DATA_DIR,
                 ollama_url: str = config.OLLAMA_URL, judge_fn=judge.judge_event,
                 ping_fn=judge.ping, check_fn=judge.warm_up, clock=time.time,
                 frame_fn=judge.label_frame, ask_fn=judge.ask_json):
        self.conn = conn
        self.data_dir = Path(data_dir)
        self.ollama_url = ollama_url
        self.judge_fn = judge_fn
        self.ping_fn = ping_fn    # is the server there? (cheap, used when idle)
        self.check_fn = check_fn  # can the server run this model? (used after a failure)
        # Single model calls for the features (live state, which cat): the
        # features must go through these, so tests can run without a server.
        self.frame_fn = frame_fn  # judge.label_frame
        self.ask_fn = ask_fn      # judge.ask_json
        # A feature that wants the next pass sooner than LOOP_S lowers this
        # during its tick; run() resets it before every pass.
        self.next_wait_s = LOOP_S
        self.hook_errors: dict[str, tuple[str, float]] = {}
        self.clock = clock
        self.status = Status(conn)
        self.stop = threading.Event()
        self.outages = 0            # failed tries in a row while the server is in trouble
        self.queue_closed_until = 0.0
        self.next_ping = 0.0
        self.next_retention = 0.0
        self.sized = False
        self.warned_prompt: str | None = None

    # -- settings -----------------------------------------------------------

    def settings(self) -> JudgeSettings:
        """The production model, prompt and thinking flag: the `settings`
        table, else the environment defaults."""
        model = (db.get_setting(self.conn, "judge_model") or "").strip() or config.DEFAULT_MODEL
        prompt = (db.get_setting(self.conn, "judge_prompt") or "").strip() \
            or config.DEFAULT_PROMPT or judge.DEFAULT_PROMPT
        if prompt not in judge.PROMPTS:
            if self.warned_prompt != prompt:
                log.warning("unknown judge_prompt %r; using %s", prompt, judge.DEFAULT_PROMPT)
                self.warned_prompt = prompt
            prompt = judge.DEFAULT_PROMPT
        thinking = db.get_setting(self.conn, "judge_thinking")
        if thinking is None or not thinking.strip():
            on = config.DEFAULT_THINKING
        else:
            on = thinking.strip().lower() in ("1", "true", "yes", "on")
        return JudgeSettings(model, prompt, on)

    # -- the queue ----------------------------------------------------------

    def queue(self, s: JudgeSettings, now: float) -> tuple[list[sqlite3.Row], int, int]:
        """(events that may be judged now, newest first; events still waiting
        for a verdict, including those between retries; events that used up
        their attempts)."""
        rows = self.conn.execute(
            """SELECT e.id, e.path, COUNT(j.id) AS fails, MAX(j.created_ts) AS last_fail
               FROM events e
               LEFT JOIN judgments j ON j.event_id = e.id AND j.run = :run
                    AND j.error IS NOT NULL AND j.model = :model
                    AND j.prompt_id = :prompt AND j.thinking = :thinking
               WHERE e.frames != '[]'
                 AND NOT EXISTS (SELECT 1 FROM judgments u WHERE u.event_id = e.id
                                 AND u.run = :run AND u.error IS NULL)
               GROUP BY e.id
               ORDER BY e.start_ts DESC, e.id DESC""",
            {"run": core.PRODUCTION_RUN, "model": s.model, "prompt": s.prompt_id,
             "thinking": int(s.thinking)}).fetchall()
        due, pending, failed = [], 0, 0
        for r in rows:
            if r["fails"] >= MAX_ATTEMPTS:
                failed += 1
                continue
            pending += 1
            if r["fails"] == 0 or now >= r["last_fail"] + \
                    RETRY_AFTER_S[min(r["fails"], len(RETRY_AFTER_S)) - 1]:
                due.append(r)
        return due, pending, failed

    # -- one pass -----------------------------------------------------------

    def step(self) -> int:
        """One pass of the loop. Returns the number of verdicts stored."""
        stored = 0
        added = ingest.scan(self.conn, self.data_dir)
        # What is at the bowl right now comes before the backlog: judging one
        # event takes several seconds, and a visit can be over by then.
        self.hook("live", live.tick, self, self.clock())
        while not self.stop.is_set():
            now = self.clock()
            s = self.settings()
            due, pending, failed = self.queue(s, now)
            self.status.set("queue_pending", pending)
            self.status.set("queue_failed", failed)
            if not due or now < self.queue_closed_until:
                break
            if not self.judge_one(due[0], s):
                break
            stored += 1
            self.hook("live", live.tick, self, self.clock())
            # New events go ahead of the backlog.
            added += ingest.scan(self.conn, self.data_dir)

        now = self.clock()
        if now >= self.next_ping:  # nothing has been heard from the server for a while
            self.server_answered(self.ping_fn(self.ollama_url), now)
        if added or not self.sized:
            self.status.set("events_bytes", retention.events_bytes(self.data_dir))
            self.sized = True
        if now >= self.next_retention:
            self.next_retention = now + RETENTION_EVERY_S
            self.run_retention(now)
        for name, tick in (("shadow", shadow.tick), ("live", live.tick),
                           ("alerts", alerts.tick), ("reports", reports.tick)):
            self.hook(name, tick, self, now)
        self.status.stamp("worker_last_run", now)
        return stored

    def hook(self, name: str, fn, *args) -> None:
        """Runs one feature's hook. A feature that fails must never stop the
        judging, so its error is logged (not more often than every
        ERROR_LOG_EVERY_S for the same error) and the pass goes on."""
        try:
            fn(*args)
        except Exception as e:
            text = f"{type(e).__name__}: {e}"
            last = self.hook_errors.get(name)
            if last is None or last[0] != text or time.monotonic() - last[1] > ERROR_LOG_EVERY_S:
                log.exception("%s hook failed", name)
                self.hook_errors[name] = (text, time.monotonic())

    def judge_one(self, event: sqlite3.Row, s: JudgeSettings) -> bool:
        """Judges one event. Returns False when the queue should stop for now
        because the server, not the event, is the problem."""
        verdict = self.judge_fn(
            self.data_dir / event["path"], model=s.model, prompt_id=s.prompt_id,
            thinking=s.thinking, ollama_url=self.ollama_url, timeout_s=JUDGE_TIMEOUT_S)
        now = self.clock()

        if verdict.error is not None and judge.error_kind(verdict.error) in judge.SERVER_ERRORS:
            trouble = self.check_fn(s.model, self.ollama_url)
            if trouble:
                # Not this event's fault: count nothing against it.
                self.server_answered(trouble, self.clock())
                return False

        self.server_answered(None, now)
        judgment_id = judge.save_verdict(self.conn, event["id"], verdict)
        if verdict.error is None:
            self.status.set("judge_last_latency_ms", verdict.latency_ms)
            # Which cat it is must be known before sessions are rebuilt.
            self.hook("cats", cats.after_verdict, self, event, judgment_id, verdict)
            if verdict.label == "drinking":
                sessions.rebuild(self.conn)  # sessions are made of drinking events only
            log.info("%s: %s (%s, %d ms)", event["path"], verdict.label, s.model,
                     verdict.latency_ms)
        else:
            log.warning("%s: attempt %d of %d failed: %s", event["path"], event["fails"] + 1,
                        MAX_ATTEMPTS, verdict.error)
        return True

    def server_answered(self, trouble: str | None, now: float) -> None:
        """Records whether the Ollama server is usable (`trouble` None) or not."""
        self.next_ping = now + PING_EVERY_S
        if trouble is None:
            if self.outages:
                log.info("the Ollama server is back")
            self.outages = 0
            self.queue_closed_until = 0.0
            self.status.set("ollama_last_error", "")
            self.status.stamp("ollama_last_ok", now)
            return
        wait = OUTAGE_WAIT_S[min(self.outages, len(OUTAGE_WAIT_S) - 1)]
        if self.outages == 0:
            log.warning("the Ollama server is not usable, the queue waits: %s", trouble)
        self.outages += 1
        self.queue_closed_until = now + wait
        self.status.set("ollama_last_error", trouble[:300])

    def run_retention(self, now: float) -> None:
        result = retention.run(self.conn, self.data_dir, now)
        if result["events_pruned"] or result["heartbeat_days_deleted"]:
            log.info("retention: %s", result)
            self.status.set("events_bytes", result["events_bytes"])
        # A date, so that a restart on the same day writes nothing.
        self.status.set("retention_last_run", _iso(now)[:10])

    # -- forever ------------------------------------------------------------

    def run(self) -> None:
        last_error, last_error_at = "", 0.0
        while not self.stop.is_set():
            self.next_wait_s = LOOP_S
            try:
                self.step()
            except Exception as e:  # keep running: cron would only restart us into the same state
                text = f"{type(e).__name__}: {e}"
                if text != last_error or time.monotonic() - last_error_at > ERROR_LOG_EVERY_S:
                    log.exception("pass failed")
                    last_error, last_error_at = text, time.monotonic()
            self.stop.wait(max(min(self.next_wait_s, LOOP_S), 1.0))


def _setup_logging(data_dir: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    data_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.handlers.RotatingFileHandler(
        data_dir / "worker.log", maxBytes=500_000, backupCount=2)]
    if sys.stderr.isatty():  # under cron, stderr would be an unbounded file or mail
        handlers.append(logging.StreamHandler())
    root = logging.getLogger("polo")
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
    root.setLevel(logging.INFO)


def main() -> None:
    ap = argparse.ArgumentParser(description="Judges new events with the vision model.")
    ap.add_argument("--once", action="store_true", help="make one pass and exit")
    args = ap.parse_args()

    _setup_logging(config.DATA_DIR)
    worker = Worker(db.connect())
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: worker.stop.set())
    log.info("worker started: data %s, Ollama %s", config.DATA_DIR, config.OLLAMA_URL)
    if args.once:
        worker.step()
    else:
        worker.run()
    log.info("worker stopped")


if __name__ == "__main__":
    main()
