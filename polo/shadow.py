"""Shadow judging: a candidate model configuration judges the same events as
production, without affecting what the product shows.

Owned by the shadow feature. The worker calls `tick` at the end of every pass.

A candidate is a model, a prompt strategy and a thinking flag. While a trial
is running, `tick` has the candidate judge events that production has already
judged, one per pass, and stores each answer as a `judgments` row with run =
'shadow'. Nothing in the product reads those rows except the Model trial page
(/shadow), which compares them with production's verdicts on the same events.

Settings keys (all written by polo.web.shadow_routes, admin only):

    shadow_model, shadow_prompt, shadow_thinking   the candidate
    shadow_enabled      "1" while the trial runs
    shadow_since_ts     only events that started at or after this time are
                        judged (the start of the trial, or earlier after a
                        backfill was asked for)
    shadow_promotions   JSON list of the last promotions, newest first

Status key: shadow_last_error ("" when fine), the reason the server cannot
run the candidate, written only when it changes.

Rules it keeps:

- Production never waits on shadow: the worker calls `tick` after its own
  queue is empty, `tick` judges at most one event, and it does nothing while
  the server is in an outage or while the camera is recording (the event
  being recorded is production's next job, and the live picture needs the
  model too).
- Newest events first, and only events with a usable production verdict and
  frames still on disk.
- A shadow verdict that failed is a result: it is stored and the event is not
  tried again. The exception is the server's own trouble (unreachable, or it
  cannot load the candidate model), which says nothing about the event:
  nothing is stored, and the trial waits with a growing delay.
- Candidates are never mixed. Every row records its model, prompt and
  thinking flag, and both the queue and the comparison match all three.
  Saving a different candidate also deletes the previous candidate's rows, so
  shadow rows do not pile up on the SD card.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import statistics
import time
import weakref
from dataclasses import dataclass

from . import core, db, judge, live

log = logging.getLogger("polo.shadow")

RUN = "shadow"  # judgments.run for shadow verdicts

K_ENABLED = "shadow_enabled"
K_MODEL = "shadow_model"
K_PROMPT = "shadow_prompt"
K_THINKING = "shadow_thinking"
K_SINCE = "shadow_since_ts"
K_PROMOTIONS = "shadow_promotions"
STATUS_ERROR = "shadow_last_error"

# Time allowed for each call to the model (the worker's own allowance).
JUDGE_TIMEOUT_S = 120.0
# With more events waiting, the worker is asked to come back this soon (its
# own shortest wait). Every pass still serves production first.
BUSY_WAIT_S = 1.0
# Waits after the server could not run the candidate once, twice, ...
SERVER_WAIT_S = (30.0, 60.0, 120.0, 300.0, 600.0)
PROMOTIONS_KEPT = 10
# Below these numbers the page says plainly that the comparison means little.
MIN_COMPARED = 30
MIN_LABELLED_DRINKS = 10
DISAGREEMENTS_SHOWN = 100


@dataclass(frozen=True)
class Candidate:
    model: str
    prompt_id: str
    thinking: bool

    @property
    def text(self) -> str:
        return f"{self.model} · {self.prompt_id} · thinking {'on' if self.thinking else 'off'}"

    def params(self) -> dict:
        return {"run": RUN, "model": self.model, "prompt": self.prompt_id,
                "thinking": int(self.thinking)}


@dataclass(frozen=True)
class Config:
    enabled: bool                 # the trial is running
    candidate: Candidate | None   # None until one has been chosen (or if it is unusable)
    since_ts: float


def _on(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def config(conn: sqlite3.Connection) -> Config:
    """The trial as the settings table describes it."""
    keys = (K_ENABLED, K_MODEL, K_PROMPT, K_THINKING, K_SINCE)
    found = {r["key"]: r["value"] for r in conn.execute(
        f"SELECT key, value FROM settings WHERE key IN ({','.join('?' * len(keys))})", keys)}
    model = (found.get(K_MODEL) or "").strip()
    prompt = (found.get(K_PROMPT) or "").strip()
    candidate = None
    if model and prompt in judge.PROMPTS:
        candidate = Candidate(model, prompt, _on(found.get(K_THINKING)))
    try:
        since = float(found.get(K_SINCE) or "inf")
    except ValueError:
        since = float("inf")
    return Config(_on(found.get(K_ENABLED)) and candidate is not None, candidate, since)


# Events the candidate may judge: production has a usable verdict, and the
# frames are still there. :since limits how far back.
_ELIGIBLE = """
    FROM events e
    WHERE e.frames NOT IN ('[]', '') AND e.start_ts >= :since
      AND EXISTS (SELECT 1 FROM judgments p WHERE p.event_id = e.id
                  AND p.run = 'production' AND p.error IS NULL)"""
# Any row of this candidate counts, failed or not: a failure is a result.
_DONE = """EXISTS (SELECT 1 FROM judgments s WHERE s.event_id = e.id AND s.run = :run
                   AND s.model = :model AND s.prompt_id = :prompt AND s.thinking = :thinking)"""


def waiting(conn: sqlite3.Connection, candidate: Candidate, since_ts: float,
            limit: int = 2) -> list[sqlite3.Row]:
    """Events the candidate has still to judge, newest first."""
    return conn.execute(
        f"SELECT e.id, e.path {_ELIGIBLE} AND NOT {_DONE} "
        "ORDER BY e.start_ts DESC, e.id DESC LIMIT :limit",
        {**candidate.params(), "since": since_ts, "limit": limit}).fetchall()


def progress(conn: sqlite3.Connection, candidate: Candidate, since_ts: float) -> dict:
    """How far the trial has got: {"eligible", "done", "left"}."""
    row = conn.execute(
        f"SELECT COUNT(*) AS eligible, COALESCE(SUM({_DONE}), 0) AS done {_ELIGIBLE}",
        {**candidate.params(), "since": since_ts}).fetchone()
    return {"eligible": row["eligible"], "done": row["done"],
            "left": row["eligible"] - row["done"]}


# --------------------------------------------------------------------------
# THE WORKER SIDE
# --------------------------------------------------------------------------

class _State:
    def __init__(self) -> None:
        self.wait_until = 0.0
        self.fails = 0


_states: "weakref.WeakKeyDictionary[object, _State]" = weakref.WeakKeyDictionary()


def _report(worker, trouble: str) -> None:
    """Sets the status row, without creating it just to say all is well."""
    if trouble or worker.status.last.get(STATUS_ERROR):
        worker.status.set(STATUS_ERROR, trouble[:300])


def tick(worker, now: float) -> None:
    """Judges at most a little per pass, so production is never held up."""
    if worker.outages:
        return
    state = _states.get(worker)
    if state is None:
        state = _states[worker] = _State()
    if now < state.wait_until:
        return
    cfg = config(worker.conn)
    if not cfg.enabled:
        return
    if live.current(worker.data_dir, now) is not None:
        return  # the camera is recording: production and the live picture come first
    candidate = cfg.candidate
    todo = waiting(worker.conn, candidate, cfg.since_ts)
    if not todo:
        return
    event = todo[0]
    verdict = worker.judge_fn(
        worker.data_dir / event["path"], model=candidate.model, prompt_id=candidate.prompt_id,
        thinking=candidate.thinking, ollama_url=worker.ollama_url, timeout_s=JUDGE_TIMEOUT_S)

    if verdict.error is not None and judge.error_kind(verdict.error) in judge.SERVER_ERRORS:
        trouble = worker.check_fn(candidate.model, worker.ollama_url)
        if trouble:
            # Not this event's fault, and not production's business either: a
            # candidate the server cannot run must not close production's queue.
            wait = SERVER_WAIT_S[min(state.fails, len(SERVER_WAIT_S) - 1)]
            if state.fails == 0:
                log.warning("the server cannot run the shadow candidate %s, waiting: %s",
                            candidate.text, trouble)
            state.fails += 1
            state.wait_until = worker.clock() + wait
            _report(worker, trouble)
            return
    state.fails = 0
    _report(worker, "")
    if config(worker.conn).candidate != candidate:
        return  # the candidate was changed during the call: this answer belongs to nobody
    judge.save_verdict(worker.conn, event["id"], verdict, RUN)
    if verdict.error is None:
        log.info("shadow %s: %s (%s, %d ms)", event["path"], verdict.label, candidate.model,
                 verdict.latency_ms)
    else:
        log.warning("shadow %s failed: %s", event["path"], verdict.error)
    if len(todo) > 1:
        worker.next_wait_s = min(worker.next_wait_s, BUSY_WAIT_S)


# --------------------------------------------------------------------------
# CHANGING THE TRIAL (called by the website, admin only)
# --------------------------------------------------------------------------

def _set(conn: sqlite3.Connection, key: str, value: str) -> None:
    if db.get_setting(conn, key) != value:  # write only what changed
        db.set_setting(conn, key, value)


def set_candidate(conn: sqlite3.Connection, candidate: Candidate) -> bool:
    """Makes `candidate` the one on trial. A different candidate stops the
    trial and deletes the previous candidate's shadow verdicts. Returns
    whether anything changed."""
    if candidate.prompt_id not in judge.PROMPTS:
        raise ValueError(f"unknown prompt id {candidate.prompt_id!r}")
    if config(conn).candidate == candidate:
        return False
    _set(conn, K_ENABLED, "0")
    _set(conn, K_MODEL, candidate.model)
    _set(conn, K_PROMPT, candidate.prompt_id)
    _set(conn, K_THINKING, "1" if candidate.thinking else "0")
    with conn:
        conn.execute(
            "DELETE FROM judgments WHERE run = :run AND NOT "
            "(model = :model AND prompt_id = :prompt AND thinking = :thinking)",
            candidate.params())
    return True


def start(conn: sqlite3.Connection, days: float = 0.0, now: float | None = None) -> None:
    """Starts the trial on events from now on, and on those of the last
    `days` days as well."""
    now = time.time() if now is None else now
    _set(conn, K_SINCE, repr(round(now - max(days, 0.0) * 86400.0, 1)))
    _set(conn, K_ENABLED, "1")


def stop(conn: sqlite3.Connection) -> None:
    _set(conn, K_ENABLED, "0")


def backfill(conn: sqlite3.Connection, days: float, now: float | None = None) -> None:
    """Lets the candidate also judge the events of the last `days` days.
    Only ever reaches further back."""
    now = time.time() if now is None else now
    since = round(now - max(days, 0.0) * 86400.0, 1)
    if since < config(conn).since_ts:
        _set(conn, K_SINCE, repr(since))


def promotions(conn: sqlite3.Connection) -> list[dict]:
    """The last promotions, newest first."""
    try:
        found = json.loads(db.get_setting(conn, K_PROMOTIONS) or "[]")
    except ValueError:
        return []
    return [p for p in found if isinstance(p, dict)] if isinstance(found, list) else []


def promote(conn: sqlite3.Connection, candidate: Candidate, previous: dict, username: str,
            summary: dict | None = None, now: float | None = None) -> dict:
    """Makes the candidate the production configuration: writes judge_model,
    judge_prompt and judge_thinking, stops the trial and records the
    promotion. `previous` is production as it was ({"model", "prompt",
    "thinking"}), kept so the step can be undone by hand."""
    now = time.time() if now is None else now
    record = {"ts": round(now, 1), "by": username, "model": candidate.model,
              "prompt": candidate.prompt_id, "thinking": candidate.thinking,
              "was": {"model": previous.get("model"), "prompt": previous.get("prompt"),
                      "thinking": bool(previous.get("thinking"))}}
    if summary:
        record["compared"] = summary.get("n")
        record["agree_pct"] = summary.get("agree_pct")
    history = [record] + promotions(conn)
    with conn:  # all of it or none of it
        for key, value in (("judge_model", candidate.model), ("judge_prompt", candidate.prompt_id),
                           ("judge_thinking", "1" if candidate.thinking else "0"),
                           (K_ENABLED, "0"),
                           (K_PROMOTIONS, json.dumps(history[:PROMOTIONS_KEPT],
                                                     separators=(",", ":")))):
            conn.execute("INSERT INTO settings(key, value) VALUES(?, ?) "
                         "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
    log.info("promoted %s to production (by %s)", candidate.text, username)
    return record


# --------------------------------------------------------------------------
# THE COMPARISON
# --------------------------------------------------------------------------

def _against(pairs: list[tuple[str, str]]) -> dict:
    """One judge against the owner's labels: `pairs` is (its label, the
    owner's label) for every labelled event."""
    found = sum(1 for mine, truth in pairs if truth == "drinking" and mine == "drinking")
    drinks = sum(1 for _mine, truth in pairs if truth == "drinking")
    alarms = sum(1 for mine, truth in pairs if truth != "drinking" and mine == "drinking")
    right = sum(1 for mine, truth in pairs if mine == truth)
    return {"found": found, "missed": drinks - found, "false_alarms": alarms,
            "right": right, "right_pct": 100.0 * right / len(pairs) if pairs else None,
            "found_pct": 100.0 * found / drinks if drinks else None}


def compare(conn: sqlite3.Connection, candidate: Candidate, blind_only: bool = False) -> dict:
    """Production against the candidate on the events both have judged.

    Production's side is the verdict the product uses for the event (its
    newest usable production verdict), whichever configuration gave it; the
    configurations found are listed in "production_configs". With
    `blind_only`, only labels the owner gave without seeing a model's answer
    count as the truth: a label made next to production's verdict leans
    towards agreeing with it.
    """
    rows = conn.execute(
        """SELECT e.id, e.start_ts, e.end_ts,
                  p.label AS prod, p.latency_ms AS prod_ms, p.confidence AS prod_conf,
                  p.model AS prod_model, p.prompt_id AS prod_prompt, p.thinking AS prod_thinking,
                  s.label AS cand, s.error AS cand_error, s.latency_ms AS cand_ms,
                  s.confidence AS cand_conf, s.note AS cand_note,
                  l.label AS human, l.source AS human_source
           FROM judgments s
           JOIN (SELECT MAX(id) AS id FROM judgments
                 WHERE run = :run AND model = :model AND prompt_id = :prompt
                   AND thinking = :thinking
                 GROUP BY event_id) newest ON newest.id = s.id
           JOIN events e ON e.id = s.event_id
           JOIN event_verdict p ON p.event_id = e.id
           LEFT JOIN labels l ON l.event_id = e.id
           ORDER BY e.start_ts DESC, e.id DESC""", candidate.params()).fetchall()

    both = [r for r in rows if r["cand_error"] is None and r["cand"] is not None]
    failed = [r for r in rows if r["cand_error"] is not None]
    matrix = {p: {c: 0 for c in core.LABELS} for p in core.LABELS}
    for r in both:
        matrix[r["prod"]][r["cand"]] += 1
    agree = sum(1 for r in both if r["prod"] == r["cand"])
    differ = [r for r in both if r["prod"] != r["cand"]]

    labelled = [r for r in both if r["human"] is not None
                and (not blind_only or r["human_source"] == "blind")]
    drinks = sum(1 for r in labelled if r["human"] == "drinking")
    # Where the two disagree and the owner has said what it was: who was right?
    split = {"production": 0, "candidate": 0, "neither": 0}
    for r in labelled:
        if r["prod"] != r["cand"]:
            split["production" if r["prod"] == r["human"] else
                  "candidate" if r["cand"] == r["human"] else "neither"] += 1

    configs: dict[tuple, int] = {}
    for r in both:
        key = (r["prod_model"], r["prod_prompt"], bool(r["prod_thinking"]))
        configs[key] = configs.get(key, 0) + 1

    n = len(both)
    warnings = []
    if n == 0:
        pass  # the page says there is nothing to compare yet
    elif n < MIN_COMPARED:
        warnings.append(f"Only {n} event{'s' if n != 1 else ''} judged by both so far. That is "
                        "too few to say which of the two is better.")
    if n and not labelled:
        warnings.append("None of these events has a label from you"
                        + (" that was given blind" if blind_only else "")
                        + ", so there is nothing to say which of the two is right. "
                        "Agreement only shows how alike they are.")
    elif labelled and drinks < MIN_LABELLED_DRINKS:
        warnings.append(
            (f"Only {drinks} of the labelled events show drinking" if drinks
             else "None of the labelled events shows drinking")
            + (f": one event more or less moves the share found by {100 / drinks:.0f} points. "
               if drinks else ". ")
            + "Found and missed cannot tell the two apart yet.")

    return {
        "n": n, "judged": len(rows), "failed": len(failed),
        "failures": [{"id": r["id"], "start_ts": r["start_ts"], "error": r["cand_error"]}
                     for r in failed[:20]],
        "agree": agree, "agree_pct": 100.0 * agree / n if n else None,
        "matrix": matrix,
        "by_label": {"production": {k: sum(matrix[k].values()) for k in core.LABELS},
                     "candidate": {k: sum(matrix[p][k] for p in core.LABELS)
                                   for k in core.LABELS}},
        "drinking": {"both": matrix["drinking"]["drinking"],
                     "production_only": sum(1 for r in differ if r["prod"] == "drinking"),
                     "candidate_only": sum(1 for r in differ if r["cand"] == "drinking")},
        "truth": {
            "n": len(labelled), "drinks": drinks, "blind_only": blind_only,
            "blind": sum(1 for r in both if r["human_source"] == "blind"),
            "review": sum(1 for r in both if r["human_source"] == "review"),
            "production": _against([(r["prod"], r["human"]) for r in labelled]),
            "candidate": _against([(r["cand"], r["human"]) for r in labelled]),
            "split": split, "split_n": sum(split.values()),
        },
        "latency": {
            "production_ms": statistics.median(r["prod_ms"] for r in both) if both else None,
            "candidate_ms": statistics.median(r["cand_ms"] for r in both) if both else None,
        },
        "n_disagreements": len(differ),
        "disagreements": [
            {"id": r["id"], "start_ts": r["start_ts"], "duration_s": r["end_ts"] - r["start_ts"],
             "production": r["prod"], "candidate": r["cand"], "human": r["human"],
             "human_source": r["human_source"], "note": r["cand_note"],
             "right": None if r["human"] is None else
             "production" if r["prod"] == r["human"] else
             "candidate" if r["cand"] == r["human"] else "neither"}
            for r in differ[:DISAGREEMENTS_SHOWN]],
        "production_configs": [
            {"model": k[0], "prompt": k[1], "thinking": k[2], "n": v}
            for k, v in sorted(configs.items(), key=lambda kv: -kv[1])],
        "warnings": warnings,
    }
