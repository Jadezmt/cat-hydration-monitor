"""Runs the grid: every labelled event through every configuration.

Each verdict is stored as soon as it arrives, under the run id, so a run can be
stopped at any point and resumed by running the same command again.

Latency is meant to be the steady state a production worker would see, so
before a configuration is timed it gets one discarded call that goes through
the judge itself. That call loads the model with the judge's own options, runs
the vision encoder once and fills the prompt cache for that prompt. Before
every timed call the server is asked whether the model is still in memory; if
it was evicted or expired, the configuration is warmed again first.

Which failures are the model's is read from the first word of Verdict.error
(see polo.judge): "network" and "no_frames" say nothing about the model, so
such a verdict is never stored. Everything else (timeout, http, truncated,
invalid_json, bad_label) is a result and is stored as a failure.
"""

from __future__ import annotations

import hashlib
import inspect
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Callable

from .. import config as settings
from .data import Config, Event, check_run_id, get_meta, put_meta
from .ollama import Ollama, canonical


class RunStopped(RuntimeError):
    """The run cannot go on (server gone, or the run id is not safe to extend)."""


@dataclass
class Summary:
    judged: int = 0
    failed: int = 0
    already_stored: int = 0
    reloads: int = 0
    missing_frames: list[str] = field(default_factory=list)   # event paths, never judged


def error_kind(error: str | None) -> str | None:
    """The first word of a Verdict.error, e.g. "timeout"."""
    return error.split(":", 1)[0].strip() if error else None


def has_frames(event_dir: Path) -> bool:
    return event_dir.is_dir() and any(event_dir.glob("*.jpg"))


def stored_cells(conn: sqlite3.Connection, run: str, *, retry_errors: bool) -> set:
    """(event id, configuration) pairs that need no more work. A failed verdict
    is a result too and is not retried unless asked."""
    where = "AND error IS NULL AND label IS NOT NULL" if retry_errors else ""
    return {(r["event_id"], Config(r["model"], r["prompt_id"], bool(r["thinking"])))
            for r in conn.execute(
                "SELECT DISTINCT event_id, model, prompt_id, thinking FROM judgments "
                f"WHERE run = ? {where}", (run,))}


def judge_fingerprint(judge: Callable) -> str | None:
    """Short hash of the file the judge lives in, to notice prompts or parsing
    changing between two sessions of the same run."""
    try:
        return hashlib.sha256(Path(inspect.getsourcefile(judge)).read_bytes()).hexdigest()[:12]
    except (TypeError, OSError):
        return None


def prepare_meta(conn: sqlite3.Connection, run: str, *, server: Ollama | None, models: list[str],
                 timeout_s: float, ollama_url: str, fingerprint: str | None,
                 facts: dict | None = None) -> dict:
    """Records what a run was made with, and refuses to extend a run with
    something that would make its rows incomparable."""
    meta = get_meta(conn, run)
    meta.setdefault("created_ts", time.time())
    for key, value in (facts or {}).items():
        meta.setdefault(key, {}).update(value)
    if meta.setdefault("timeout_s", timeout_s) != timeout_s:
        raise RunStopped(f"run {run!r} was started with a timeout of {meta['timeout_s']:g} s; "
                         "a different timeout changes what counts as a failure. "
                         "Use the same timeout or a new --run id.")
    if fingerprint and fingerprint not in meta.setdefault("judge_fingerprints", []):
        meta["judge_fingerprints"].append(fingerprint)
    if server is not None:
        version = server.version()
        installed = server.models() if version else None
        if installed is None:
            raise RunStopped(f"Ollama at {ollama_url} cannot be reached.")
        meta["ollama_url"], meta["ollama_version"] = ollama_url, version
        for model in models:
            facts = installed.get(canonical(model))
            if facts is None:
                raise RunStopped(f"Ollama at {ollama_url} has no model {model!r} "
                                 f"(it has: {', '.join(sorted(installed)) or 'none'}).")
            known = meta.setdefault("models", {}).setdefault(model, facts)
            if known.get("digest") != facts.get("digest"):
                raise RunStopped(f"{model} on the server is not the download run {run!r} "
                                 "started with (the digest changed). Use a new --run id.")
    put_meta(conn, run, meta)
    return meta


def run_grid(conn: sqlite3.Connection, *, run: str, events: list[Event], configs: list[Config],
             data_dir: Path, judge: Callable | None = None, save: Callable | None = None,
             load: Callable | None = None, server: Ollama | None = None,
             ollama_url: str = settings.OLLAMA_URL, timeout_s: float = 120.0,
             retry_errors: bool = False, facts: dict | None = None,
             outage_wait_s: float = 1800.0, say: Callable[[str], None] = print,
             progress: Callable[[str], None] = lambda text: None,
             sleep: Callable[[float], None] = time.sleep) -> Summary:
    """Judges every event with every configuration that has no stored verdict
    for this run yet.

    `judge`, `save` and `load` default to polo.judge's judge_event,
    save_verdict and warm_up. `load(model, ollama_url, timeout_s)` loads a
    model with the judge's settings and is only used to time a load when the
    model happens not to be in memory. `server` is the Ollama client used for
    warm-state checks and memory readings; without one (tests with a fake
    judge) those are skipped. `facts` is merged into the run's stored facts.
    """
    check_run_id(run)
    if judge is None or save is None:
        from .. import judge as judge_module
        judge = judge or judge_module.judge_event
        save = save or judge_module.save_verdict
        # warm_up is not part of the agreed interface, so it may be absent.
        load = load or getattr(judge_module, "warm_up", None)

    summary = Summary()
    usable = []
    for event in events:
        if has_frames(data_dir / event.path):
            usable.append(event)
        else:
            summary.missing_frames.append(event.path)
    if summary.missing_frames:
        say(f"{len(summary.missing_frames)} labelled events have no frames under {data_dir} and "
            "are left out (run scripts/pull_eval_data.sh): "
            + ", ".join(summary.missing_frames[:5])
            + (" ..." if len(summary.missing_frames) > 5 else ""))

    meta = prepare_meta(conn, run, server=server, models=sorted({c.model for c in configs}),
                        timeout_s=timeout_s, ollama_url=ollama_url,
                        fingerprint=judge_fingerprint(judge), facts=facts)
    done = stored_cells(conn, run, retry_errors=retry_errors)
    plan = [(c, [e for e in usable if (e.id, c) not in done]) for c in configs]
    total = sum(len(todo) for _, todo in plan)
    summary.already_stored = len(configs) * len(usable) - total
    say(f"run {run!r}: {len(configs)} configurations x {len(usable)} events; "
        f"{summary.already_stored} verdicts already stored, {total} to go")

    def call(cfg: Config, event: Event):
        return judge(data_dir / event.path, model=cfg.model, prompt_id=cfg.prompt_id,
                     thinking=cfg.thinking, ollama_url=ollama_url, timeout_s=timeout_s)

    def wait_for_server() -> None:
        say(f"Ollama at {ollama_url} stopped answering; waiting up to "
            f"{outage_wait_s / 60:.0f} min for it to come back")
        waited = 0.0
        while waited < outage_wait_s:
            sleep(30.0)
            waited += 30.0
            if server.version() is not None:
                say("Ollama is back")
                return
        raise RunStopped(f"Ollama at {ollama_url} did not come back. Nothing was stored for the "
                         "event in progress; run the same command again to resume.")

    def attempt(cfg: Config, event: Event, *, timed: bool):
        # A verdict that failed because the server could not be reached says
        # nothing about the model, so it is not kept: wait for the server, warm
        # up again, repeat the event.
        for _ in range(3):
            verdict = call(cfg, event)
            kind = error_kind(verdict.error)
            down = server is not None and kind is not None and server.version() is None
            if kind != "network" and not down:
                return verdict
            if down:
                wait_for_server()
            if timed:
                warm(cfg, event)
        raise RunStopped(f"Calls to {ollama_url} keep failing ({verdict.error}) although the "
                         "server answers. Nothing was stored for the event in progress; run the "
                         "same command again to resume.")

    def warm(cfg: Config, before: Event):
        # Warm on a different event from the one timed next: repeating the same
        # frames would let the server reuse its prompt cache for the timed call.
        others = [e for e in usable if e.id != before.id]
        return attempt(cfg, others[-1] if others else before, timed=False)

    started = time.monotonic()
    finished = 0
    for number, (cfg, todo) in enumerate(plan, start=1):
        if not todo:
            continue
        say(f"[{number}/{len(plan)}] {cfg.name}: {len(todo)} events")
        name = canonical(cfg.model)
        if server is not None:
            in_memory = server.loaded()
            if load is not None and in_memory is not None and name not in in_memory:
                # A chance to time a load on its own: the model is not in memory.
                began = time.monotonic()
                if load(cfg.model, ollama_url, timeout_s) is None:
                    meta.setdefault("load_ms", {}).setdefault(cfg.model, []).append(
                        round((time.monotonic() - began) * 1000))
            warm(cfg, todo[0])
            in_memory = server.loaded() or {}
            if name in in_memory:
                meta.setdefault("memory", {})[cfg.name] = {
                    "model": cfg.model, **in_memory[name],
                    "also_loaded": sorted(set(in_memory) - {name}), "ts": time.time()}
            put_meta(conn, run, meta)
        latencies, failures = [], 0
        for index, event in enumerate(todo, start=1):
            if server is not None:
                loaded = server.loaded()
                if loaded is not None and name not in loaded:
                    summary.reloads += 1
                    warm(cfg, event)
            verdict = attempt(cfg, event, timed=True)
            if error_kind(verdict.error) == "no_frames":
                # The folder is the problem, not the model.
                summary.missing_frames.append(event.path)
                say(f"  {event.path}: {verdict.error}; left out")
                total -= 1
                continue
            save(conn, event.id, verdict, run)
            conn.commit()
            finished += 1
            summary.judged += 1
            latencies.append(verdict.latency_ms)
            if verdict.error or verdict.label is None:
                failures += 1
                summary.failed += 1
            per_cell = (time.monotonic() - started) / finished
            progress(f"  {index}/{len(todo)}  {verdict.label or 'FAILED'}  "
                     f"{verdict.latency_ms / 1000:.1f} s  |  all: {finished}/{total}, "
                     f"about {(total - finished) * per_cell / 60:.0f} min left")
        if latencies:
            say(f"  stored {len(latencies)} verdicts, {failures} failed, "
                f"median {median(latencies) / 1000:.2f} s")
    if summary.reloads:
        meta["reloads"] = meta.get("reloads", 0) + summary.reloads
        put_meta(conn, run, meta)
    return summary
