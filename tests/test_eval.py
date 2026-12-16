"""Tests for the model comparison harness (polo/eval).

Everything runs on a synthetic database with a fake judge whose answers are
written out below, so every expected number can be worked out by hand.
"""

import csv
import itertools
import json
import sqlite3
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import pytest

import polo
from polo import db
from polo.core import Verdict
from polo.eval import __main__ as cli
from polo.eval import data, metrics, pi_snapshot, report, runner, stats
from polo.eval.data import Config

A = Config("small:1", "plain", False)
B = Config("big:1", "plain", False)

# The hand-worked scenario: ten 20-second events over two days.
#   name: (start, label, label span)
EVENTS = {
    "e1": ("2026-12-08T10:00:00", "drinking", (2.0, 12.0)),
    "e2": ("2026-12-08T11:00:00", "drinking", (0.0, 8.0)),
    "e3": ("2026-12-08T12:00:00", "drinking", None),
    "e4": ("2026-12-08T13:00:00", "drinking", (1.0, 5.0)),
    "e5": ("2026-12-08T23:59:59", "sniffing", None),
    "e6": ("2026-12-09T00:00:00", "sniffing", None),
    "e7": ("2026-12-09T09:00:00", "other", None),
    "e8": ("2026-12-09T10:00:00", "other", None),
    "e9": ("2026-12-09T11:00:00", "no_cat", None),
    "e10": ("2026-12-09T12:00:00", "no_cat", None),
}
#   name: (answer, verdict span, latency ms); "ERR" is a reply that is not JSON
ANSWERS_A = {
    "e1": ("drinking", (3.0, 9.0), 100),
    "e2": ("drinking", (0.0, 30.0), 200),    # runs past the event's 20 s: clamped
    "e3": ("drinking", (5.0, 10.0), 300),
    "e4": ("sniffing", None, 400),           # a missed drink
    "e5": ("drinking", None, 500),           # an invented drink
    "e6": ("sniffing", None, 600),
    "e7": ("other", None, 700),
    "e8": ("ERR", None, 800),
    "e9": ("no_cat", None, 900),
    "e10": ("no_cat", None, 1000),
}
ANSWERS_B = {name: (answer, None, 50) for name, answer in {
    "e1": "drinking", "e2": "sniffing", "e3": "other", "e4": "sniffing", "e5": "sniffing",
    "e6": "sniffing", "e7": "other", "e8": "other", "e9": "no_cat", "e10": "drinking"}.items()}


class World:
    """A temporary data directory and evaluation database."""

    def __init__(self, tmp_path: Path):
        self.data_dir = tmp_path / "data"
        self.conn = db.connect(self.data_dir / "eval.db")
        self.paths: dict[str, str] = {}      # event name -> path
        self.ids: dict[str, int] = {}

    def add(self, name, start, label=None, span=None, *, source="blind", length=20.0,
            frames=True, conn=None):
        conn = conn or self.conn
        started = datetime.fromisoformat(start + "-08:00")
        path = f"events/{start[:10]}/{start[11:].replace(':', '')}"
        cur = conn.execute(
            "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
            "ingested_at) VALUES(?,?,?,?,?,?,?,?)",
            (path, started.isoformat(), "", started.timestamp(), started.timestamp() + length,
             1, "[]", time.time()))
        if label:
            conn.execute(
                "INSERT INTO labels(event_id, label, drink_start_s, drink_end_s, source, "
                "updated_ts) VALUES(?,?,?,?,?,?)",
                (cur.lastrowid, label, *(span or (None, None)), source, time.time()))
        conn.commit()
        if frames:
            (self.data_dir / path).mkdir(parents=True, exist_ok=True)
            (self.data_dir / path / "f_0000.jpg").write_bytes(b"jpg")
        self.paths[name], self.ids[name] = path, cur.lastrowid
        return cur.lastrowid

    def add_scenario(self):
        for name, (start, label, span) in EVENTS.items():
            self.add(name, start, label, span)
        return self

    def events(self, **kwargs):
        return data.labelled_events(self.conn, **kwargs)

    def rows(self, run="r"):
        return self.conn.execute("SELECT * FROM judgments WHERE run = ? ORDER BY id",
                                 (run,)).fetchall()

    def run(self, judge, configs=(A, B), *, events=None, run="r", **kwargs):
        return runner.run_grid(
            self.conn, run=run, events=self.events() if events is None else events,
            configs=list(configs), data_dir=self.data_dir, judge=judge, save=save_verdict,
            say=lambda text: None, **kwargs)


class FakeJudge:
    """Stands in for polo.judge.judge_event: answers from a table."""

    def __init__(self, world: World, answers: dict[Config, dict], *, stop_after=None,
                 server=None):
        self.names = {path: name for name, path in world.paths.items()}
        self.root = world.data_dir
        self.answers = answers
        self.calls: list[tuple[Config, str]] = []
        self.stop_after = stop_after
        self.server = server

    def __call__(self, event_dir, *, model, prompt_id=None, thinking=False, ollama_url="",
                 timeout_s=120.0):
        config = Config(model, prompt_id, thinking)
        name = self.names[str(Path(event_dir).relative_to(self.root))]
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise KeyboardInterrupt
        self.calls.append((config, name))
        verdict = Verdict(model=model, prompt_id=prompt_id, thinking=thinking)
        if self.server is not None:
            if not self.server.up:
                verdict.error = "network: ConnectError: connection refused"
                return verdict
            self.server.memory = {model: {"bytes": 4000, "vram_bytes": 4000,
                                          "context_length": 8192}}
        answer, span, verdict.latency_ms = self.answers[config][name]
        if answer == "ERR":
            verdict.error, verdict.raw = "invalid_json: I think the cat is", "I think the cat is"
        elif ":" in answer:                 # any other error, spelled out
            verdict.error = answer
        else:
            verdict.label = answer
            verdict.drink_start_s, verdict.drink_end_s = span or (None, None)
        return verdict


class FakeServer:
    """Stands in for the Ollama client: one model in memory at a time."""

    def __init__(self):
        self.up = True
        self.memory: dict[str, dict] = {}
        self.digests = {"small:1": "aaa", "big:1": "bbb"}

    def version(self):
        return "0.0.0" if self.up else None

    def models(self):
        return {m: {"digest": d, "file_bytes": 1000, "parameter_size": "1B",
                    "quantization": "Q8_0" if m == "small:1" else "Q4_K_M"}
                for m, d in self.digests.items()}

    def loaded(self):
        return dict(self.memory) if self.up else None


def save_verdict(conn, event_id, verdict, run):
    """What polo.judge.save_verdict does, as far as the harness relies on it."""
    cur = conn.execute(
        "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, drink_start_s, "
        "drink_end_s, latency_ms, raw, error, created_ts) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (event_id, run, verdict.model, verdict.prompt_id, int(verdict.thinking), verdict.label,
         verdict.drink_start_s, verdict.drink_end_s, verdict.latency_ms, verdict.raw,
         verdict.error, time.time()))
    conn.commit()
    return cur.lastrowid


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


@pytest.fixture
def scored(world):
    """The scenario, fully judged by A and B."""
    world.add_scenario()
    world.run(FakeJudge(world, {A: ANSWERS_A, B: ANSWERS_B}))
    return world


def result_for(rep, config):
    return next(r for r in rep.results if r.config == config)


# ------------------------------------------------------- metrics, by hand

def test_metrics_match_hand_calculation(scored):
    rep = report.build(scored.conn, "r", split="all")
    a = result_for(rep, A)
    # Drinking: e1-e3 found, e4 missed, e5 invented.
    assert (a.tp, a.fp, a.fn, a.tn) == (3, 1, 1, 5)
    assert a.precision == pytest.approx(3 / 4)
    assert a.recall == pytest.approx(3 / 4)
    assert a.f1 == pytest.approx(6 / 8)
    # Right on e1 e2 e3 e6 e7 e9 e10; wrong on e4 e5; e8 failed.
    assert (a.n, a.n_correct, a.n_failed) == (10, 7, 1)
    assert a.accuracy == pytest.approx(0.7)
    assert a.failed_share == pytest.approx(0.1)
    assert a.support == {"drinking": 4, "sniffing": 2, "other": 2, "no_cat": 2}
    assert a.confusion == {
        "drinking": {"drinking": 3, "sniffing": 1, "other": 0, "no_cat": 0, "failed": 0},
        "sniffing": {"drinking": 1, "sniffing": 1, "other": 0, "no_cat": 0, "failed": 0},
        "other": {"drinking": 0, "sniffing": 0, "other": 1, "no_cat": 0, "failed": 1},
        "no_cat": {"drinking": 0, "sniffing": 0, "other": 0, "no_cat": 2, "failed": 0},
    }
    # Latencies 100..1000 ms: the median is between the 5th and 6th, and the
    # nearest-rank 95th percentile of ten values is the largest.
    assert a.latency_median_ms == 550
    assert a.latency_p95_ms == 1000

    b = result_for(rep, B)
    assert (b.tp, b.fp, b.fn, b.tn) == (1, 1, 3, 5)
    assert b.precision == pytest.approx(1 / 2)
    assert b.recall == pytest.approx(1 / 4)
    assert b.f1 == pytest.approx(2 / 6)
    assert b.accuracy == pytest.approx(0.6)
    assert b.n_failed == 0
    assert b.latency_median_ms == 50


def test_failed_verdicts_are_failures_not_dropped(world):
    # One drinking event, and the only verdict for it fails.
    world.add("e1", "2026-12-08T10:00:00", "drinking")
    world.add("e2", "2026-12-08T11:00:00", "other")
    world.run(FakeJudge(world, {A: {"e1": ("ERR", None, 10), "e2": ("other", None, 10)}}), [A])
    row = world.rows()[0]
    assert row["label"] is None and row["error"] == "invalid_json: I think the cat is"
    a = result_for(report.build(world.conn, "r", split="all"), A)
    assert a.n == 2                       # still in the denominator
    assert a.n_failed == 1 and a.failed_share == 0.5
    assert a.accuracy == 0.5              # counted as wrong
    assert (a.tp, a.fn) == (0, 1)         # and as a missed drink
    assert a.recall == 0.0 and a.f1 == 0.0
    assert a.precision is None            # nothing was judged drinking
    assert a.confusion["drinking"]["failed"] == 1


def test_failures_are_broken_down_by_kind(world, tmp_path):
    for i in range(4):
        world.add(f"e{i}", f"2026-12-08T10:0{i}:00", "drinking")
    world.run(FakeJudge(world, {A: {
        "e0": ("ERR", None, 10), "e1": ("timeout: no reply in 120 s", None, 120000),
        "e2": ("invalid_json: {", None, 10), "e3": ("drinking", None, 10)}}), [A])
    rep = report.build(world.conn, "r", split="all")
    a = result_for(rep, A)
    assert a.failure_kinds == {"invalid_json": 2, "timeout": 1}
    assert (a.n_failed, a.fn, a.tp) == (3, 3, 1)
    # A timeout costs its full time, and that time is in the latency numbers.
    assert a.latency_p95_ms == 120000
    assert "Failed replies: 3/4 (75.0%): 2 invalid_json, 1 timeout" in report.markdown(rep)
    with (report.write(rep, tmp_path / "out")[1]).open() as f:
        assert next(csv.DictReader(f))["failure_kinds"] == "invalid_json=2;timeout=1"


def test_drinking_seconds_by_hand(scored):
    rep = report.build(scored.conn, "r", split="all")
    a = result_for(rep, A)
    # Both carry a span only on e1 (label 10 s, verdict 6 s: -4) and e2 (label
    # 8 s, verdict 0..30 clamped to the 20 s event: +12).
    assert a.span_n == 2
    assert a.span_mae_s == pytest.approx(8.0)
    assert a.span_bias_s == pytest.approx(4.0)
    day1, day2 = a.daily
    # Labelled: 10 + 8 + 20 (e3, no span: whole event) + 4 = 42 s.
    # Model: 6 + 20 + 5 + 0 (e4 missed) + 20 (e5 invented, no span) = 51 s.
    assert (day1["day"], day1["n_events"]) == ("2026-12-08", 5)
    assert day1["true_drink_s"] == pytest.approx(42.0)
    assert day1["pred_drink_s"] == pytest.approx(51.0)
    assert day1["drink_error_s"] == pytest.approx(9.0)
    assert (day1["n_both_spans"], day1["true_span_s"], day1["pred_span_s"]) == (2, 18.0, 26.0)
    assert day1["span_error_s"] == pytest.approx(8.0)
    assert (day2["day"], day2["true_drink_s"], day2["pred_drink_s"]) == ("2026-12-09", 0.0, 0.0)
    assert day2["span_error_s"] is None   # no event that day has both spans
    assert a.daily_mae_s == pytest.approx(4.5)

    b = result_for(rep, B)
    assert b.span_n == 0 and b.span_mae_s is None and b.span_bias_s is None
    # Day 1: 42 s labelled, e1 only (20 s) found. Day 2: e10 invented (20 s).
    assert [d["drink_error_s"] for d in b.daily] == [pytest.approx(-22.0), pytest.approx(20.0)]
    assert b.daily_mae_s == pytest.approx(21.0)


def test_wilson_interval_by_hand():
    # 8 of 10 with z = 1.95996: centre (0.8 + z^2/20) / (1 + z^2/10) = 0.71674,
    # half-width z * sqrt(0.016 + z^2/400) / (1 + z^2/10) = 0.22658.
    low, high = metrics.wilson(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)
    # At 10 of 10 it does not collapse to a point, unlike p +/- z*sqrt(p(1-p)/n).
    low, high = metrics.wilson(10, 10)
    assert low == pytest.approx(0.7225, abs=1e-4) and high == 1.0
    assert metrics.wilson(0, 0) is None


def test_percentile_is_nearest_rank():
    assert metrics.percentile(range(1, 101), 0.95) == 95
    assert metrics.percentile([3, 1, 2], 0.95) == 3
    assert metrics.percentile([7], 0.5) == 7
    assert metrics.percentile([], 0.95) is None


# ------------------------------------------------------------ uncertainty

def bits(world_events, answers):
    truth = [label == "drinking" for _, label, _ in world_events.values()]
    says = [answers[name][0] == "drinking" for name in world_events]
    return truth, says


def test_randomization_test_by_hand():
    truth, a = bits(EVENTS, ANSWERS_A)
    _, b = bits(EVENTS, ANSWERS_B)
    # A and B agree on e1 (both drinking, a hit), e4 (both miss it) and the
    # quiet events. They disagree on e2, e3 (true drinks, only A says drinking),
    # e5 (not a drink, only A says drinking) and e10 (not a drink, only B does).
    # Swapping answers on those four gives 16 equally likely outcomes. With k1 =
    # how many of e2/e3 A calls drinking and k0 = how many of e5/e10 it does:
    #   F1(A) = 2(1+k1) / (5+k1+k0),  F1(B) = 2(3-k1) / (9-k1-k0)
    # Observed (k1=2, k0=1): 6/8 - 2/6 = 5/12. At least that far apart:
    #   k1=0,k0=1: 2/6-6/8 (2 ways)   k1=0,k0=2: 2/7-6/7 (1 way)
    #   k1=2,k0=0: 6/7-2/7 (1 way)    k1=2,k0=1: 6/8-2/6 (2 ways)
    # so p = 6/16.
    assert stats.randomization_test_f1(truth, a, b) == pytest.approx(6 / 16)
    assert stats.randomization_test_f1(truth, b, a) == pytest.approx(6 / 16)
    assert stats.randomization_test_f1(truth, a, a) == 1.0
    assert stats.randomization_test_f1([False] * 5, [True] * 5, [False] * 5) is None


def test_randomization_test_matches_brute_force():
    """The (k1, k0) shortcut against literally trying every swap."""
    truth = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1]
    a = [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0]
    b = [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1]

    def f1(says):
        # F1 written the other way round: 2 * hits / (true drinks + drinking verdicts).
        return 2 * sum(t and s for t, s in zip(truth, says)) / (sum(truth) + sum(says))

    observed = abs(f1(a) - f1(b))
    hits = 0
    for swaps in itertools.product((False, True), repeat=len(truth)):
        x = [bi if s else ai for ai, bi, s in zip(a, b, swaps)]
        y = [ai if s else bi for ai, bi, s in zip(a, b, swaps)]
        hits += abs(f1(x) - f1(y)) >= observed - 1e-12
    expected = hits / 2 ** len(truth)
    assert 0 < expected < 1
    assert stats.randomization_test_f1([bool(t) for t in truth], [bool(v) for v in a],
                                       [bool(v) for v in b]) == pytest.approx(expected)


def test_mcnemar_by_hand():
    # 1 against 6 discordant: 2 * (C(7,0) + C(7,1)) / 2^7 = 16/128.
    a = [True] * 1 + [False] * 6 + [True] * 5
    b = [False] * 1 + [True] * 6 + [True] * 5
    assert stats.mcnemar_exact(a, b) == (1, 6, pytest.approx(0.125))
    assert stats.mcnemar_exact([True, False], [True, False]) == (0, 0, 1.0)


def test_bootstrap_interval_properties():
    truth, says = bits(EVENTS, ANSWERS_A)
    low, high = stats.bootstrap_f1(truth, says, rounds=500, seed=1)
    assert 0 <= low <= 0.75 <= high <= 1 and low < high
    assert stats.bootstrap_f1(truth, says, rounds=500, seed=1) == (low, high)   # reproducible
    assert stats.bootstrap_f1([False] * 6, [True] * 6) is None                  # no drinking
    # The paired interval for A minus B contains the observed 5/12.
    _, says_b = bits(EVENTS, ANSWERS_B)
    low, high = stats.bootstrap_f1_difference(truth, says, says_b, rounds=500, seed=1)
    assert low <= 5 / 12 <= high
    assert stats.bootstrap_f1_difference(truth, says, says, rounds=200) == (0.0, 0.0)


def test_comparison_and_decision_rule(scored):
    rep = report.build(scored.conn, "r", split="all")
    # One configuration per model, so each model's choice is that one.
    assert {m: c.pick.config for m, c in rep.per_model.items()} == {"small:1": A, "big:1": B}
    (pair,) = rep.final.comparisons
    assert (pair.a, pair.b, pair.n) == (A, B, 10)
    assert pair.difference == pytest.approx(5 / 12)
    assert pair.p_f1 == pytest.approx(0.375)
    # Only A right on e2 e3 e10; only B right on e5 e8: 3 against 2, p = 1.
    assert (pair.only_a_correct, pair.only_b_correct, pair.p_accuracy) == (3, 2, 1.0)
    assert pair.distinguishable is False
    # A has the higher F1 (0.75 against 0.33), but at ten events the two cannot
    # be told apart, so the faster one (B: 50 ms against 550 ms) wins.
    assert rep.final.top.config == A and rep.final.pick.config == B
    assert [r.config for r in rep.final.tied] == [A, B]
    text = report.markdown(rep)
    assert f"**{B.name}**" in text
    assert "small:1 and big:1 cannot be told apart on accuracy, so the faster, big:1, wins" in text
    assert "F1 difference +0.42 (95% interval" in text and "p = 0.375" in text


def test_decision_rule_prefers_accuracy_when_the_difference_is_real(world):
    # Twelve drinks and four others. A finds every drink but is slow; B finds
    # none and is fast. The only swaps as extreme as that are "all" and "none":
    # p = 2 / 2^12.
    for i in range(16):
        world.add(f"e{i}", f"2026-12-08T10:{i:02d}:00", "drinking" if i < 12 else "other")
    names = list(world.paths)
    world.run(FakeJudge(world, {
        A: {n: ("drinking" if i < 12 else "other", None, 9000) for i, n in enumerate(names)},
        B: {n: ("other", None, 10) for n in names}}))
    rep = report.build(world.conn, "r", split="all")
    (pair,) = rep.final.comparisons
    assert pair.p_f1 == pytest.approx(2 / 4096)
    assert pair.distinguishable is True
    assert rep.final.pick.config == A and rep.final.tied == [rep.final.pick]
    assert "the more accurate model, small:1, wins" in report.markdown(rep)
    # B never says drinking: precision undefined, recall and F1 a real zero.
    b = result_for(rep, B)
    assert b.precision is None and b.recall == 0.0 and b.f1 == 0.0


def test_rule_is_applied_within_each_model_before_comparing_models(world):
    # small:1 has three settings. "plain" finds 11 of 12 drinks slowly, "quick"
    # finds 10 quickly (one disagreement with plain: p = 1, a tie, so the
    # faster is chosen), "bad" finds none (p = 2/2^11 against plain: really
    # worse, however fast). big:1 has one setting that finds all 12.
    for i in range(16):
        world.add(f"e{i}", f"2026-12-08T10:{i:02d}:00", "drinking" if i < 12 else "other")
    names = list(world.paths)
    quick, bad = Config("small:1", "quick", False), Config("small:1", "bad", False)

    def finds(n_found, ms):
        return {n: ("drinking" if i < n_found else "other", None, ms)
                for i, n in enumerate(names)}

    world.run(FakeJudge(world, {A: finds(11, 5000), quick: finds(10, 100), bad: finds(0, 1),
                                B: finds(12, 3000)}), [A, quick, bad, B])
    rep = report.build(world.conn, "r", split="all")
    small = rep.per_model["small:1"]
    assert small.top.config == A and small.pick.config == quick
    assert [r.config for r in small.tied] == [A, quick]
    by_b = {c.b: c for c in small.comparisons}
    assert by_b[quick].p_f1 == 1.0 and by_b[quick].distinguishable is False
    assert by_b[bad].p_f1 == pytest.approx(2 / 2 ** 11) and by_b[bad].distinguishable is True
    # Between the models: big:1 (F1 1.0) against small:1 at "quick" (10 of 12:
    # F1 20/22). They disagree on two drinks; p = 2/4 = 0.5: a tie, faster wins.
    (pair,) = rep.final.comparisons
    assert (pair.a, pair.b) == (B, quick)
    assert pair.f1_b == pytest.approx(20 / 22) and pair.p_f1 == pytest.approx(0.5)
    assert rep.final.pick.config == quick
    text = report.markdown(rep)
    assert "| small:1 | `quick`, thinking off |" in text
    assert "| big:1 | `plain`, thinking off |" in text and "the only one run on every event" in text
    assert "**Within small:1**" in text and "**Between the models**" in text


# ------------------------------------------------------------------- split

def test_split_boundary(world):
    world.add_scenario()
    with pytest.raises(ValueError, match="no cutoff"):
        world.events(split="dev")
    data.set_cutoff(world.conn, "2026-12-09")
    cutoff = data.get_cutoff(world.conn)
    dev = world.events(split="dev", cutoff=cutoff)
    test = world.events(split="test", cutoff=cutoff)
    # e5 starts at 23:59:59 the day before the cutoff, e6 at 00:00:00 on it.
    assert [e.id for e in dev] == [world.ids[n] for n in ("e1", "e2", "e3", "e4", "e5")]
    assert [e.id for e in test] == [world.ids[n] for n in ("e6", "e7", "e8", "e9", "e10")]
    assert len(world.events(split="all")) == 10
    assert data.split_of("2026-12-08", cutoff) == "dev"
    assert data.split_of("2026-12-09", cutoff) == "test"


def test_report_scores_only_its_split(scored):
    data.set_cutoff(scored.conn, "2026-12-09")
    dev = result_for(report.build(scored.conn, "r", split="dev"), A)
    test = report.build(scored.conn, "r", split="test")
    assert (dev.n, dev.tp, dev.fp, dev.fn) == (5, 3, 1, 1)
    # The test days have no drinking events at all.
    assert result_for(test, A).n == 5
    assert result_for(test, A).f1 is None
    assert test.final is None and "no drinking events" in test.no_choice


def test_moving_the_cutoff_must_be_asked_for_and_is_recorded(world):
    data.set_cutoff(world.conn, "2026-12-09")
    data.set_cutoff(world.conn, "2026-12-09")             # same value: nothing to do
    with pytest.raises(ValueError, match="--change"):
        data.set_cutoff(world.conn, "2026-12-10")
    assert data.get_cutoff(world.conn) == "2026-12-09"
    data.set_cutoff(world.conn, "2026-12-10", change=True)
    assert [h["cutoff"] for h in data.cutoff_history(world.conn)] == ["2026-12-09", "2026-12-10"]
    with pytest.raises(ValueError):
        data.set_cutoff(world.conn, "12/11/2026", change=True)


# ----------------------------------------------------------- label sources

def test_review_labels_are_excluded_by_default(world):
    world.add_scenario()
    world.add("seen", "2026-12-08T15:00:00", "drinking", source="review")
    assert world.ids["seen"] not in [e.id for e in world.events()]
    assert world.ids["seen"] in [e.id for e in world.events(sources=data.ALL_SOURCES)]

    answers = {A: {**ANSWERS_A, "seen": ("drinking", None, 100)}}
    judge = FakeJudge(world, answers)
    world.run(judge, [A])
    assert "seen" not in [name for _, name in judge.calls]     # not even judged

    rep = report.build(world.conn, "r", split="all")
    assert rep.labels_by_source == {"blind": 10, "review": 1}
    assert len(rep.events) == 10 and result_for(rep, A).tp == 3
    text = report.markdown(rep)
    assert "Label sources included: blind (10)" in text
    assert "1 'review' labels were left out" in text

    # Asked for explicitly, the review label is judged, scored, and declared.
    world.run(judge, [A], events=world.events(sources=data.ALL_SOURCES))
    rep = report.build(world.conn, "r", split="all", sources=data.ALL_SOURCES)
    assert len(rep.events) == 11 and result_for(rep, A).tp == 4
    assert "blind (10), review (1)" in report.markdown(rep)
    assert "favour it" in report.markdown(rep)


# ------------------------------------------------------- undefined metrics

def test_class_with_no_examples_is_undefined_not_zero(world, tmp_path):
    # No drinking events at all. A never says drinking; B says it once.
    world.add("e1", "2026-12-08T10:00:00", "sniffing")
    world.add("e2", "2026-12-08T11:00:00", "other")
    world.add("e3", "2026-12-08T12:00:00", "no_cat")
    world.run(FakeJudge(world, {
        A: {"e1": ("sniffing", None, 10), "e2": ("other", None, 10), "e3": ("no_cat", None, 10)},
        B: {"e1": ("drinking", None, 10), "e2": ("other", None, 10), "e3": ("no_cat", None, 10)}}))
    rep = report.build(world.conn, "r", split="all")
    a, b = result_for(rep, A), result_for(rep, B)
    assert a.accuracy == 1.0
    assert a.precision is None and a.recall is None and a.f1 is None and a.f1_ci is None
    assert a.recall_ci is None and a.precision_ci is None
    assert b.precision == 0.0             # one drinking verdict, and it was wrong: a real 0
    assert b.recall is None and b.f1 is None
    assert a.support["drinking"] == 0 and sum(a.confusion["drinking"].values()) == 0
    assert rep.per_model == {} and rep.final is None
    assert "no drinking events" in rep.no_choice

    paths = report.write(rep, tmp_path / "out")
    text = paths[0].read_text()
    assert "Drinking recall and F1: undefined, because this set has no drinking events" in text
    assert "Drinking precision: undefined, because no event was judged drinking" in text
    row_a = next(line for line in text.splitlines() if line.startswith(f"| {A.name} |"))
    assert row_a.split("|")[4:7] == [" undefined ", " undefined ", " undefined "]
    with (tmp_path / "out" / "configs.csv").open() as f:
        rows = {(r["model"], r["prompt_id"]): r for r in csv.DictReader(f)}
    assert rows[("small:1", "plain")]["f1"] == "" and rows[("small:1", "plain")]["recall"] == ""
    assert rows[("big:1", "plain")]["precision"] == "0.0"


def test_report_with_no_events_or_no_verdicts(world, tmp_path):
    rep = report.build(world.conn, "nothing", split="all")
    assert rep.results == [] and rep.final is None
    assert "nothing to recommend" in report.write(rep, tmp_path / "out")[0].read_text()


# ---------------------------------------------------------------- running

def test_resuming_a_half_finished_run(world):
    world.add_scenario()
    stopped = FakeJudge(world, {A: ANSWERS_A, B: ANSWERS_B}, stop_after=13)
    with pytest.raises(KeyboardInterrupt):
        world.run(stopped)
    assert len(world.rows()) == 13         # every verdict before the stop was stored

    judge = FakeJudge(world, {A: ANSWERS_A, B: ANSWERS_B})
    summary = world.run(judge)
    assert (summary.already_stored, summary.judged) == (13, 7)
    assert len(judge.calls) == 7           # only the missing cells were judged
    assert {(c, n) for c, n in judge.calls} == {(B, f"e{i}") for i in range(4, 11)}
    cells = [(r["event_id"], r["model"]) for r in world.rows()]
    assert len(cells) == 20 and len(set(cells)) == 20          # complete, no duplicates

    again = FakeJudge(world, {A: ANSWERS_A, B: ANSWERS_B})
    assert world.run(again).judged == 0 and again.calls == []
    # A stored failure is a result: it is not retried on resume.
    assert sum(r["error"] is not None for r in world.rows()) == 1
    # Another run id starts from nothing and leaves this one alone.
    assert world.run(FakeJudge(world, {A: ANSWERS_A, B: ANSWERS_B}), run="r2").judged == 20
    assert len(world.rows()) == 20


def test_retry_errors_rejudges_only_failures_and_is_declared(scored):
    fixed = {A: {**ANSWERS_A, "e8": ("other", None, 800)}}
    judge = FakeJudge(scored, fixed)
    scored.run(judge, [A], retry_errors=True)
    assert judge.calls == [(A, "e8")]
    rep = report.build(scored.conn, "r", split="all")
    a = result_for(rep, A)
    assert (a.n, a.n_failed, a.n_correct, a.rejudged) == (10, 0, 8, 1)   # the last attempt counts
    assert "1 verdicts were judged again after a failure" in report.markdown(rep)


def test_run_id_cannot_be_production(world):
    world.add_scenario()
    with pytest.raises(ValueError):
        world.run(FakeJudge(world, {A: ANSWERS_A}), [A], run="production")


def test_events_without_frames_are_left_out_and_reported(world):
    world.add("e1", "2026-12-08T10:00:00", "drinking")
    world.add("e2", "2026-12-08T11:00:00", "other", frames=False)
    judge = FakeJudge(world, {A: {"e1": ("drinking", None, 10)}})
    summary = world.run(judge, [A])
    assert summary.missing_frames == [world.paths["e2"]] and summary.judged == 1
    rep = report.build(world.conn, "r", split="all")
    assert len(rep.events) == 2 and len(rep.pool) == 1
    assert "1 labelled events have no verdict from any configuration" in report.markdown(rep)


def test_partial_configurations_are_marked_and_not_recommended(scored):
    c = Config("big:1", "other-prompt", False)
    scored.run(FakeJudge(scored, {c: ANSWERS_B}), [c], events=scored.events()[:4])
    rep = report.build(scored.conn, "r", split="all")
    partial = result_for(rep, c)
    assert (partial.n, partial.n_pool, partial.complete) == (4, 10, False)
    assert rep.per_model["big:1"].comparisons == []      # nothing to compare B with
    assert rep.final.pick.config in (A, B)
    assert "4 of 10 (partial)" in report.markdown(rep)


def test_warm_up_is_not_stored_and_memory_is_recorded(world):
    world.add_scenario()
    server = FakeServer()
    judge = FakeJudge(world, {A: ANSWERS_A, B: ANSWERS_B}, server=server)
    loads = []

    def load(model, ollama_url, timeout_s):
        loads.append(model)
        server.memory = {model: {"bytes": 4000, "vram_bytes": 4000, "context_length": 8192}}

    world.run(judge, server=server, load=load,
              facts={"prompts": {"plain": "one call per event"}})
    # Per configuration: one discarded warm-up call, on a different event from
    # the first timed one, then the ten timed calls.
    assert len(judge.calls) == 22 and len(world.rows()) == 20
    assert judge.calls[0] == (A, "e10") and judge.calls[1] == (A, "e1")
    assert judge.calls[11] == (B, "e10") and judge.calls[12] == (B, "e1")
    meta = data.get_meta(world.conn, "r")
    assert meta["memory"][A.name] == {"model": "small:1", "bytes": 4000, "vram_bytes": 4000,
                                      "context_length": 8192, "also_loaded": [],
                                      "ts": meta["memory"][A.name]["ts"]}
    assert meta["models"]["big:1"]["quantization"] == "Q4_K_M"
    # Neither model was in memory when its turn came, so each load was timed
    # on its own, once, before the warm-up.
    assert loads == ["small:1", "big:1"]
    assert sorted(meta["load_ms"]) == ["big:1", "small:1"]
    assert all(len(times) == 1 for times in meta["load_ms"].values())
    text = report.markdown(report.build(world.conn, "r", split="all"))
    assert "small:1 is 1B at Q8_0" in text and "not the smaller model against the larger" in text
    assert "| `plain` | one call per event |" in text
    assert "(1 measured)" in text


def test_evicted_model_is_warmed_again_before_timing(world):
    world.add_scenario()
    server = FakeServer()
    judge = FakeJudge(world, {A: ANSWERS_A}, server=server)
    original = judge.__call__

    def evicting(event_dir, **kwargs):
        verdict = original(event_dir, **kwargs)
        if len(judge.calls) == 4:         # after the warm-up and three timed calls
            server.memory = {"other:1": {"bytes": 1, "vram_bytes": 1, "context_length": 1}}
        return verdict

    summary = world.run(evicting, [A], server=server)
    assert summary.reloads == 1
    assert len(judge.calls) == 12 and len(world.rows()) == 10   # one extra, unstored, call
    assert judge.calls[4] != (A, "e4") and judge.calls[5] == (A, "e4")


def test_server_outage_is_waited_out_and_never_stored_as_a_failure(world):
    world.add_scenario()
    server = FakeServer()
    judge = FakeJudge(world, {A: ANSWERS_A}, server=server)
    original = judge.__call__
    sleeps = []

    def flaky(event_dir, **kwargs):
        if len(judge.calls) == 5 and not sleeps:
            server.up = False             # the PC goes away before the fifth timed call
        return original(event_dir, **kwargs)

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            server.up, server.memory = True, {}

    world.run(flaky, [A], server=server, sleep=sleep)
    assert sleeps == [30.0, 30.0]
    rows = world.rows()
    assert len(rows) == 10
    # The only stored failure is A's real one on e8, not the network error.
    assert [r["error"] for r in rows if r["error"]] == ["invalid_json: I think the cat is"]

    # If the server stays away, the run stops and can be resumed later.
    server.up = False
    with pytest.raises(runner.RunStopped, match="cannot be reached"):
        world.run(judge, [B], server=server, sleep=lambda s: None)


def test_trouble_that_is_not_the_models_is_never_stored(world):
    world.add_scenario()
    # A broken connection while the server itself still answers: tried again.
    answers = {**ANSWERS_A, "e3": ("network: ReadError: connection reset", None, 5)}
    judge = FakeJudge(world, {A: answers})
    original = judge.__call__

    def recovering(event_dir, **kwargs):
        verdict = original(event_dir, **kwargs)
        if verdict.error and verdict.error.startswith("network"):
            answers["e3"] = ANSWERS_A["e3"]          # the next try gets through
        return verdict

    world.run(recovering, [A])
    assert len(world.rows()) == 10
    assert [r["error"] for r in world.rows() if r["error"]] == ["invalid_json: I think the cat is"]

    # If it keeps failing, the run stops rather than recording it as the model's.
    stuck = FakeJudge(world, {B: {**ANSWERS_B, "e3": ("network: ReadError: reset", None, 5)}})
    with pytest.raises(runner.RunStopped, match="keep failing"):
        world.run(stuck, [B])
    assert [r["event_id"] for r in world.rows() if r["model"] == "big:1"] == [
        world.ids["e1"], world.ids["e2"]]

    # An unreadable event folder is the folder's fault: left out and reported.
    broken = FakeJudge(world, {B: {**ANSWERS_B, "e3": ("no_frames: event.json lists none",
                                                       None, 0)}})
    summary = world.run(broken, [B])
    assert summary.missing_frames == [world.paths["e3"]]
    rows_b = [r for r in world.rows() if r["model"] == "big:1"]
    assert len(rows_b) == 9 and all(r["event_id"] != world.ids["e3"] for r in rows_b)


def test_run_refuses_changes_that_make_rows_incomparable(world):
    world.add_scenario()
    server = FakeServer()
    world.run(FakeJudge(world, {A: ANSWERS_A}, server=server), [A], server=server,
              events=world.events()[:2])
    with pytest.raises(runner.RunStopped, match="timeout"):
        world.run(FakeJudge(world, {A: ANSWERS_A}, server=server), [A], server=server,
                  timeout_s=30.0)
    server.digests["small:1"] = "ccc"      # the model was pulled again
    with pytest.raises(runner.RunStopped, match="digest"):
        world.run(FakeJudge(world, {A: ANSWERS_A}, server=server), [A], server=server)
    with pytest.raises(runner.RunStopped, match="no model"):
        world.run(FakeJudge(world, {}, server=server), [Config("missing:1", "plain", False)],
                  server=server, run="r3")
    assert len(world.rows()) == 2


# ---------------------------------------------------- snapshot and syncing

def make_pi_db(tmp_path: Path) -> tuple[Path, sqlite3.Connection, World]:
    """A stand-in for the Pi's live database, in WAL mode like the real one."""
    pi = World(tmp_path / "pi")
    pi.add("unrelated", "2026-12-07T08:00:00")                 # shifts the Pi's ids
    pi.add_scenario()
    pi.conn.execute("INSERT INTO users(username, password_hash, created_ts) VALUES(?,?,?)",
                    ("jade", "secret-hash", 0))
    pi.conn.execute("INSERT INTO auth_sessions(token_hash, user_id, csrf_token, created_ts, "
                    "expires_ts, last_seen_ts) VALUES('t', 1, 'c', 0, 0, 0)")
    pi.conn.executemany("INSERT INTO settings(key, value) VALUES(?, ?)",
                        [("notify_email_password", "mail-secret"),
                         ("notify_email_user", "someone@example.org"),
                         ("notify_email_from", "sender@example.org"),
                         ("notify_email_to", "reader@example.org"),
                         ("notify_email_host", "smtp.example.org")])
    pi.conn.execute("INSERT INTO devices(name, kind, token_hash, created_ts) "
                    "VALUES('Kitchen', 'remote', 'token-secret-hash', 0)")
    pi.conn.commit()
    return pi.data_dir / "eval.db", pi.conn, pi


def test_snapshot_of_a_live_database_is_consistent_and_carries_no_logins(tmp_path):
    source, live, pi = make_pi_db(tmp_path)
    # A writer is in the middle of a transaction while the snapshot is taken.
    live.execute("BEGIN IMMEDIATE")
    live.execute("UPDATE labels SET label = 'other'")
    target = tmp_path / "snapshot.db"
    pi_snapshot.snapshot(source, target)
    live.rollback()

    snap = sqlite3.connect(target)
    assert snap.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 11
    labels = dict(snap.execute("SELECT label, COUNT(*) FROM labels GROUP BY label"))
    assert labels == {"drinking": 4, "sniffing": 2, "other": 2, "no_cat": 2}   # committed state
    assert snap.execute("SELECT password_hash FROM users").fetchone()[0] == ""
    assert snap.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0
    assert b"secret-hash" not in target.read_bytes()
    # Nor the mail account or the cameras' upload tokens; other settings stay.
    assert dict(snap.execute("SELECT key, value FROM settings WHERE key LIKE 'notify%'")) == \
        {"notify_email_host": "smtp.example.org"}
    assert snap.execute("SELECT token_hash FROM devices WHERE name = 'Kitchen'").fetchone()[0] is None
    for secret in (b"mail-secret", b"someone@example.org", b"sender@example.org",
                   b"reader@example.org", b"token-secret-hash"):
        assert secret not in target.read_bytes()
    assert snap.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert not Path(f"{target}-wal").exists()
    assert pi_snapshot.main(["-", str(tmp_path / "absent.db")]) == pi_snapshot.NO_DATABASE


def test_sync_matches_events_by_path_and_keeps_verdicts(tmp_path, world):
    source, live, pi = make_pi_db(tmp_path)
    snapshot = tmp_path / "pi_snapshot.db"
    pi_snapshot.snapshot(source, snapshot)
    info = data.sync(world.conn, snapshot)
    assert (info["events"], info["labels"], info["by_source"]) == (11, 10, {"blind": 10,
                                                                           "review": 0})
    events = world.events()
    assert [e.path for e in events] == [pi.paths[name] for name in EVENTS]
    assert [e.label for e in events] == [label for _, label, _ in EVENTS.values()]
    assert events[0].day == "2026-12-08" and events[0].length_s == pytest.approx(20.0)
    assert (events[0].drink_start_s, events[0].drink_end_s) == (2.0, 12.0)

    # Verdicts are stored locally; then labels change on the Pi and a new
    # snapshot arrives. The verdicts stay, the labels follow the Pi.
    world.paths, world.ids = pi.paths, {n: e.id for n, e in zip(EVENTS, events)}
    for name, path in pi.paths.items():
        (world.data_dir / path).mkdir(parents=True, exist_ok=True)
        (world.data_dir / path / "f_0000.jpg").write_bytes(b"jpg")
    world.run(FakeJudge(world, {A: ANSWERS_A}), [A])
    live.execute("UPDATE labels SET label = 'drinking', source = 'review' WHERE event_id = ?",
                 (pi.ids["e5"],))
    live.execute("DELETE FROM labels WHERE event_id = ?", (pi.ids["e10"],))
    live.commit()
    pi_snapshot.snapshot(source, snapshot)
    info = data.sync(world.conn, snapshot)
    assert (info["labels_before"], info["labels"]) == (10, 9)
    assert info["by_source"] == {"blind": 8, "review": 1}
    assert len(world.rows()) == 10
    assert world.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 11
    a = result_for(report.build(world.conn, "r", split="all"), A)
    assert a.n == 8                        # e5 is now a review label, e10 has none

    with pytest.raises(ValueError, match="not a polo database"):
        empty = tmp_path / "empty.db"
        sqlite3.connect(empty).execute("CREATE TABLE x(y)").connection.commit()
        data.sync(world.conn, empty)


# ------------------------------------------------------------ command line

def test_command_line_end_to_end(tmp_path, monkeypatch, capsys):
    source, live, pi = make_pi_db(tmp_path)
    data_dir = pi.data_dir                 # the frames are already here
    pi_snapshot.snapshot(source, data_dir / "pi_snapshot.db")
    eval_db = tmp_path / "harness.db"
    common = ["--data-dir", str(data_dir), "--db", str(eval_db)]

    fake = FakeJudge(pi, {A: ANSWERS_A, B: ANSWERS_B})
    module = types.SimpleNamespace(PROMPTS={"plain": object()}, judge_event=fake,
                                   save_verdict=save_verdict)
    monkeypatch.setitem(sys.modules, "polo.judge", module)
    monkeypatch.setattr(polo, "judge", module, raising=False)
    monkeypatch.setattr(cli, "Ollama", lambda url: None)        # no server in this test

    assert cli.main(["run", *common]) == 1                      # dev split, but no cutoff yet
    assert cli.main(["split", *common, "--cutoff", "2026-12-09"]) == 0
    out = capsys.readouterr().out
    assert "synced from pi_snapshot.db: 11 events, 10 labels (10 blind, 0 review)" in out
    assert "cutoff 2026-12-09" in out
    args = ["--run", "trial", "--models", "small:1,big:1", "--thinking", "off"]
    assert cli.main(["run", *common, *args, "--split", "dev"]) == 0
    assert len(fake.calls) == 10                                # 2 configurations x 5 dev events
    assert cli.main(["run", *common, *args, "--split", "dev"]) == 0
    assert len(fake.calls) == 10                                # resumed: nothing left to do
    with pytest.raises(SystemExit, match="unknown prompt ids"):
        cli.main(["run", *common, *args, "--prompts", "nope"])

    out_dir = tmp_path / "reports"
    assert cli.main(["report", *common, "--run", "trial", "--split", "dev",
                     "--out", str(out_dir)]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "comparisons.csv", "configs.csv", "confusion.csv", "daily.csv", "events.csv",
        "report.md"]
    text = (out_dir / "report.md").read_text()
    assert text.startswith("# Model comparison: run `trial`, development set")
    assert "Scored on the development set (events before 2026-12-09): 5 events" in text
    assert "These are development-set numbers." in text
    # The dev report names the commands for the test set: one configuration per model.
    assert ("python -m polo.eval run --run trial --split test --models small:1 "
            "--prompts plain --thinking off") in text
    with (out_dir / "events.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10 and {r["day"] for r in rows} == {"2026-12-08"}
    with (out_dir / "configs.csv").open() as f:
        configs = {r["model"]: r for r in csv.DictReader(f)}
    assert float(configs["small:1"]["f1"]) == pytest.approx(0.75)
    assert json.loads(configs["small:1"]["recommended"]) + json.loads(
        configs["big:1"]["recommended"]) == 1
    # The product's own database is never written by the harness.
    monkeypatch.setattr(cli.settings, "DB_PATH", eval_db)
    with pytest.raises(SystemExit, match="product's own database"):
        cli.main(["split", *common])
