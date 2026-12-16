"""Turns the stored verdicts of a run into numbers, a recommendation, and a
Markdown report with CSV files beside it.

`build` computes everything and returns it as data (the tests check that);
`write` only formats.
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from ..core import LABELS
from . import metrics, stats
from .data import (ALL_SOURCES, Cell, Config, Event, cutoff_history, get_cutoff, get_meta,
                   labelled_events, load_cells)

UNDEFINED = "undefined"


@dataclass
class ConfigResult:
    config: Config
    n_pool: int                       # events judged by at least one configuration
    n: int                            # events this configuration has a stored verdict for
    support: dict[str, int]           # of those, how many per true class
    confusion: dict[str, dict[str, int]]
    n_failed: int
    failure_kinds: dict[str, int]     # first word of Verdict.error -> count
    n_correct: int
    tp: int
    fp: int
    fn: int
    tn: int
    accuracy: float | None
    accuracy_ci: tuple[float, float] | None
    precision: float | None
    precision_ci: tuple[float, float] | None
    recall: float | None
    recall_ci: tuple[float, float] | None
    f1: float | None
    f1_ci: tuple[float, float] | None
    failed_share: float | None
    latency_median_ms: float | None
    latency_p95_ms: float | None
    span_n: int                       # events where label and verdict both carry a span
    span_mae_s: float | None          # mean |predicted - true| span length
    span_bias_s: float | None         # mean (predicted - true); positive = model overestimates
    daily: list[dict]
    daily_mae_s: float | None         # mean over days of |predicted - true| drinking seconds
    rejudged: int                     # cells with more than one stored row
    rows: list[dict] = field(repr=False, default_factory=list)   # one per event, for the CSV

    @property
    def complete(self) -> bool:
        return self.n == self.n_pool


@dataclass
class Comparison:
    a: Config
    b: Config
    n: int
    f1_a: float | None
    f1_b: float | None
    difference: float | None          # f1_a - f1_b
    difference_ci: tuple[float, float] | None
    p_f1: float | None                # exact paired randomization test
    only_a_correct: int
    only_b_correct: int
    p_accuracy: float                 # exact McNemar test
    distinguishable: bool | None      # p_f1 < alpha; None when F1 is undefined


@dataclass
class Choice:
    """The decision rule applied to a set of configurations."""

    pick: ConfigResult
    top: ConfigResult                 # the highest F1
    tied: list[ConfigResult]          # top, and those that cannot be told apart from it
    comparisons: list[Comparison]     # top against each of the others


@dataclass
class Report:
    run: str
    split: str
    cutoff: str | None
    cutoff_history: list[dict]
    sources: tuple[str, ...]
    labels_by_source: dict[str, int]  # labels in this split, every source
    events: list[Event]               # labelled events in the split, included sources
    pool: list[Event]                 # those with a verdict from at least one configuration
    results: list[ConfigResult]
    per_model: dict[str, Choice]      # the rule applied within each model
    final: Choice | None              # the rule applied between the models' chosen configurations
    no_choice: str                    # why there is no recommendation, when final is None
    meta: dict
    alpha: float
    rounds: int
    seed: int
    generated: str


# ------------------------------------------------------------------ compute

def evaluate(cfg: Config, cells: dict[int, Cell], pool: list[Event], *, rounds: int,
             seed: int) -> ConfigResult:
    judged = [(e, cells[e.id]) for e in pool if e.id in cells]
    pairs = [(e.label, c.label) for e, c in judged]
    n = len(judged)
    tp, fp, fn, tn = metrics.drinking_counts(pairs)
    n_correct = sum(truth == predicted for truth, predicted in pairs)
    n_failed = sum(c.failed for _, c in judged)
    failure_kinds: dict[str, int] = {}
    for _, cell in judged:
        if cell.failed:
            kind = (cell.error or "no label").split(":", 1)[0].strip()
            failure_kinds[kind] = failure_kinds.get(kind, 0) + 1
    truth_bits = [truth == metrics.POSITIVE for truth, _ in pairs]
    says_bits = [predicted == metrics.POSITIVE for _, predicted in pairs]

    rows, span_errors, days = [], [], {}
    for event, cell in judged:
        true_span = pred_span = None
        if event.label == metrics.POSITIVE:
            true_span = metrics.span_seconds(event.drink_start_s, event.drink_end_s,
                                             event.length_s)
        if cell.label == metrics.POSITIVE:
            pred_span = metrics.span_seconds(cell.drink_start_s, cell.drink_end_s, event.length_s)
        both = true_span is not None and pred_span is not None
        if both:
            span_errors.append(pred_span - true_span)
        true_s = metrics.drinking_seconds(event.label, event.drink_start_s, event.drink_end_s,
                                          event.length_s)
        pred_s = metrics.drinking_seconds(cell.label, cell.drink_start_s, cell.drink_end_s,
                                          event.length_s)
        day = days.setdefault(event.day, {"day": event.day, "n_events": 0, "true_drink_s": 0.0,
                                          "pred_drink_s": 0.0, "n_both_spans": 0,
                                          "true_span_s": 0.0, "pred_span_s": 0.0})
        day["n_events"] += 1
        day["true_drink_s"] += true_s
        day["pred_drink_s"] += pred_s
        if both:
            day["n_both_spans"] += 1
            day["true_span_s"] += true_span
            day["pred_span_s"] += pred_span
        rows.append({"event_id": event.id, "path": event.path, "day": event.day,
                     "source": event.source, "truth": event.label,
                     "predicted": cell.label or metrics.FAILED,
                     "correct": int(event.label == cell.label), "error": cell.error or "",
                     "latency_ms": cell.latency_ms, "attempts": cell.attempts,
                     "true_span_s": true_span, "pred_span_s": pred_span,
                     "span_error_s": pred_span - true_span if both else None,
                     "true_drink_s": true_s, "pred_drink_s": pred_s})
    daily = [days[d] for d in sorted(days)]
    for day in daily:
        day["drink_error_s"] = day["pred_drink_s"] - day["true_drink_s"]
        day["span_error_s"] = (day["pred_span_s"] - day["true_span_s"]
                               if day["n_both_spans"] else None)
    latencies = [c.latency_ms for _, c in judged]
    return ConfigResult(
        config=cfg, n_pool=len(pool), n=n,
        support={label: sum(truth == label for truth, _ in pairs) for label in LABELS},
        confusion=metrics.confusion(pairs), n_failed=n_failed,
        failure_kinds=dict(sorted(failure_kinds.items())), n_correct=n_correct,
        tp=tp, fp=fp, fn=fn, tn=tn,
        accuracy=metrics.ratio(n_correct, n), accuracy_ci=metrics.wilson(n_correct, n),
        precision=metrics.ratio(tp, tp + fp), precision_ci=metrics.wilson(tp, tp + fp),
        recall=metrics.ratio(tp, tp + fn), recall_ci=metrics.wilson(tp, tp + fn),
        f1=metrics.f1_score(tp, fp, fn),
        f1_ci=stats.bootstrap_f1(truth_bits, says_bits, rounds=rounds, seed=seed),
        failed_share=metrics.ratio(n_failed, n),
        latency_median_ms=median(latencies) if latencies else None,
        latency_p95_ms=metrics.percentile(latencies, 0.95),
        span_n=len(span_errors),
        span_mae_s=mean(abs(x) for x in span_errors) if span_errors else None,
        span_bias_s=mean(span_errors) if span_errors else None,
        daily=daily,
        daily_mae_s=mean(abs(d["drink_error_s"]) for d in daily) if daily else None,
        rejudged=sum(c.attempts > 1 for _, c in judged), rows=rows)


def compare(a: ConfigResult, b: ConfigResult, *, alpha: float, rounds: int,
            seed: int) -> Comparison:
    """Paired comparison on the events both configurations have a verdict for."""
    row_b = {row["event_id"]: row for row in b.rows}
    both = [(row, row_b[row["event_id"]]) for row in a.rows if row["event_id"] in row_b]
    truth = [ra["truth"] == metrics.POSITIVE for ra, _ in both]
    says_a = [ra["predicted"] == metrics.POSITIVE for ra, _ in both]
    says_b = [rb["predicted"] == metrics.POSITIVE for _, rb in both]

    def f1(says):
        return metrics.f1_score(sum(t and s for t, s in zip(truth, says)),
                                sum(s and not t for t, s in zip(truth, says)),
                                sum(t and not s for t, s in zip(truth, says)))

    f1_a, f1_b = f1(says_a), f1(says_b)
    p = stats.randomization_test_f1(truth, says_a, says_b)
    only_a, only_b, p_accuracy = stats.mcnemar_exact(
        [bool(ra["correct"]) for ra, _ in both], [bool(rb["correct"]) for _, rb in both])
    return Comparison(
        a=a.config, b=b.config, n=len(both), f1_a=f1_a, f1_b=f1_b,
        difference=None if f1_a is None else f1_a - f1_b,
        difference_ci=stats.bootstrap_f1_difference(truth, says_a, says_b, rounds=rounds,
                                                    seed=seed),
        p_f1=p, only_a_correct=only_a, only_b_correct=only_b, p_accuracy=p_accuracy,
        distinguishable=None if p is None else p < alpha)


def _speed(result: ConfigResult) -> float:
    return result.latency_median_ms if result.latency_median_ms is not None else float("inf")


def _best(results: list[ConfigResult]) -> ConfigResult:
    """Highest F1; between equal F1s, the faster."""
    return min(results, key=lambda r: (-r.f1, _speed(r)))


def choose(candidates: list[ConfigResult], *, alpha: float, rounds: int, seed: int) -> Choice:
    """The user's decision rule: accuracy first, so the highest drinking F1
    wins; a configuration that cannot be told apart from it at this sample
    size counts as tied with it; among the tied, the fastest wins."""
    top = _best(candidates)
    comparisons = [compare(top, r, alpha=alpha, rounds=rounds, seed=seed)
                   for r in candidates if r is not top]
    by_config = {r.config: r for r in candidates}
    tied = [top] + [by_config[c.b] for c in comparisons if not c.distinguishable]
    return Choice(min(tied, key=lambda r: (_speed(r), -r.f1)), top, tied, comparisons)


def build(conn: sqlite3.Connection, run: str, *, split: str = "dev",
          sources: tuple[str, ...] = ("blind",), alpha: float = 0.05, rounds: int = 2000,
          seed: int = 5100) -> Report:
    """Scores a run on one split. The rule is applied in two steps, the way
    the plan separates them: within each model it picks that model's prompt
    and thinking setting, then it compares the models at those picks."""
    cutoff = get_cutoff(conn)
    events = labelled_events(conn, sources=sources, split=split, cutoff=cutoff)
    everything = labelled_events(conn, sources=ALL_SOURCES, split=split, cutoff=cutoff)
    cells = load_cells(conn, run)
    judged_ids = {event_id for by_event in cells.values() for event_id in by_event}
    pool = [e for e in events if e.id in judged_ids]
    results = [evaluate(cfg, by_event, pool, rounds=rounds, seed=seed)
               for cfg, by_event in cells.items()]
    results = [r for r in results if r.n]
    # Complete configurations first, best F1 first, then the faster.
    results.sort(key=lambda r: (not r.complete, -(r.f1 if r.f1 is not None else -1), _speed(r)))

    by_model: dict[str, list[ConfigResult]] = {}
    for r in results:
        if r.complete and r.f1 is not None:
            by_model.setdefault(r.config.model, []).append(r)
    per_model = {model: choose(group, alpha=alpha, rounds=rounds, seed=seed)
                 for model, group in sorted(by_model.items())}
    final = choose([c.pick for c in per_model.values()], alpha=alpha, rounds=rounds,
                   seed=seed) if per_model else None
    if final:
        no_choice = ""
    elif not results:
        no_choice = ("No verdicts are stored for this run on these events, so there is nothing "
                     "to recommend.")
    elif all(r.f1 is None for r in results):
        no_choice = ("No recommendation: this set has no drinking events, so drinking F1 is "
                     "undefined for every configuration.")
    else:
        no_choice = ("No recommendation: no configuration has been run on all of the events. "
                     "Finish the run first.")
    return Report(
        run=run, split=split, cutoff=cutoff, cutoff_history=cutoff_history(conn),
        sources=tuple(sources),
        labels_by_source={s: sum(e.source == s for e in everything) for s in ALL_SOURCES},
        events=events, pool=pool, results=results, per_model=per_model, final=final,
        no_choice=no_choice, meta=get_meta(conn, run), alpha=alpha, rounds=rounds, seed=seed,
        generated=datetime.now().astimezone().isoformat(timespec="minutes"))


# ------------------------------------------------------------------- format

def _num(value: float | None, digits: int = 2) -> str:
    return UNDEFINED if value is None else f"{value:.{digits}f}"


def _interval(ci: tuple[float, float] | None, signed: bool = False) -> str:
    if ci is None:
        return UNDEFINED
    return f"{ci[0]:+.2f} to {ci[1]:+.2f}" if signed else f"{ci[0]:.2f} to {ci[1]:.2f}"


def _f1_interval(result: ConfigResult) -> str:
    """The bootstrap interval for F1, or a plain statement when it has
    collapsed to a point (every resample of a perfect or an all-wrong score
    gives the same value, which says nothing about uncertainty)."""
    ci = result.f1_ci
    if ci is not None and ci[0] == ci[1]:
        return "collapsed, see precision and recall"
    return _interval(ci)


def _share(value: float | None) -> str:
    return UNDEFINED if value is None else f"{value:.1%}"


def _secs(ms: float | None) -> str:
    return "not measured" if ms is None else f"{ms / 1000:.2f} s"


def _signed(value: float | None, unit: str = "", digits: int = 2) -> str:
    return UNDEFINED if value is None else f"{value:+.{digits}f}{unit}"


def _p(value: float | None) -> str:
    if value is None:
        return UNDEFINED
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def _gb(value: float | None) -> str:
    """Decimal gigabytes, the unit Ollama itself prints."""
    return "not reported" if value is None else f"{value / 1e9:.2f} GB"


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines + [""]


def _class_counts(events: list[Event]) -> str:
    return ", ".join(f"{sum(e.label == label for e in events)} {label}" for label in LABELS)


def _split_words(report: Report) -> str:
    if report.split == "dev":
        return f"the development set (events before {report.cutoff})"
    if report.split == "test":
        return f"the test set (events from {report.cutoff} on)"
    return "all labelled events (no dev/test split)"


def _difference_words(c: Comparison) -> str:
    return (f"F1 difference {_signed(c.difference)} "
            f"(95% interval {_interval(c.difference_ci, signed=True)}), "
            f"{_p(c.p_f1)}")


def _why(choice: Choice) -> str:
    if len(choice.tied) == 1 and not choice.comparisons:
        return "the only one run on every event"
    if len(choice.tied) == 1:
        return "highest F1, and the others are distinguishably worse"
    if choice.pick is choice.top:
        return f"highest F1, and the fastest of the {len(choice.tied)} that cannot be told apart"
    return (f"fastest of the {len(choice.tied)} that cannot be told apart; the highest F1 is "
            f"{_num(choice.top.f1)} ({choice.top.config.prompt_id}, thinking "
            f"{'on' if choice.top.config.thinking else 'off'})")


def _recommendation_lines(report: Report) -> list[str]:
    lines = ["## Recommendation", ""]
    final = report.final
    if final is None:
        return lines + [report.no_choice, ""]
    pick = final.pick
    n_drinking = sum(e.label == metrics.POSITIVE for e in report.pool)
    size = f"{len(report.pool)} events, {n_drinking} of them drinking"
    lines += [f"**{pick.config.name}**", ""]
    if not final.comparisons:
        lines += ["Only one model has a configuration that was run on every event, so this is "
                  "the configuration chosen for that model; there is no model comparison.", ""]
    if final.comparisons:
        picks = {choice.pick.config: choice.pick for choice in report.per_model.values()}
        against = "; ".join(
            f"against {c.b.name} (F1 {_num(c.f1_b)}, median "
            f"{_secs(picks[c.b].latency_median_ms)}): {_difference_words(c)}"
            for c in final.comparisons)
        if len(final.tied) == 1:
            verdict = (f"At this sample size ({size}) that is a distinguishable difference, so "
                       f"the more accurate model, {pick.config.model}, wins.")
        else:
            tied = " and ".join(r.config.model for r in final.tied)
            verdict = (f"At this sample size ({size}) {tied} cannot be told apart on accuracy, "
                       f"so the faster, {pick.config.model}, wins. \"Cannot be told apart\" is "
                       "not \"equal\": the interval shows how large a real difference could "
                       "still be.")
        lines += [f"Between the models, each at the configuration chosen for it below: "
                  f"{final.top.config.name} (F1 {_num(final.top.f1)}, median "
                  f"{_secs(final.top.latency_median_ms)}) {against}. {verdict}", ""]
    lines += [
        f"On this set ({size}) the recommended configuration has drinking F1 {_num(pick.f1)} "
        f"(95% interval {_f1_interval(pick)}), precision {_num(pick.precision)}, recall "
        f"{_num(pick.recall)}, accuracy {_num(pick.accuracy)}, {_share(pick.failed_share)} "
        f"failed replies, and a median of {_secs(pick.latency_median_ms)} per event (95th "
        f"percentile {_secs(pick.latency_p95_ms)}).",
        "",
        "The rule: accuracy comes first, so the higher drinking F1 wins; if the two cannot be "
        f"told apart at this sample size (exact paired test, p >= {report.alpha:g}), the faster "
        "one wins. It is applied twice: within each model, to choose that model's prompt and "
        "thinking setting, and then between the models at those choices.",
        ""]
    lines += _table(
        ["Model", "Configuration chosen for it", "F1 (95% interval)", "Median", "Why"],
        [[model, f"`{c.pick.config.prompt_id}`, thinking "
          f"{'on' if c.pick.config.thinking else 'off'}",
          f"{_num(c.pick.f1)} ({_f1_interval(c.pick)})", _secs(c.pick.latency_median_ms),
          _why(c)] for model, c in report.per_model.items()])
    if report.split == "dev":
        lines += ["These are development-set numbers. The configurations were chosen on these "
                  "same events, so their numbers here are optimistic. The numbers to quote come "
                  "from running the chosen configurations, and only those, on the test set:", "",
                  "```"]
        lines += [f"python -m polo.eval run --run {report.run} --split test --models "
                  f"{c.pick.config.model} --prompts {c.pick.config.prompt_id} --thinking "
                  f"{'on' if c.pick.config.thinking else 'off'}"
                  for c in report.per_model.values()]
        lines += [f"python -m polo.eval report --run {report.run} --split test", "```", ""]
    elif report.split == "all":
        lines += ["No dev/test split was applied: the same events were used to choose and to "
                  "score, so these numbers are optimistic.", ""]
    elif len(report.results) > len({r.config.model for r in report.results}):
        lines += ["More than one configuration per model was scored on the test set. Choosing "
                  "among them here makes the test set a second development set; the numbers to "
                  "quote are those of the configurations chosen beforehand on the development "
                  "set.", ""]
    return lines


def _caveat_lines(report: Report) -> list[str]:
    models = report.meta.get("models", {})
    quantisations = {facts.get("quantization") for facts in models.values()}
    listed = " and ".join(f"{m} is {facts.get('parameter_size')} at {facts.get('quantization')}"
                          for m, facts in sorted(models.items()))
    if not models:
        quant = ("The run did not record the models' quantisation. The two models on the PC are "
                 "different downloads (qwen3.5:2b at Q8_0, qwen3.5:4b at Q4_K_M, as listed on "
                 "2026-12-07), so comparing them compares those downloads, not a 2B model "
                 "against a 4B model in general.")
    elif len(models) == 1:
        quant = f"This run has one model: {listed}."
    elif len(quantisations) > 1:
        quant = (f"The models differ in quantisation as well as size: {listed}. This compares "
                 "these downloads, not the smaller model against the larger one in general: at "
                 "equal quantisation the result could differ.")
    else:
        quant = f"The models in this run report the same quantisation: {listed}."
    included = ", ".join(f"{s} ({report.labels_by_source.get(s, 0)})" for s in report.sources)
    excluded = [s for s in ALL_SOURCES if s not in report.sources]
    left_out = "; ".join(f"{report.labels_by_source.get(s, 0)} '{s}' labels were left out"
                         for s in excluded)
    source = f"Label sources included: {included}."
    if left_out:
        source += f" {left_out[0].upper()}{left_out[1:]}."
    if "review" in report.sources:
        source += (" 'review' labels were made while looking at the production model's verdict, "
                   "so they lean towards that model: numbers that include them favour it.")
    else:
        source += (" 'blind' labels were made without seeing a model verdict; 'review' labels "
                   "were made while looking at one and would favour the production model.")
    n_drinking = sum(e.label == metrics.POSITIVE for e in report.pool)
    lines = ["## Read this before quoting a number", "",
             f"- Sample size: {len(report.pool)} events, {n_drinking} drinking. Precision, recall "
             "and F1 rest on the drinking events and drinking verdicts alone, so their intervals "
             "are wide.",
             f"- {quant}", f"- {source}",
             "- Events are treated as independent. Events from one visit to the bowl are not, so "
             "the intervals and tests are, if anything, too confident.",
             "- A failed verdict (error, timeout or a reply that could not be parsed) counts as "
             "a wrong answer and as \"not drinking\"; it is never dropped.",
             "- Latency is the judge's wall time per event with the model already loaded and "
             "warm, called from the dev Mac over the LAN. In production the Pi makes the call. "
             "Anything else using the GPU during the run (the production worker included) "
             "slows these numbers."]
    unjudged = len(report.events) - len(report.pool)
    if unjudged:
        lines.append(f"- {unjudged} labelled events have no verdict from any configuration (not "
                     "run yet, or their frames were not on this machine) and are in no number "
                     "below.")
    partial = [r for r in report.results if not r.complete]
    if partial:
        lines.append(f"- {len(partial)} configurations have not been run on every event. They "
                     "are marked \"partial\", scored on the events they have, and left out of "
                     "the comparison and the recommendation.")
    rejudged = sum(r.rejudged for r in report.results)
    if rejudged:
        lines.append(f"- {rejudged} verdicts were judged again after a failure (--retry-errors). "
                     "Only the last attempt is scored, so the share of failed replies is lower "
                     "than a single pass would give.")
    if len(report.meta.get("judge_fingerprints", [])) > 1:
        lines.append("- polo/judge.py changed between sessions of this run. If a prompt or the "
                     "reply parsing changed, rows from before and after are not comparable.")
    if report.meta.get("reloads"):
        lines.append(f"- The model was found unloaded {report.meta['reloads']} times mid-run "
                     "(expired, or evicted by another model) and was warmed again before timing "
                     "went on.")
    if len(report.cutoff_history) > 1:
        moves = ", ".join(h["cutoff"] for h in report.cutoff_history)
        lines.append(f"- The dev/test cutoff was moved after it was first set ({moves}). If "
                     "that happened after looking at results, the test set is not untouched.")
    return lines + [""]


def _comparison_scopes(report: Report) -> list[tuple[str, Choice]]:
    """The groups in which the rule compared configurations: the models
    against each other, then the configurations within each model."""
    scopes = [("between the models", report.final)] if report.final else []
    scopes += [(f"within {model}", choice) for model, choice in report.per_model.items()]
    return [(scope, choice) for scope, choice in scopes if choice.comparisons]


def _setting(value) -> str:
    if isinstance(value, dict):
        return " / ".join(f"{v} ({k})" for k, v in value.items())
    return str(value)


def _grid_lines(report: Report) -> list[str]:
    """What the configurations are: the prompt strategies and the judge's
    request settings as recorded when the run was made."""
    lines = []
    prompts = report.meta.get("prompts", {})
    used = sorted({r.config.prompt_id for r in report.results})
    if any(prompts.get(p) for p in used):
        lines += _table(["Prompt id", "What it does"],
                        [[f"`{p}`", prompts.get(p) or "not recorded"] for p in used])
    settings = report.meta.get("judge_settings", {})
    if settings:
        lines += ["Judge settings when the run was made: "
                  + ", ".join(f"`{key}` = {_setting(value)}"
                              for key, value in sorted(settings.items()))
                  + ".", ""]
    if report.meta.get("ollama_version"):
        lines += [f"Ollama {report.meta['ollama_version']} at {report.meta.get('ollama_url')}.", ""]
    return lines


def _memory_lines(report: Report) -> list[str]:
    memory = report.meta.get("memory", {})
    if not memory:
        return ["GPU memory was not recorded for this run.", ""]
    models = report.meta.get("models", {})
    loads = report.meta.get("load_ms", {})
    rows = []
    for model in sorted({m["model"] for m in memory.values()}):
        readings = [m for m in memory.values() if m["model"] == model]
        vram = sorted({m["vram_bytes"] for m in readings if m.get("vram_bytes") is not None})
        contexts = sorted({m["context_length"] for m in readings if m.get("context_length")})
        on_gpu = all(m.get("vram_bytes") == m.get("bytes") for m in readings)
        facts = models.get(model, {})
        rows.append([
            model, facts.get("parameter_size") or "?", facts.get("quantization") or "?",
            _gb(facts.get("file_bytes")),
            " to ".join(_gb(v) for v in (vram[:1] + vram[-1:] if len(vram) > 1 else vram))
            or "not reported",
            ", ".join(str(c) for c in contexts) or "not reported",
            "yes" if on_gpu else "no: part of it ran on the CPU",
            f"{_secs(median(loads[model]))} ({len(loads[model])} measured)"
            if loads.get(model) else "not measured"])
    lines = _table(["Model", "Parameters", "Quantisation", "File on disk", "GPU memory when loaded",
                    "Context length", "All on GPU", "Time to load"], rows)
    lines += ["GPU memory is `size_vram` from Ollama's `/api/ps`, read right after the judge's "
              "own warm-up call, so it reflects the context length the judge asks for. It "
              "includes the context buffers, which is why it is larger than the file. "
              "\"Time to load\" was measured only on occasions when the model happened not to "
              "be in memory at the start of a configuration; the harness never unloads a "
              "model to measure it. It matters in production: Ollama drops an idle model "
              "after its keep-alive time (5 minutes unless set otherwise), and an event that "
              "arrives after that pays the load time on top of the latencies above.", ""]
    outside = sorted({other for m in memory.values() for other in m.get("also_loaded", [])}
                     - {m["model"] for m in memory.values()})
    if outside:
        lines += [f"Models that are not part of this run were in memory during some readings "
                  f"({', '.join(outside)}): something else was using the server.", ""]
    return lines


def _config_lines(result: ConfigResult) -> list[str]:
    lines = [f"### {result.config.name}", ""]
    counts = ", ".join(f"{result.support[label]} {label}" for label in LABELS)
    coverage = "" if result.complete else f" of {result.n_pool} (partial)"
    lines += [f"- Events: {result.n}{coverage} ({counts})",
              f"- Accuracy: {_num(result.accuracy)} ({result.n_correct}/{result.n}; 95% interval "
              f"{_interval(result.accuracy_ci)})"]
    if result.tp + result.fp == 0:
        lines.append("- Drinking precision: undefined, because no event was judged drinking")
    else:
        lines.append(f"- Drinking precision: {_num(result.precision)} ({result.tp}/"
                     f"{result.tp + result.fp}; 95% interval {_interval(result.precision_ci)})")
    if result.support[metrics.POSITIVE] == 0:
        lines.append("- Drinking recall and F1: undefined, because this set has no drinking "
                     "events")
    else:
        lines.append(f"- Drinking recall: {_num(result.recall)} ({result.tp}/"
                     f"{result.tp + result.fn}; 95% interval {_interval(result.recall_ci)})")
        lines.append(f"- Drinking F1: {_num(result.f1)} (95% interval {_f1_interval(result)})")
    kinds = ", ".join(f"{n} {kind}" for kind, n in result.failure_kinds.items())
    lines += [f"- Failed replies: {result.n_failed}/{result.n} ({_share(result.failed_share)})"
              + (f": {kinds}" if kinds else ""),
              f"- Latency: median {_secs(result.latency_median_ms)}, 95th percentile "
              f"{_secs(result.latency_p95_ms)}", "",
              "Rows are the person's label, columns the model's verdict.", ""]
    lines += _table(["truth \\ verdict", *LABELS, metrics.FAILED, "total"],
                    [[truth, *(result.confusion[truth][p] for p in (*LABELS, metrics.FAILED)),
                      result.support[truth]] for truth in LABELS])
    return lines


def markdown(report: Report) -> str:
    title = {"dev": "development set", "test": "test set", "all": "all labelled events"}
    lines = [f"# Model comparison: run `{report.run}`, {title[report.split]}", "",
             f"Generated {report.generated}. Scored on {_split_words(report)}: "
             f"{len(report.pool)} events ({_class_counts(report.pool)}).", ""]
    lines += _recommendation_lines(report)
    lines += _caveat_lines(report)
    if not report.results:
        return "\n".join(lines)

    lines += ["## Results", ""]
    rows = []
    for r in report.results:
        events = str(r.n) if r.complete else f"{r.n} of {r.n_pool} (partial)"
        rows.append([r.config.name, events, _num(r.accuracy), _num(r.precision), _num(r.recall),
                     f"{_num(r.f1)} ({_f1_interval(r)})" if r.f1 is not None else UNDEFINED,
                     _share(r.failed_share), _secs(r.latency_median_ms),
                     _secs(r.latency_p95_ms)])
    lines += _table(["Configuration", "Events", "Accuracy", "Precision", "Recall",
                     "F1 (95% interval)", "Failed", "Median", "95th pct"], rows)
    lines += ["Precision, recall and F1 are for drinking against everything else. Accuracy is "
              "over all four classes. \"undefined\" means the denominator is zero (no drinking "
              "events, or no drinking verdicts), which is not the same as a score of 0.", ""]

    scopes = _comparison_scopes(report)
    if scopes:
        lines += ["## Are the differences real?", "",
                  "Each table compares the highest-F1 configuration of a group against the "
                  "others in it, on the same events.", ""]
        for scope, choice in scopes:
            lines += [f"**{scope[0].upper()}{scope[1:]}**: against {choice.top.config.name} "
                      f"(F1 {_num(choice.top.f1)})", ""]
            lines += _table(
                ["Configuration", "F1", "Best minus this", "95% interval", "F1 test",
                 "At this sample size", "Only best right / only this right", "Accuracy test"],
                [[c.b.name, _num(c.f1_b), _signed(c.difference),
                  _interval(c.difference_ci, signed=True), _p(c.p_f1),
                  "different" if c.distinguishable else "cannot be told apart",
                  f"{c.only_a_correct} / {c.only_b_correct}", _p(c.p_accuracy)]
                 for c in choice.comparisons])
        tests = sum(len(choice.comparisons) for _, choice in scopes)
        lines += [f"\"Different\" means the exact paired test gives p < {report.alpha:g}. "
                  "\"Cannot be told apart\" means the data are compatible with no difference; it "
                  "does not show the two are equal, and the interval gives the range of "
                  "differences the data still allow. Two things make a lead look larger than it "
                  f"is: each row is its own test with no correction for running {tests} of "
                  "them, and the best of a group is picked after seeing the scores. The clean "
                  "comparison is one test, on the test set, between configurations chosen "
                  "beforehand.", ""]

    grid = _grid_lines(report)
    if grid:
        lines += ["## What was compared", "", *grid]

    lines += ["## Speed and GPU memory", ""]
    lines += _memory_lines(report)
    by_model = {}
    for r in report.results:
        by_model.setdefault(r.config.model, []).append(r)
    rows = []
    for model, group in sorted(by_model.items()):
        for thinking in (False, True):
            medians = [r.latency_median_ms for r in group if r.config.thinking == thinking]
            if medians:
                rows.append([model, "on" if thinking else "off", len(medians),
                             _secs(min(medians)), _secs(max(medians))])
    lines += _table(["Model", "Thinking", "Configurations", "Fastest median", "Slowest median"],
                    rows)

    lines += ["## Drinking time", "",
              "Span error covers only events where the label and the verdict both give a "
              "drinking span: verdict span length minus label span length, so positive means "
              "the model overestimates. Daily error covers every scored event of a day and "
              "counts drinking time the way the product does (the span when there is one, the "
              "whole event for a drinking answer without one, nothing otherwise), so it also "
              "includes missed and invented drinks. It is over labelled events only, not "
              "everything the camera recorded that day.", ""]
    rows = []
    for r in report.results:
        rows.append([r.config.name, r.span_n,
                     _num(r.span_mae_s, 1) + (" s" if r.span_n else ""),
                     _signed(r.span_bias_s, " s", 1), len(r.daily),
                     _num(r.daily_mae_s, 1) + (" s" if r.daily else ""),
                     _signed(sum(d["drink_error_s"] for d in r.daily), " s", 1)])
    lines += _table(["Configuration", "Events with both spans", "Mean abs span error",
                     "Mean span error", "Days", "Mean abs daily error", "Total error"], rows)
    shown = report.final.pick if report.final else report.results[0]
    lines += [f"Per day, for {shown.config.name} (every configuration is in `daily.csv`):", ""]
    lines += _table(["Day", "Events", "Labelled drinking", "Model drinking", "Error",
                     "Events with both spans", "Span error"],
                    [[d["day"], d["n_events"], f"{d['true_drink_s']:.1f} s",
                      f"{d['pred_drink_s']:.1f} s", _signed(d["drink_error_s"], " s", 1),
                      d["n_both_spans"], _signed(d["span_error_s"], " s", 1)]
                     for d in shown.daily])

    lines += ["## Each configuration", ""]
    for r in report.results:
        lines += _config_lines(r)

    lines += [
        "## Methods", "",
        "- **Intervals for accuracy, precision and recall** are Wilson score intervals. Each of "
        "the three is a proportion; the Wilson interval stays inside 0 to 1 and stays honest "
        "when the observed proportion is 0 or 1, where the usual normal approximation fails at "
        "small n.",
        f"- **Interval for F1** is a percentile bootstrap: events are resampled with replacement "
        f"{report.rounds} times (seed {report.seed}) and F1 recomputed. With this few drinking "
        "events it tends to be somewhat too narrow. When the observed F1 is exactly 0 or 1 every "
        "resample gives the same value and the interval is shown as \"collapsed\": it does not "
        "mean the score is certain, and the precision and recall intervals are the ones to "
        "read.",
        "- **Is a difference in F1 real** is answered by an exact paired randomization test on "
        "the events both configurations judged. If two configurations were interchangeable, "
        "swapping their answers on any subset of events would be as likely as what was "
        "observed; the p-value is the share of all such swaps with an F1 difference at least as "
        "large as the observed one. It is exact at any sample size and assumes no distribution. "
        "The interval for the difference is a paired bootstrap (both configurations scored on "
        "the same resampled events).",
        "- **Is a difference in accuracy real** is answered by the exact McNemar test, which "
        "looks only at events one configuration got right and the other got wrong.",
        "- **Latency** median and 95th percentile are over every stored verdict, failed ones "
        "included (a timeout costs its full time). The 95th percentile is nearest-rank, an "
        "observed value; with fewer than 20 events it is the slowest one.",
        "- **Timeout**: "
        + (f"{report.meta['timeout_s']:g} s for each call to the model (a prompt that sends one "
           "frame per call makes several calls per event); an event with a call that runs out "
           "of time counts as failed."
           if "timeout_s" in report.meta else "not recorded."),
        "",
        "## Files", "",
        "- `configs.csv`: one row per configuration with every number above.",
        "- `confusion.csv`: the confusion matrices in long form.",
        "- `events.csv`: one row per event and configuration (truth, verdict, error text, "
        "latency, spans).",
        "- `daily.csv`: drinking seconds per day and configuration.",
        "- `comparisons.csv`: the paired tests.",
        "",
        "An empty cell in a CSV means the value is undefined or was not measured.", ""]
    return "\n".join(lines)


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([["" if cell is None else cell for cell in row] for row in rows])


def write(report: Report, out_dir: Path) -> list[Path]:
    """Writes report.md and the CSV files into out_dir; returns the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    key = ["model", "prompt_id", "thinking"]

    def ident(cfg: Config) -> list:
        return [cfg.model, cfg.prompt_id, int(cfg.thinking)]

    def ends(ci):
        return list(ci) if ci else [None, None]

    memory = report.meta.get("memory", {})
    recommended = report.final.pick if report.final else None
    chosen = [choice.pick for choice in report.per_model.values()]
    _write_csv(out_dir / "configs.csv", [
        *key, "recommended", "chosen_for_model", "complete", "n_events", *(f"n_{label}" for label in LABELS),
        "accuracy", "accuracy_lo", "accuracy_hi", "tp", "fp", "fn", "tn",
        "precision", "precision_lo", "precision_hi", "recall", "recall_lo", "recall_hi",
        "f1", "f1_lo", "f1_hi", "n_failed", "failed_share", "failure_kinds", "latency_median_ms",
        "latency_p95_ms", "span_n", "span_mae_s", "span_bias_s", "n_days", "daily_mae_s",
        "gpu_memory_bytes", "context_length"],
        [[*ident(r.config), int(r is recommended), int(any(r is c for c in chosen)),
          int(r.complete), r.n,
          *(r.support[label] for label in LABELS),
          r.accuracy, *ends(r.accuracy_ci), r.tp, r.fp, r.fn, r.tn,
          r.precision, *ends(r.precision_ci), r.recall, *ends(r.recall_ci),
          r.f1, *ends(r.f1_ci), r.n_failed, r.failed_share,
          ";".join(f"{kind}={n}" for kind, n in r.failure_kinds.items()), r.latency_median_ms,
          r.latency_p95_ms, r.span_n, r.span_mae_s, r.span_bias_s, len(r.daily), r.daily_mae_s,
          memory.get(r.config.name, {}).get("vram_bytes"),
          memory.get(r.config.name, {}).get("context_length")] for r in report.results])
    _write_csv(out_dir / "confusion.csv", [*key, "truth", "verdict", "count"],
               [[*ident(r.config), truth, verdict, count] for r in report.results
                for truth, row in r.confusion.items() for verdict, count in row.items()])
    event_cols = ["event_id", "path", "day", "source", "truth", "predicted", "correct", "error",
                  "latency_ms", "attempts", "true_span_s", "pred_span_s", "span_error_s",
                  "true_drink_s", "pred_drink_s"]
    _write_csv(out_dir / "events.csv", [*key, *event_cols],
               [[*ident(r.config), *(row[c] for c in event_cols)]
                for r in report.results for row in r.rows])
    day_cols = ["day", "n_events", "true_drink_s", "pred_drink_s", "drink_error_s",
                "n_both_spans", "true_span_s", "pred_span_s", "span_error_s"]
    _write_csv(out_dir / "daily.csv", [*key, *day_cols],
               [[*ident(r.config), *(day[c] for c in day_cols)]
                for r in report.results for day in r.daily])
    _write_csv(out_dir / "comparisons.csv", [
        "scope", "a_model", "a_prompt_id", "a_thinking", "b_model", "b_prompt_id", "b_thinking",
        "n_events", "f1_a", "f1_b", "f1_difference", "difference_lo", "difference_hi",
        "p_f1_randomization", "only_a_correct", "only_b_correct", "p_accuracy_mcnemar",
        "distinguishable"],
        [[scope, *ident(c.a), *ident(c.b), c.n, c.f1_a, c.f1_b, c.difference,
          *ends(c.difference_ci), c.p_f1, c.only_a_correct, c.only_b_correct, c.p_accuracy,
          None if c.distinguishable is None else int(c.distinguishable)]
         for scope, choice in _comparison_scopes(report) for c in choice.comparisons])
    (out_dir / "report.md").write_text(markdown(report))
    return [out_dir / name for name in ("report.md", "configs.csv", "confusion.csv",
                                        "events.csv", "daily.csv", "comparisons.csv")]
