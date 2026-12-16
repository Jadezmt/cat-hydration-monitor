"""Counts, rates and intervals for one configuration. Pure functions.

A metric whose denominator is zero is None ("undefined"), never 0: a recall of
0 would claim the model missed drinks that were never there.
"""

from __future__ import annotations

import math
from statistics import NormalDist

from ..core import LABELS

FAILED = "failed"      # confusion-matrix column for verdicts with an error or no label
POSITIVE = "drinking"


def confusion(pairs) -> dict[str, dict[str, int]]:
    """Counts by truth (outer key) and prediction (inner key) from
    (truth, predicted) pairs. A prediction that is not a label, such as the
    None of a failed verdict, lands in the FAILED column, so each row still
    sums to the number of events with that truth."""
    table = {t: dict.fromkeys((*LABELS, FAILED), 0) for t in LABELS}
    for truth, predicted in pairs:
        table[truth][predicted if predicted in LABELS else FAILED] += 1
    return table


def drinking_counts(pairs) -> tuple[int, int, int, int]:
    """(tp, fp, fn, tn) for drinking against everything else. A failed verdict
    is not a drinking verdict: on a drinking event it is a miss (fn), as it
    would be in the product."""
    tp = fp = fn = tn = 0
    for truth, predicted in pairs:
        if truth == POSITIVE:
            if predicted == POSITIVE:
                tp += 1
            else:
                fn += 1
        elif predicted == POSITIVE:
            fp += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def f1_score(tp: int, fp: int, fn: int) -> float | None:
    """F1 for drinking; None when the set has no drinking events. With drinking
    events but no drinking verdicts it is a real 0 (precision is undefined,
    recall is 0)."""
    if tp + fn == 0:
        return None
    return 2 * tp / (2 * tp + fp + fn)


def wilson(successes: int, n: int, level: float = 0.95) -> tuple[float, float] | None:
    """Wilson score interval for a proportion. Unlike the textbook
    p +/- z*sqrt(p(1-p)/n) it stays inside 0..1 and does not collapse to a
    point when the observed proportion is 0 or 1, which matters at small n."""
    if n == 0:
        return None
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values, q: float) -> float | None:
    """Nearest-rank percentile: the smallest observed value with at least a
    share q of the observations at or below it. Always an observed value; with
    fewer than 20 observations the 95th percentile is the maximum."""
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


def span_seconds(start: float | None, end: float | None, length_s: float) -> float | None:
    """Length of a drinking span clamped to the event, as polo.sessions does;
    None when either end is missing."""
    if start is None or end is None:
        return None
    a = min(max(start, 0.0), length_s)
    b = min(max(end, a), length_s)
    return b - a


def drinking_seconds(label: str | None, start: float | None, end: float | None,
                     length_s: float) -> float:
    """Drinking time an answer contributes to the day's total, by the product's
    rule: the span when there is one, the whole event when a drinking answer
    has none, nothing for any other answer."""
    if label != POSITIVE:
        return 0.0
    span = span_seconds(start, end, length_s)
    return length_s if span is None else span
