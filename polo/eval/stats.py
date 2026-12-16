"""Uncertainty at small sample sizes: intervals for F1 and paired tests
between two configurations judged on the same events.

All inputs are per-event booleans, in the same event order for every list.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

from .metrics import f1_score


def _percentile_interval(values: list[float], level: float) -> tuple[float, float]:
    values = sorted(values)
    tail = (1 - level) / 2
    low = values[math.floor(tail * len(values))]
    high = values[min(len(values) - 1, math.ceil((1 - tail) * len(values)) - 1)]
    return low, high


def bootstrap_f1(truth: list[bool], says: list[bool], *, rounds: int = 2000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float] | None:
    """Percentile bootstrap interval for drinking F1.

    Events are resampled with replacement and F1 recomputed each time; the
    interval is the middle `level` of those values. Resamples that happen to
    contain no drinking event (F1 undefined) are left out. None when the set
    itself has no drinking event.

    Two limits to state alongside it: events are treated as independent, and
    when the observed F1 is exactly 0 or 1 every resample gives the same value,
    so the interval collapses to a point and says nothing.
    """
    if not any(truth):
        return None
    # 0 = true negative, 1 = false positive, 2 = miss, 3 = true positive
    codes = [2 * t + s for t, s in zip(truth, says)]
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        sample = rng.choices(codes, k=len(codes))
        value = f1_score(sample.count(3), sample.count(1), sample.count(2))
        if value is not None:
            values.append(value)
    return _percentile_interval(values, level) if values else None


def bootstrap_f1_difference(truth: list[bool], a: list[bool], b: list[bool], *,
                            rounds: int = 2000, seed: int = 0,
                            level: float = 0.95) -> tuple[float, float] | None:
    """Percentile bootstrap interval for F1(a) - F1(b), resampling events and
    scoring both configurations on the same resample, so what the two share
    (the easy and the hard events) cancels out."""
    if not any(truth):
        return None
    codes = [4 * t + 2 * x + y for t, x, y in zip(truth, a, b)]
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        sample = rng.choices(codes, k=len(codes))
        n = [sample.count(code) for code in range(8)]
        # truth=1: 4 (neither), 5 (b only), 6 (a only), 7 (both); truth=0: 0..3 likewise
        fa = f1_score(n[6] + n[7], n[2] + n[3], n[4] + n[5])
        fb = f1_score(n[5] + n[7], n[1] + n[3], n[4] + n[6])
        if fa is not None:
            values.append(fa - fb)
    return _percentile_interval(values, level) if values else None


def randomization_test_f1(truth: list[bool], a: list[bool], b: list[bool]) -> float | None:
    """Exact two-sided paired randomization test for a difference in drinking F1.

    The null hypothesis is that the two configurations are interchangeable: on
    each event, either one could as well have given the other's answer. Under
    it, swapping the two answers on any subset of events is equally likely, and
    the p-value is the share of all such swaps whose |F1 difference| is at
    least the observed one. It assumes no distribution and is exact at any
    sample size, which is why it is used here instead of a t-test or a normal
    approximation.

    Only events where the two disagree about drinking matter. Among those, a
    swap pattern changes the scores only through k1, how many of the d1 true
    drinking events configuration a calls drinking, and k0, how many of the d0
    other events it calls drinking; both are Binomial(d, 1/2), so the sum over
    2^(d1+d0) swaps reduces to a sum over (k1, k0).

    None when there are no drinking events (F1 undefined).
    """
    if not any(truth):
        return None
    tp = fp = fn = 0          # counts on events where a and b agree
    d1 = d0 = k1 = k0 = 0     # disagreements, and how many of them a calls drinking
    for t, x, y in zip(truth, a, b):
        if x == y:
            tp += t and x
            fp += (not t) and x
            fn += t and not x
        elif t:
            d1 += 1
            k1 += x
        else:
            d0 += 1
            k0 += x

    def difference(k1: int, k0: int) -> Fraction:
        tp_a, tp_b = tp + k1, tp + d1 - k1
        f1_a = Fraction(2 * tp_a, 2 * tp_a + fp + k0 + fn + d1 - k1)
        f1_b = Fraction(2 * tp_b, 2 * tp_b + fp + d0 - k0 + fn + k1)
        return f1_a - f1_b

    observed = abs(difference(k1, k0))
    as_extreme = sum(math.comb(d1, i) * math.comb(d0, j)
                     for i in range(d1 + 1) for j in range(d0 + 1)
                     if abs(difference(i, j)) >= observed)
    return as_extreme / 2 ** (d1 + d0)


def mcnemar_exact(a_correct: list[bool], b_correct: list[bool]) -> tuple[int, int, float]:
    """Exact McNemar test for a difference in accuracy on the same events.

    Returns (only a correct, only b correct, two-sided p). Events both got
    right or both got wrong carry no information about which is better; under
    the null the rest split 50/50, so p comes from the binomial directly."""
    only_a = sum(x and not y for x, y in zip(a_correct, b_correct))
    only_b = sum(y and not x for x, y in zip(a_correct, b_correct))
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    return only_a, only_b, min(1.0, 2 * tail / 2 ** n)
