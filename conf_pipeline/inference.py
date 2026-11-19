"""Small-sample inference for the declared analysis: an exact sign-flip test, a t interval and the
standard error of paired differences.

Pure functions on a sequence of numbers, one per unit of inference (a source block, a stream, a
realisation). Nothing here reads a run or knows a campaign.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

#: The largest sample the sign-flip test enumerates (2 ** 16 arrangements). Above it the caller must
#: choose an approximation; this module makes none.
MAX_EXACT_N = 16
ALTERNATIVES: tuple[str, ...] = ("two-sided", "greater", "less")
_EPS = 1e-12


def _clean(values) -> np.ndarray:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return v[~np.isnan(v)]


def sign_flip_exact(values, alternative: str = "two-sided") -> dict:
    """Exact sign-flip test of a zero mean of paired differences.

    Under the null every difference is as likely to have had the other sign, so the reference
    distribution is the sum of the absolute values under all ``2 ** n`` sign assignments. ``p`` is the
    share of assignments whose sum is at least as extreme as the observed one; ``p_min`` the smallest
    value ``p`` can take for this ``n`` (``2 / 2 ** n`` two-sided, ``1 / 2 ** n`` one-sided). ``None``
    and NaN values are dropped; an empty sample has no ``p``. A zero difference stays in the sample:
    it contributes zero to every sum, which keeps the test valid and conservative.
    """
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}, got {alternative!r}")
    v = _clean(values)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": math.nan, "p": math.nan, "p_min": math.nan, "n_arrangements": 0}
    if n > MAX_EXACT_N:
        raise ValueError(f"the exact test enumerates at most {MAX_EXACT_N} units, got {n}")
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    sums = signs @ np.abs(v)
    observed = float(v.sum())
    if alternative == "two-sided":
        hits = np.abs(sums) >= abs(observed) - _EPS
        p_min = min(1.0, 2.0 / len(sums))
    elif alternative == "greater":
        hits = sums >= observed - _EPS
        p_min = 1.0 / len(sums)
    else:
        hits = sums <= observed + _EPS
        p_min = 1.0 / len(sums)
    return {"n": int(n), "mean": float(v.mean()), "p": float(hits.mean()), "p_min": float(p_min),
            "n_arrangements": int(len(sums))}


def paired_se(values) -> float:
    """Standard error of the mean of paired differences; NaN with fewer than two values."""
    v = _clean(values)
    return float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) >= 2 else math.nan


def t_interval(values, level: float = 0.95) -> tuple[float, float, float]:
    """``(mean, low, high)``: the Student interval of the mean on ``n - 1`` degrees of freedom; the
    bounds are NaN with fewer than two values, the mean too on an empty sample."""
    from scipy.stats import t as student

    v = _clean(values)
    if len(v) == 0:
        return math.nan, math.nan, math.nan
    mean = float(v.mean())
    if len(v) < 2:
        return mean, math.nan, math.nan
    half = float(student.ppf(0.5 + level / 2, len(v) - 1)) * paired_se(v)
    return mean, mean - half, mean + half
