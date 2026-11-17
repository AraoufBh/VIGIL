"""Split-conformal p-values for global and bus-level scores."""

from __future__ import annotations

import numpy as np


def conformal_pvalues(cal_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """p = (1 + #{u in D_cal : S_u >= S}) / (|D_cal| + 1), vectorized over scores."""
    cal = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n_cal = cal.size
    n_ge = n_cal - np.searchsorted(cal, np.asarray(scores, dtype=np.float64), side="left")
    return (1.0 + n_ge) / (n_cal + 1.0)


def bus_pvalues(cal_bus: np.ndarray, bus_scores: np.ndarray) -> np.ndarray:
    """Bus-specific conformal p-values from bus-specific calibration scores.

    cal_bus has shape (N_cal, n) and bus_scores has shape (N, n).
    """
    out = np.empty(bus_scores.shape, dtype=np.float64)
    for i in range(bus_scores.shape[1]):
        out[:, i] = conformal_pvalues(cal_bus[:, i], bus_scores[:, i])
    return out


def alarms(cal_scores: np.ndarray, scores: np.ndarray, alpha: float) -> np.ndarray:
    """Conformal alarm rule p(t) <= alpha."""
    return conformal_pvalues(cal_scores, scores) <= alpha


def binomial_interval(n: int, alpha: float, level: float = 0.95) -> tuple[float, float]:
    """Central binomial interval for the empirical false alarm rate of n clean samples."""
    from scipy.stats import binom

    lo = binom.ppf((1.0 - level) / 2.0, n, alpha) / n
    hi = binom.ppf(1.0 - (1.0 - level) / 2.0, n, alpha) / n
    return float(lo), float(hi)


def calibration_aware_interval(n_cal: int, n_test: int, alpha: float, level: float = 0.95,
                               draws: int = 200_000, seed: int = 0) -> tuple[float, float]:
    """Interval of the empirical FPR on n_test clean steps for one calibration set.

    Under exchangeability, the false alarm probability given the calibration set follows
    Beta(l, n_cal + 1 - l) with l = floor(alpha (n_cal + 1)); the test count is binomial
    given that probability. Monte Carlo over both sources gives the central interval.
    """
    from math import floor

    rng = np.random.default_rng(seed)
    l = floor(alpha * (n_cal + 1))
    fpr = rng.binomial(n_test, rng.beta(l, n_cal + 1 - l, draws)) / n_test
    lo, hi = np.quantile(fpr, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
