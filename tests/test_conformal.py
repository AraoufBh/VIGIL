"""Conformal false alarm control and the Benjamini-Hochberg rule."""

from __future__ import annotations

import itertools

import numpy as np

from vigil.conformal import binomial_interval, bus_pvalues, conformal_pvalues
from vigil.localization import benjamini_hochberg, localization_metrics


def test_conformal_false_alarm_rate_on_exchangeable_data():
    rng = np.random.default_rng(0)
    alpha, reps, n_cal, n_test = 0.01, 200, 999, 100
    alarms = 0
    for _ in range(reps):
        cal = rng.standard_normal(n_cal)
        test = rng.standard_normal(n_test)
        alarms += int((conformal_pvalues(cal, test) <= alpha).sum())
    lo, hi = binomial_interval(reps * n_test, alpha)
    assert lo <= alarms / (reps * n_test) <= hi


def test_pvalue_formula_and_ties():
    cal = np.array([1.0, 2.0, 2.0, 3.0])
    p = conformal_pvalues(cal, np.array([0.0, 2.0, 3.5]))
    assert np.allclose(p, [5 / 5, 4 / 5, 1 / 5])


def test_bus_pvalues_shape():
    rng = np.random.default_rng(1)
    out = bus_pvalues(rng.random((50, 4)), rng.random((7, 4)))
    assert out.shape == (7, 4) and (out > 0).all() and (out <= 1).all()


def brute_force_bh(p: np.ndarray, q: float) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    k = 0
    for j in range(n, 0, -1):
        if p[order[j - 1]] <= q * j / n:
            k = j
            break
    out = np.zeros(n, bool)
    out[order[:k]] = True
    return out


def test_bh_matches_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(200):
        p = rng.random(12) ** 3
        assert np.array_equal(benjamini_hochberg(p, 0.1), brute_force_bh(p, 0.1))


def test_localization_metrics_simple_case():
    flagged = np.array([[True, False, True], [False, False, False]])
    truth = np.array([[True, False, False], [False, True, False]])
    m = localization_metrics(flagged, truth)
    assert np.isclose(m["precision"], 0.25) and np.isclose(m["recall"], 0.5)
    assert np.isclose(m["fdr"], 0.25)


def test_all_bh_subsets_are_prefixes():
    p = np.array([0.001, 0.02, 0.03, 0.5])
    rej = benjamini_hochberg(p, 0.1)
    for a, b in itertools.combinations(range(4), 2):
        if p[a] < p[b] and rej[b]:
            assert rej[a]
