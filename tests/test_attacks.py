"""Attack families: AC consistency of stealthy attacks, ground truth, determinism."""

from __future__ import annotations

import numpy as np
import pytest

from vigil.data.attacks import (f1_state, f2_load_redistribution, f3_cluster, f4_bias, f5_replay,
                                p_reference)
from vigil.data.measurements import noise_sigma
from vigil.models.baselines.bdd import WLSEstimator

IDX = np.array([400, 401, 402, 500, 650])


def wls_objective(grid, z: np.ndarray, slack_angle: float) -> float:
    est = WLSEstimator(grid, tol=1e-11, max_iter=40)
    sig = noise_sigma(z[None, :], grid.ch_type)[0]
    v0 = np.full(grid.n, np.exp(1j * slack_angle))
    _, r, _ = est.estimate(z, sig, None, v0)
    return float(r @ r)


@pytest.mark.parametrize("family", ["F1", "F2", "F3"])
def test_stealthy_attacks_are_ac_consistent(case14_tel, family):
    tel = case14_tel
    grid = tel.grid
    rng = np.random.default_rng(3)
    p_ref = p_reference(grid, tel.z)
    if family == "F1":
        aset = f1_state(grid, tel, IDX, rng, p_ref)
    elif family == "F2":
        aset = f2_load_redistribution(grid, tel, IDX, rng)
    else:
        aset = f3_cluster(grid, tel, IDX, rng, p_ref)
    slack_angle = float(np.angle(tel.volt[0, grid.slack]))
    for s, t in enumerate(IDX):
        assert wls_objective(grid, tel.z[t], slack_angle) < 1e-8
        assert wls_objective(grid, aset.za[s].astype(np.float64), slack_angle) < 1e-8
    assert aset.labels.any(axis=1).all()


def test_bias_attack_touches_only_chosen_channels(case14_tel):
    tel = case14_tel
    aset = f4_bias(tel.grid, tel, IDX, np.random.default_rng(5))
    changed = np.abs(aset.za - tel.z[IDX].astype(np.float32)) > 0
    counts = changed.sum(axis=1)
    assert np.array_equal(counts, aset.size)
    for s in range(len(IDX)):
        buses = np.unique(tel.grid.ch_bus[changed[s]])
        assert set(np.flatnonzero(aset.labels[s])) <= set(buses)


def test_replay_copies_past_values(case14_tel):
    tel = case14_tel
    aset = f5_replay(tel.grid, tel, IDX, np.random.default_rng(9))
    for s, t in enumerate(IDX):
        src = t - int(aset.magnitude[s]) * 96
        diff = np.flatnonzero(np.abs(aset.za[s] - tel.z[t]) > 0)
        assert np.allclose(aset.za[s, diff], tel.z[src, diff], atol=1e-6)


def test_attacks_are_deterministic(case14_tel):
    tel = case14_tel
    p_ref = p_reference(tel.grid, tel.z)
    a = f1_state(tel.grid, tel, IDX, np.random.default_rng(1), p_ref)
    b = f1_state(tel.grid, tel, IDX, np.random.default_rng(1), p_ref)
    assert np.array_equal(a.za, b.za) and np.array_equal(a.labels, b.labels)
