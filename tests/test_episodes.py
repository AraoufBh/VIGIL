"""Extended attack sets: F1R, F6, and persistent or ramped episodes."""

from __future__ import annotations

import numpy as np
import pytest

from vigil.data.attacks import p_reference
from vigil.data.episodes import (EPISODE_LEN, episode_onsets, f1_restricted, f6_state_replay,
                                 make_episodes, ramp_profile, restricted_targets)
from vigil.data.measurements import Telemetry, measure, noise_sigma
from vigil.models.common import history

IDX = np.array([400, 401, 402, 500, 650])


def test_f1r_targets_only_loaded_pq_buses(case14_tel):
    tel = case14_tel
    allowed = restricted_targets(tel.grid, tel)
    aset = f1_restricted(tel.grid, tel, IDX, np.random.default_rng(5), p_reference(tel.grid, tel.z))
    assert aset.targets.any(axis=1).all()
    assert not (aset.targets & ~allowed[None, :]).any()
    assert not allowed[tel.grid.pv].any() and not allowed[tel.grid.slack]


def test_f6_replays_the_state_of_the_targets(case14_tel):
    base = case14_tel
    # shift the load level by one each day, so that a replayed day differs from the current one
    t_all = np.arange(len(base.z))
    level = (t_all + t_all // 96) % 3
    volt = base.volt[:3][level]
    z = measure(base.grid, volt)
    tel = Telemetry(base.grid, z, noise_sigma(z, base.grid.ch_type), volt, base.ok,
                    base.load_p_bus[:3][level], base.load_q_bus[:3][level])
    idx = np.array([700, 720])
    aset = f6_state_replay(tel.grid, tel, idx, np.random.default_rng(2))
    slack = tel.grid.slack
    for s, t in enumerate(idx):
        lag = int(aset.magnitude[s])
        tg = np.flatnonzero(aset.targets[s])
        assert 1 <= lag <= 7 and len(tg) >= 1
        src = t - lag * 96
        rel = np.angle(tel.volt[src, tg]) - np.angle(tel.volt[src, slack])
        volt_a = tel.volt[t].copy()
        volt_a[tg] = np.abs(tel.volt[src, tg]) * np.exp(1j * (rel + np.angle(tel.volt[t, slack])))
        expected = tel.z[t] + measure(tel.grid, volt_a[None, :])[0] - measure(tel.grid, tel.volt[t][None, :])[0]
        assert np.allclose(aset.za[s], expected, atol=1e-4)
        assert not np.allclose(aset.za[s], tel.z[t])


@pytest.mark.parametrize("kind", ["step", "ramp8"])
def test_episodes_hold_one_attack_vector_with_the_ramp(case14_tel, kind):
    tel = case14_tel
    test_idx = np.arange(200, 760)
    onsets = episode_onsets(test_idx, 8, 3, np.random.default_rng(0), length=EPISODE_LEN, burn=96)
    assert len(onsets) == 3
    assert np.all(np.diff(onsets) >= EPISODE_LEN + 8)
    aset, ep, kk = make_episodes("F1", kind, tel.grid, tel, onsets, np.random.default_rng(1),
                                 p_reference(tel.grid, tel.z))
    assert len(aset.idx) == 3 * EPISODE_LEN
    prof = ramp_profile(kind)
    delta = aset.za.astype(np.float64) - tel.z[aset.idx]
    for e in range(3):
        rows = ep == e
        # same targets throughout the episode, and the change grows with the ramp factor
        assert (aset.targets[rows] == aset.targets[rows][0]).all()
        norms = np.linalg.norm(delta[rows], axis=1)
        if kind == "step":
            assert norms.min() > 0
        else:
            assert np.all(np.diff(norms[:8]) > 0) and prof[0] == pytest.approx(1 / 8)
    assert (kk == np.tile(np.arange(1, EPISODE_LEN + 1), 3)).all()


def test_episode_history_contains_earlier_attacked_steps(case14_tel):
    tel = case14_tel
    onsets = episode_onsets(np.arange(200, 760), 8, 2, np.random.default_rng(0), burn=96)
    aset, ep, kk = make_episodes("F3", "step", tel.grid, tel, onsets, np.random.default_rng(4),
                                 p_reference(tel.grid, tel.z))
    zsrc = np.array(tel.z, dtype=np.float32, copy=True)
    zsrc[aset.idx] = aset.za
    hist = history(zsrc, aset.idx, 8)
    k10 = np.flatnonzero(kk == 10)
    # at the tenth attacked step the whole window holds attacked steps 2 to 9
    assert np.allclose(hist[k10], aset.za[k10[:, None] + np.arange(-8, 0)[None, :]])
