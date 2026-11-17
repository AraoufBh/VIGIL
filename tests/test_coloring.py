"""Proper coloring, masks, and the leave-color-out property of VIGIL: a masked bus never sees its own current telemetry."""

from __future__ import annotations

import numpy as np
import pandapower as pp
import pytest
import torch
import torch.nn.functional as F

from conftest import grid_from_net
from vigil.data.grid import load_case
from vigil.models.vigil import TemporalEncoder, VigilNet, independent_set, inference_passes

EXPECTED_COLORS = {"case14": 3, "case57": 3, "case118": 4}


@pytest.mark.parametrize("name", list(EXPECTED_COLORS))
def test_coloring_is_proper(name):
    net = load_case(name)
    pp.runpp(net, numba=False)
    grid = grid_from_net(name, net)
    col = grid.coloring
    assert np.all(col[grid.f] != col[grid.t])
    assert grid.n_colors == EXPECTED_COLORS[name]


def test_independent_sets_have_no_adjacent_buses(case14_tel):
    grid = case14_tel.grid
    rng = np.random.default_rng(0)
    for _ in range(100):
        chosen = independent_set(grid.neighbors, grid.n, rng.uniform(0.15, 0.45), rng)
        assert not np.any(chosen[grid.f] & chosen[grid.t])


def test_inference_passes_predict_each_bus_once(case14_tel):
    grid = case14_tel.grid
    masks, owner = inference_passes(grid, "coloring", False)
    assert masks.shape == (grid.n_colors, grid.n)
    assert np.all(masks.sum(axis=0) == 1)
    assert np.all(masks[owner, np.arange(grid.n)])


def test_masked_bus_prediction_ignores_its_current_telemetry(case14_tel):
    grid = case14_tel.grid
    z = case14_tel.z[:16].astype(np.float32)
    mean, std = z.mean(0), np.maximum(z.std(0), 1e-3)
    cfg = {"d": 16, "layers": 2, "window": 8, "edge_history": True, "temporal": True,
           "adjacency": "admittance", "hetero": True, "kcl_project": True}
    torch.manual_seed(0)
    net = VigilNet(grid, mean, std, cfg).eval()
    b, w = 2, 8
    zc = torch.randn(b, grid.n_channels)
    oc = torch.ones_like(zc)
    zh = torch.randn(b, w, grid.n_channels)
    oh = torch.ones_like(zh)
    cal_h, cal_c = torch.zeros(b, w, 4), torch.zeros(b, 4)
    masks, _ = inference_passes(grid, "coloring", False)
    bus_mask = torch.from_numpy(np.repeat(masks[:1], b, 0))
    bus = int(np.flatnonzero(masks[0])[0])
    chans = torch.as_tensor(grid.bus_channels[bus])
    with torch.no_grad():
        mu_a, lv_a, _, _ = net(zc, oc, bus_mask, zh, oh, cal_h, cal_c)
        zc2 = zc.clone()
        zc2[:, chans] += 5.0
        mu_b, lv_b, _, _ = net(zc2, oc, bus_mask, zh, oh, cal_h, cal_c)
    assert torch.allclose(mu_a[:, chans], mu_b[:, chans], atol=1e-6)
    assert torch.allclose(lv_a[:, chans], lv_b[:, chans], atol=1e-6)


def test_sparse_temporal_encoder_matches_full_convolution():
    torch.manual_seed(0)
    enc = TemporalEncoder(12, 16)
    x = torch.randn(5, 8, 12)
    h = enc.inp(x).transpose(1, 2)
    for conv, dl in zip(enc.convs, enc.dilations):
        h = h + F.gelu(conv(F.pad(h, ((enc.kernel - 1) * dl, 0))))
    assert torch.allclose(h[:, :, -1], enc(x), atol=1e-5)
