"""KCL identities of the measurement model and of the VIGIL projection."""

from __future__ import annotations

import numpy as np
import torch

from vigil.data.measurements import kcl_residuals, measure
from vigil.models.vigil import VigilNet

MODEL_CFG = {"d": 16, "layers": 2, "window": 8, "edge_history": True, "temporal": True,
             "adjacency": "admittance", "hetero": True, "kcl_project": True}


def test_kcl_identities_hold_on_noiseless_data(case14_tel):
    grid = case14_tel.grid
    z = measure(grid, case14_tel.volt[:3])
    res_p, res_q = kcl_residuals(grid, z)
    assert np.abs(res_p).max() < 1e-8
    assert np.abs(res_q).max() < 1e-8


def test_shunt_is_diagonal(case14_tel):
    grid = case14_tel.grid
    assert grid.ysh.shape == (grid.n,)
    assert np.isfinite(grid.ysh).all()


def test_projection_restores_kcl(case14_tel):
    grid = case14_tel.grid
    z = case14_tel.z[:4].astype(np.float32)
    mean, std = z.mean(0), np.maximum(z.std(0), 1e-3)
    net = VigilNet(grid, mean, std, MODEL_CFG)
    torch.manual_seed(0)
    mu = torch.randn(4, grid.n_channels)
    lv = torch.randn(4, grid.n_channels).clamp(-3, 1)
    proj, _, _ = net.project(mu, lv)
    phys = (proj * torch.from_numpy(std) + torch.from_numpy(mean)).double().numpy()
    vm_pred = (mu * torch.from_numpy(std) + torch.from_numpy(mean)).double().numpy()[:, 2 * grid.n:3 * grid.n]
    phys[:, 2 * grid.n:3 * grid.n] = vm_pred
    res_p, res_q = kcl_residuals(grid, phys)
    assert np.abs(res_p).max() < 1e-4
    assert np.abs(res_q).max() < 1e-4
