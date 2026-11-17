"""Small self-contained fixtures built from pandapower's IEEE 14-bus case."""

from __future__ import annotations

import numpy as np
import pandapower as pp
import pytest
import scipy.sparse as sp

from vigil.data.grid import extract_grid, load_case
from vigil.data.measurements import GridModel, Telemetry, measure, noise_sigma


def grid_from_net(name: str, net) -> GridModel:
    g = extract_grid(net)
    mats = {k: sp.csr_matrix((g[f"{k}_data"], g[f"{k}_indices"], g[f"{k}_indptr"]),
                             shape=tuple(g[f"{k}_shape"])) for k in ("ybus", "yf", "yt")}
    return GridModel(name, mats["ybus"], mats["yf"], mats["yt"], g["f"], g["t"], g["r"], g["x"],
                     g["bus_type"], float(g["base_mva"]))


def snapshots(name: str, scales: list[float]) -> tuple[GridModel, np.ndarray, np.ndarray, np.ndarray]:
    """Power flow solutions at several load levels: grid, voltages, bus loads P and Q."""
    net = load_case(name)
    p0, q0 = net.load.p_mw.to_numpy().copy(), net.load.q_mvar.to_numpy().copy()
    volts, lp, lq = [], [], []
    grid = None
    for s in scales:
        net.load["p_mw"], net.load["q_mvar"] = p0 * s, q0 * s
        pp.runpp(net, numba=False)
        grid = grid or grid_from_net(name, net)
        vm, va = net.res_bus.vm_pu.to_numpy(), np.deg2rad(net.res_bus.va_degree.to_numpy())
        volts.append(vm * np.exp(1j * va))
        bp, bq = np.zeros(grid.n), np.zeros(grid.n)
        np.add.at(bp, net.load.bus.to_numpy(), p0 * s / 100.0)
        np.add.at(bq, net.load.bus.to_numpy(), q0 * s / 100.0)
        lp.append(bp)
        lq.append(bq)
    return grid, np.array(volts), np.array(lp), np.array(lq)


@pytest.fixture(scope="session")
def case14_tel() -> Telemetry:
    """Noiseless telemetry of 8 days (768 steps) cycling through three load levels."""
    grid, volts, lp, lq = snapshots("case14", [0.7, 0.85, 1.0])
    reps = 768 // 3
    volt = np.tile(volts, (reps, 1))
    z = measure(grid, volt)
    return Telemetry(grid, z, noise_sigma(z, grid.ch_type), volt, np.ones(len(volt), bool),
                     np.tile(lp, (reps, 1)).astype(np.float32), np.tile(lq, (reps, 1)).astype(np.float32))
