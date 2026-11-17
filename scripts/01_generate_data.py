"""Simulate one year of 15-minute AC operation and write noisy IoT telemetry.

Usage: python scripts/01_generate_data.py case14 case57 case118
"""

from __future__ import annotations

import sys

import numpy as np

from vigil.data.grid import load_simbench_profiles, simulate_year
from vigil.data.measurements import load_grid, measure, noise_sigma
from vigil.utils import SYSTEMS, data_dir, get_logger, load_config, results_dir, save_json


def generate(name: str) -> None:
    """Run the yearly power flow for one system and cache voltages and telemetry."""
    log = get_logger(f"data.{name}", f"data_{name}.log")
    cfg = load_config(name)
    prof = load_simbench_profiles(data_dir() / "simbench_profiles.npz")
    grid_arrays, pf, stats = simulate_year(name, cfg, prof, log)
    np.savez_compressed(data_dir() / f"{name}_grid.npz", **grid_arrays)
    np.savez_compressed(data_dir() / f"{name}_pf.npz", **pf)
    grid = load_grid(name)
    dcfg = cfg["data"]
    rng = np.random.default_rng(dcfg["noise_seed"])
    steps = pf["V"].shape[0]
    z_all = np.empty((steps, grid.n_channels), dtype=np.float32)
    s_all = np.empty_like(z_all)
    for start in range(0, steps, 4096):
        stop = min(start + 4096, steps)
        z_true = measure(grid, pf["V"][start:stop])
        sig = noise_sigma(z_true, grid.ch_type, dcfg["noise_rel"], dcfg["noise_floor_pq"],
                          dcfg["noise_vm"])
        z_all[start:stop] = z_true + sig * rng.standard_normal(z_true.shape)
        s_all[start:stop] = sig
    np.save(data_dir() / f"{name}_z.npy", z_all)
    np.save(data_dir() / f"{name}_sigma.npy", s_all)
    stats.update({"n_bus": grid.n, "n_branch": grid.m, "n_channels": grid.n_channels,
                  "n_colors": grid.n_colors,
                  "color_sizes": np.bincount(grid.coloring).tolist()})
    save_json(stats, results_dir() / f"data_stats_{name}.json")
    log.info("done %s: %s", name, stats)


if __name__ == "__main__":
    for system in sys.argv[1:] or SYSTEMS:
        generate(system)
