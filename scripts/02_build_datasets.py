"""Build splits and the fixed attack sets shared by every method and seed.

Usage: python scripts/02_build_datasets.py [systems...]
"""

from __future__ import annotations

import sys

import numpy as np

from vigil.data.attacks import FAMILIES, f1_state, f2_load_redistribution, make_family, p_reference
from vigil.data.measurements import kcl_residuals, load_telemetry
from vigil.data.splits import chrono_split, week_split
from vigil.utils import SYSTEMS, data_dir, get_logger, load_config, results_dir, save_json

E3_RHO = (0.05, 0.1, 0.2, 0.3, 0.5)
E3_TAU = (0.1, 0.2, 0.3, 0.4, 0.5)
E5_K = (1, 2, 4, 8)


def subset(idx: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Seeded subset of a split, sorted."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, int(round(frac * len(idx))), replace=False))


def build(name: str) -> None:
    """Generate every attack set of one system and record dataset statistics."""
    log = get_logger(f"datasets.{name}", f"datasets_{name}.log")
    cfg = load_config(name)
    dcfg = cfg["data"]
    tel = load_telemetry(name)
    grid = tel.grid
    splits = week_split(tel.ok, dcfg["window"])
    chrono = chrono_split(tel.ok, dcfg["window"])
    p_ref = p_reference(grid, tel.z[splits["train"]])
    base = dcfg["attack_seed"]
    frac = dcfg["attack_fraction"]
    out: dict[str, np.ndarray] = {}
    stats: dict = {"system": name, "split_sizes": {k: int(len(v)) for k, v in splits.items()},
                   "chrono_sizes": {k: int(len(v)) for k, v in chrono.items()}}
    for k, fam in enumerate(FAMILIES):
        idx = subset(splits["test"], frac, base + 10 * k)
        aset = make_family(fam, grid, tel, idx, np.random.default_rng(base + 10 * k + 1), p_ref)
        out.update(aset.to_arrays(f"test_{fam}"))
        stats[f"test_{fam}"] = {"n": int(len(idx)), "mean_cost": float(aset.cost.mean()),
                                "mean_true_buses": float(aset.labels.sum(1).mean()),
                                "frac_no_effect": float((aset.labels.sum(1) == 0).mean())}
        log.info("%s test %s: %s", name, fam, stats[f"test_{fam}"])
    for k, fam in enumerate(("F1", "F4")):
        idx = subset(splits["val"], frac, base + 100 + 10 * k)
        aset = make_family(fam, grid, tel, idx, np.random.default_rng(base + 101 + 10 * k), p_ref)
        out.update(aset.to_arrays(f"val_{fam}"))
    idx = subset(splits["train"], 0.5, base + 200)
    out.update(f1_state(grid, tel, idx, np.random.default_rng(base + 201), p_ref).to_arrays("train_F1"))
    e_idx = subset(splits["test"], frac, base + 300)
    for k, rho in enumerate(E3_RHO):
        aset = f1_state(grid, tel, e_idx, np.random.default_rng(base + 310 + k), p_ref, k=2, rho=rho)
        out.update(aset.to_arrays(f"e3rho_{k}"))
    for k, tau in enumerate(E3_TAU):
        aset = f2_load_redistribution(grid, tel, e_idx, np.random.default_rng(base + 330 + k), tau=tau)
        out.update(aset.to_arrays(f"e3tau_{k}"))
    for k, kk in enumerate(E5_K):
        aset = f1_state(grid, tel, e_idx, np.random.default_rng(base + 350 + k), p_ref, k=kk)
        out.update(aset.to_arrays(f"e5k_{k}"))
        stats[f"e5_k{kk}_mean_true_buses"] = float(aset.labels.sum(1).mean())
    for k, fam in enumerate(FAMILIES if len(chrono["test"]) else ()):
        idx = subset(chrono["test"], frac, base + 400 + 10 * k)
        aset = make_family(fam, grid, tel, idx, np.random.default_rng(base + 401 + 10 * k), p_ref)
        out.update(aset.to_arrays(f"chrono_{fam}"))
    np.savez(data_dir() / f"{name}_attacks.npz", p_ref=p_ref, **out)
    sample = tel.z[splits["test"][:500]].astype(np.float64)
    res_p, res_q = kcl_residuals(grid, sample)
    stats["kcl_noisy_rms"] = float(np.sqrt(np.mean(res_p ** 2 + res_q ** 2)))
    save_json(stats, results_dir() / f"dataset_stats_{name}.json")
    log.info("saved attack sets for %s", name)


if __name__ == "__main__":
    for system in sys.argv[1:] or SYSTEMS:
        build(system)
