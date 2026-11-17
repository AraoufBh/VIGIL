"""Extended attack sets: target buses of the standard test sets, F1R, F6, and episodes.

The standard test sets of scripts/02_build_datasets.py are regenerated with their seeds to
record the buses whose state (F1 to F3), channels (F4), or reports (F5) the attacker sets;
the regenerated telemetry is checked to be identical to the cached sets. F1R (F1 restricted
to loaded PQ buses), F6 (consistent state replay), and the persistent and ramped episodes go
to <system>_attacks_extended.npz, and the target buses to <system>_targets.npz.

Usage: python scripts/03_build_extended_attacks.py [systems...]
"""

from __future__ import annotations

import sys

import numpy as np

from vigil.data.attacks import FAMILIES, f1_state, make_family, p_reference
from vigil.data.episodes import (episode_onsets, f1_restricted, f6_state_replay,
                                 make_episodes, restricted_targets)
from vigil.data.measurements import load_telemetry
from vigil.data.splits import week_split
from vigil.utils import SYSTEMS, data_dir, get_logger, load_config, results_dir, save_json

E5_K = (1, 2, 4, 8)
EPISODE_SETS = (("F1", "step"), ("F2", "step"), ("F3", "step"), ("F6", "step"),
                ("F1", "ramp8"), ("F2", "ramp8"), ("F1", "ramp24"))
N_EPISODES = 120


def subset(idx: np.ndarray, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, int(round(frac * len(idx))), replace=False))


def describe(aset) -> dict:
    return {"n": int(len(aset.idx)), "mean_cost": float(aset.cost.mean()),
            "mean_true_buses": float(aset.labels.sum(1).mean()),
            "mean_targets": float(aset.targets.sum(1).mean()),
            "frac_no_effect": float((aset.labels.sum(1) == 0).mean())}


def build(name: str) -> None:
    log = get_logger(f"attacks.{name}", f"extended_attacks_{name}.log")
    cfg = load_config(name)
    dcfg = cfg["data"]
    tel = load_telemetry(name)
    grid = tel.grid
    splits = week_split(tel.ok, dcfg["window"])
    p_ref = p_reference(grid, tel.z[splits["train"]])
    base, frac = dcfg["attack_seed"], dcfg["attack_fraction"]
    targets: dict[str, np.ndarray] = {}
    stats: dict = {"system": name, "restricted_target_buses": int(restricted_targets(grid, tel).sum())}
    with np.load(data_dir() / f"{name}_attacks.npz") as cached:
        for k, fam in enumerate(FAMILIES):
            idx = subset(splits["test"], frac, base + 10 * k)
            aset = make_family(fam, grid, tel, idx, np.random.default_rng(base + 10 * k + 1), p_ref)
            assert np.array_equal(aset.za, cached[f"test_{fam}_za"]), fam
            targets[f"test_{fam}"] = aset.targets
            stats[f"test_{fam}"] = describe(aset)
        e_idx = subset(splits["test"], frac, base + 300)
        for k, kk in enumerate(E5_K):
            aset = f1_state(grid, tel, e_idx, np.random.default_rng(base + 350 + k), p_ref, k=kk)
            assert np.array_equal(aset.za, cached[f"e5k_{k}_za"]), kk
            targets[f"e5k_{k}"] = aset.targets
    out: dict[str, np.ndarray] = {}
    aset = f1_restricted(grid, tel, subset(splits["test"], frac, base), np.random.default_rng(base + 501), p_ref)
    out.update(aset.to_arrays("test_F1R"))
    targets["test_F1R"], stats["test_F1R"] = aset.targets, describe(aset)
    aset = f6_state_replay(grid, tel, subset(splits["test"], frac, base + 510), np.random.default_rng(base + 511))
    out.update(aset.to_arrays("test_F6"))
    targets["test_F6"], stats["test_F6"] = aset.targets, describe(aset)
    onsets = episode_onsets(splits["test"], dcfg["window"], N_EPISODES, np.random.default_rng(base + 600))
    stats["n_episodes"] = int(len(onsets))
    for j, (fam, kind) in enumerate(EPISODE_SETS):
        aset, ep, kk = make_episodes(fam, kind, grid, tel, onsets, np.random.default_rng(base + 610 + j), p_ref)
        prefix = f"ep_{fam}_{kind}"
        out.update(aset.to_arrays(prefix))
        out[f"{prefix}_episode"], out[f"{prefix}_k"] = ep, kk
        targets[prefix], stats[prefix] = aset.targets, describe(aset)
        log.info("%s %s: %s", name, prefix, stats[prefix])
    np.savez(data_dir() / f"{name}_attacks_extended.npz", onsets=onsets, **out)
    np.savez(data_dir() / f"{name}_targets.npz", **targets)
    save_json(stats, results_dir() / f"attack_stats_{name}.json")
    log.info("saved extended attack sets for %s", name)


if __name__ == "__main__":
    for system in sys.argv[1:] or SYSTEMS:
        build(system)
