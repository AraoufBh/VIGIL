"""Test runs of VIGIL, BDD, and Isolation Forest with the selected configurations.

The seed-0 model of each method is the model of its selected validation run; seeds 1 to 4
are trained with the same configuration. The test split is scored once. VIGIL-linear,
VIGIL-GNN, FASE, and the learned baselines are trained by scripts 06 and 07.

Usage: python scripts/05_train_main.py --shard 0/2
"""

from __future__ import annotations

import argparse

import torch

from vigil.data.attacks import FAMILIES
from vigil.evaluate import score_path, score_sets
from vigil.train import get_trained, load_system
from vigil.utils import SYSTEMS, get_logger, load_config, load_json, results_dir

E3_SETS = [f"e3rho_{k}" for k in range(5)] + [f"e3tau_{k}" for k in range(5)]
E5_SETS = [f"e5k_{k}" for k in range(4)]


def sets_for(system: str, method: str, seed: int) -> list[str]:
    """Sets scored for one run: detection and localization use five seeds, sensitivity three."""
    names = ["cal", "test"] + [f"test_{f}" for f in FAMILIES] + E5_SETS
    if seed in load_config(system)["eval"]["seeds_aux"]:
        if system == "case118":
            names += E3_SETS
        if method == "VIGIL":
            names.append("trainsub")
    return names


def jobs(systems: list[str], methods: list[str] | None,
         only_seeds: list[int] | None = None) -> list[tuple[str, str, int]]:
    selected = load_json(results_dir() / "selected.json")
    out = []
    for system in systems:
        seeds = only_seeds or load_config(system)["eval"]["seeds_main"]
        for method in selected[system]:
            if method == "VIGIL-linear" or (methods and method not in methods):
                continue
            for seed in ([0] if method == "BDD" else seeds):
                if method == "BDD" and only_seeds and 0 not in only_seeds:
                    continue
                out.append((system, method, seed))
    out.sort(key=lambda j: (j[2], j[0] != "case118", j[1] != "VIGIL"))
    return out


def run_job(system: str, method: str, seed: int) -> None:
    sel = load_json(results_dir() / "selected.json")[system][method]
    log = get_logger(f"main.{system}.{method}.{seed}", f"main_{system}_{method}_s{seed}.log")
    cfg = load_config(system)
    sd = load_system(system, cfg)
    det, _ = get_trained(sd, method, sel["hp"], seed, sel["tag"], log)
    score_sets(det, sd, sets_for(system, method, seed), score_path(system, method, sel["tag"], seed), log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    torch.set_num_threads(1)
    k, n = (int(x) for x in args.shard.split("/"))
    for j, job in enumerate(jobs(args.systems, args.methods, args.seeds)):
        if j % n == k:
            run_job(*job)
