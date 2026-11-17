"""Validation runs for model selection: VIGIL design runs, VIGIL-linear, BDD, Isolation Forest.

Every run trains seed 0 on the training split and is scored on validation data with F1 and
F4 attacks; the configuration with the highest validation AUROC is selected per system.

Usage:
  python scripts/04_select_models.py --shard 0/2      # run half of the jobs
  python scripts/04_select_models.py --summarize      # write selection.csv and selected.json
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
import yaml

from vigil.conformal import binomial_interval, conformal_pvalues
from vigil.evaluate import score_path, score_sets, val_metrics
from vigil.train import get_trained, load_system
from vigil.utils import (QUICK, REPO_ROOT, SYSTEMS, get_logger, load_config, load_json,
                         results_dir, save_json)

VAL_SETS = ["val", "val_F1", "val_F4", "cal"]


def jobs(systems: list[str], methods: list[str] | None,
         tags: list[str] | None = None) -> list[tuple[str, str, str, dict]]:
    with open(REPO_ROOT / "configs" / "selection.yaml", encoding="utf-8") as fh:
        grid = yaml.safe_load(fh)
    out = []
    for system in systems:
        for method, runs in grid.items():
            if methods and method not in methods:
                continue
            for run in runs[:1] if QUICK else runs:
                if tags and run["tag"] not in tags:
                    continue
                if QUICK or system in run.get("systems", systems):
                    out.append((system, method, run["tag"], run.get("hp", {})))
    return out


def run_job(system: str, method: str, tag: str, hp: dict) -> None:
    out_file = results_dir() / "selection" / f"{system}_{method}_{tag}.json"
    if out_file.exists():
        return
    log = get_logger(f"sel.{system}.{method}.{tag}", f"select_{system}_{method}_{tag}.log")
    cfg = load_config(system)
    sd = load_system(system, cfg)
    det, info = get_trained(sd, method, hp, 0, tag, log)
    sc = score_sets(det, sd, VAL_SETS, score_path(system, method, tag, 0), log)
    met = val_metrics(sc)
    cal = sc["cal"][0]
    small = sd.sets["val_F1"].magnitude <= 0.2
    met["tpr_f1_small"] = float((conformal_pvalues(cal, sc["val_F1"][0][small]) <= 0.01).mean())
    met["tpr_f1"] = float((conformal_pvalues(cal, sc["val_F1"][0]) <= 0.01).mean())
    met["val_fpr"] = float((conformal_pvalues(cal, sc["val"][0]) <= 0.01).mean())
    lo, hi = binomial_interval(len(sc["val"][0]), 0.01)
    met.update({"fpr_lo": lo, "fpr_hi": hi, "fit_seconds": info.get("fit_seconds", 0.0),
                "n_params": info.get("n_params", 0), "best_val": info.get("best_val", np.nan),
                "system": system, "method": method, "tag": tag, "hp": hp})
    save_json(met, out_file)
    log.info("%s %s %s %s", system, method, tag, {k: met[k] for k in ("auroc", "auroc_F1", "auroc_F4")})


def summarize(csv_only: bool = False) -> None:
    rows = [load_json(p) for p in sorted((results_dir() / "selection").glob("*.json"))]
    df = pd.DataFrame(rows)
    df["hp"] = df["hp"].astype(str)
    df.to_csv(results_dir() / "selection.csv", index=False)
    if csv_only:
        return
    selected: dict = {}
    for (system, method), grp in pd.DataFrame(rows).groupby(["system", "method"]):
        best = grp.sort_values(["auroc", "tag"], ascending=[False, True]).iloc[0]
        selected.setdefault(system, {})[method] = {"tag": best["tag"], "hp": best["hp"],
                                                   "val_auroc": float(best["auroc"]),
                                                   "n_runs": int(len(grp))}
    save_json(selected, results_dir() / "selected.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--csv-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.summarize:
        summarize(args.csv_only)
    else:
        k, n = (int(x) for x in args.shard.split("/"))
        for j, job in enumerate(jobs(args.systems, args.methods, args.tags)):
            if j % n == k:
                run_job(*job)
