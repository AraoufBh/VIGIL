"""FASE selection and scoring of the extended attack sets for every final model.

Final models per system: VIGIL (selected configuration), VIGIL-GNN (no ridge base),
VIGIL-linear, VIGIL-linear without own history ("spatial"), BDD, FASE (configuration
selected on validation AUROC), Isolation Forest, and the six learned baselines trained with
the budget of VIGIL (configuration selected by scripts/06_train_experiments.py). Models that
are not trained yet are skipped; the script is idempotent.

Usage:
  python scripts/07_score_models.py --fase-select
  python scripts/07_score_models.py [--systems ...] [--seeds ...]
"""

from __future__ import annotations

import argparse
import importlib.util

import numpy as np
import torch

from vigil.conformal import binomial_interval, conformal_pvalues
from vigil.evaluate import score_path, score_sets, val_metrics
from vigil.train import get_trained, load_system, model_path
from vigil.utils import REPO_ROOT, SYSTEMS, get_logger, load_config, load_json, results_dir, save_json

_spec = importlib.util.spec_from_file_location("experiments", REPO_ROOT / "scripts" / "06_train_experiments.py")
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)

EXTENDED_SETS = ["test_F1R", "test_F6"]
EPISODES = ["ep_F1_step", "ep_F2_step", "ep_F3_step", "ep_F6_step", "ep_F1_ramp8", "ep_F2_ramp8",
            "ep_F1_ramp24"]
FASE_GRID = [("f1", {"a": 1.0, "b": 0.0, "aggregate": "mean"}),
             ("f2", {"a": 0.8, "b": 0.2, "aggregate": "mean"}),
             ("f3", {"a": 0.8, "b": 0.2, "aggregate": "topq"})]


def fase_select(system: str) -> None:
    log = get_logger(f"fase.{system}", f"fase_select_{system}.log")
    cfg = load_config(system)
    sd = load_system(system, cfg)
    for tag, hp in FASE_GRID:
        out_file = exp.selection_dir() / f"{system}_FASE_{tag}.json"
        if out_file.exists():
            continue
        det, info = get_trained(sd, "FASE", hp, 0, tag, log)
        sc = score_sets(det, sd, exp.VAL_SETS, score_path(system, "FASE", tag, 0), log)
        met = val_metrics(sc)
        cal = sc["cal"][0]
        met["val_fpr"] = float((conformal_pvalues(cal, sc["val"][0]) <= 0.01).mean())
        lo, hi = binomial_interval(len(sc["val"][0]), 0.01)
        met.update({"fpr_lo": lo, "fpr_hi": hi, "system": system, "method": "FASE", "tag": tag,
                    "hp": hp, "fit_seconds": info.get("fit_seconds", 0.0)})
        save_json(met, out_file)
        log.info("%s FASE %s val AUROC %.4f", system, tag, met["auroc"])


def fase_best(system: str) -> tuple[str, dict] | None:
    rows = []
    for tag, _ in FASE_GRID:
        path = exp.selection_dir() / f"{system}_FASE_{tag}.json"
        if not path.exists():
            return None
        rows.append(load_json(path))
    best = sorted(rows, key=lambda r: (-r["auroc"], r["tag"]))[0]
    return best["tag"], best["hp"]


def final_models(system: str) -> list[tuple[str, str, dict | None, bool]]:
    """(method, tag, hp, train_if_missing) of every final model of one system."""
    sel = load_json(results_dir() / "selected.json")[system]
    out = [("VIGIL", sel["VIGIL"]["tag"], sel["VIGIL"]["hp"], False),
           ("VIGIL-linear", "c1", {}, True),
           ("VIGIL-linear", "spatial", {"own_history": False}, True),
           ("BDD", "c1", {}, True)]
    fb = fase_best(system)
    if fb is not None:
        out.append(("FASE", fb[0], fb[1], True))
    out.append(("IForest", sel["IForest"]["tag"], sel["IForest"]["hp"], False))
    out.append(("VIGIL", "gnn", None, False))
    for method in exp.LEARNED:
        best = exp.best_config(system, method)
        if best is not None:
            out.append((method, best[0], best[1], False))
    return out


def sets_for(system: str, method: str, tag: str, seed: int, cfg: dict) -> list[str]:
    aux = seed in cfg["eval"]["seeds_aux"]
    sets = exp.MAIN_SETS + EXTENDED_SETS
    if aux:
        sets = sets + EPISODES
    if method in ("VIGIL-linear", "FASE") and tag != "spatial":
        if aux and system == "case118":
            sets = sets + exp.E3_SETS
        if seed == 0:
            sets = sets + ["val", "val_F1", "val_F4"]
    if method == "BDD" and seed == 0:
        sets = sets + ["val", "val_F1", "val_F4"]
    return sets


def run(systems: list[str], seeds: list[int]) -> None:
    for seed in seeds:
        for system in systems:
            log = get_logger(f"score.{system}", f"score_{system}.log")
            cfg = load_config(system)
            sd = None
            for method, tag, hp, train in final_models(system):
                if method in ("BDD", "FASE") and seed != 0:
                    continue
                if tag == "spatial" and seed not in cfg["eval"]["seeds_aux"]:
                    continue
                if not train and not model_path(system, method, tag, seed).exists():
                    continue
                job = (f"gnn_{system}_s{seed}" if tag == "gnn" else
                       f"bmain_{system}_{method}_s{seed}" if method in exp.LEARNED else None)
                if job is not None and not (exp.queue_dir("done") / job).exists():
                    continue  # still being trained and scored by scripts/06_train_experiments.py
                sd = sd or load_system(system, cfg)
                det, _ = get_trained(sd, method, hp, seed, tag, log)
                score_sets(det, sd, sets_for(system, method, tag, seed, cfg),
                           score_path(system, method, tag, seed), log)
                log.info("scored %s %s %s s%d", system, method, tag, seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--fase-select", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.fase_select:
        for system in args.systems:
            fase_select(system)
    else:
        run(args.systems, args.seeds or load_config(args.systems[0])["eval"]["seeds_main"])
