"""Training runs of VIGIL-GNN, the ablation, the equal-budget baselines, and the drift study.

Jobs, in priority order:
  gnn      VIGIL-GNN (selected VIGIL configuration without the ridge base), five seeds
  abl118   ablation on IEEE 118 at the full budget of the selected configuration
  bsel     learned baselines with the budget of VIGIL, three configurations per system, seed 0
  bmain    learned baselines, configuration selected on validation AUROC, five seeds
  chrono   VIGIL, VIGIL-linear, and BDD on the chronological split (drift study)

Several workers can run at once: a job is claimed with an exclusive lock file and marked
done when its model is trained and its standard sets are scored. Interrupted jobs are
re-run after removing results/queue/locks.

Usage:
  python scripts/06_train_experiments.py --worker      # run jobs until the queue is empty
  python scripts/06_train_experiments.py --status
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
import traceback

import numpy as np
import torch
import yaml

from vigil.conformal import binomial_interval, conformal_pvalues
from vigil.data.attacks import FAMILIES
from vigil.evaluate import score_path, score_sets, val_metrics
from vigil.train import get_trained, load_system, model_path
from vigil.utils import QUICK, REPO_ROOT, SYSTEMS, get_logger, load_config, load_json, results_dir, save_json

VAL_SETS = ["val", "val_F1", "val_F4", "cal"]
E3_SETS = [f"e3rho_{k}" for k in range(5)] + [f"e3tau_{k}" for k in range(5)]
E5_SETS = [f"e5k_{k}" for k in range(4)]
MAIN_SETS = ["cal", "test"] + [f"test_{f}" for f in FAMILIES] + E5_SETS
CHRONO_SETS = ["cal", "test", "val"] + [f"chrono_{f}" for f in FAMILIES]
LEARNED = ("USAD", "GDN", "TranAD", "CR-GAE", "ARMA-GNN", "DLLD")
ORDER = ("case118", "case57", "case14")


def exp_cfg() -> dict:
    with open(REPO_ROOT / "configs" / "experiments.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def queue_dir(sub: str):
    path = results_dir() / "queue" / sub
    path.mkdir(parents=True, exist_ok=True)
    return path


def selection_dir():
    path = results_dir() / "selection_baselines"
    path.mkdir(parents=True, exist_ok=True)
    return path


def vigil_hp(system: str) -> dict:
    return dict(load_json(results_dir() / "selected.json")[system]["VIGIL"]["hp"])


def best_config(system: str, method: str) -> tuple[str, dict] | None:
    """Configuration with the highest validation AUROC among the three equal-budget runs."""
    rows = []
    for run in exp_cfg()["baselines"][method]:
        path = selection_dir() / f"{system}_{method}_{run['tag']}.json"
        if not path.exists():
            return None
        rows.append(load_json(path))
    best = sorted(rows, key=lambda r: (-r["auroc"], r["tag"]))[0]
    return best["tag"], best["hp"]


# --------------------------------------------------------------------------- job bodies

def run_gnn(system: str, seed: int) -> None:
    log = get_logger(f"exp.gnn.{system}.{seed}", f"exp_gnn_{system}_s{seed}.log")
    cfg = load_config(system)
    sd = load_system(system, cfg)
    hp = vigil_hp(system)
    hp["linear_base"] = False
    if system == "case118" and seed == 0:
        # validation run v8 is exactly this configuration and seed
        src, dst = model_path(system, "VIGIL", "v8", 0), model_path(system, "VIGIL", "gnn", 0)
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)
    det, _ = get_trained(sd, "VIGIL", hp, seed, "gnn", log)
    sets = MAIN_SETS + (["val", "val_F1", "val_F4"] if seed == 0 else [])
    score_sets(det, sd, sets, score_path(system, "VIGIL", "gnn", seed), log)


def run_abl(variant: str, seed: int) -> None:
    system = "case118"
    log = get_logger(f"exp.abl.{variant}.{seed}", f"exp_abl118_{variant}_s{seed}.log")
    cfg = load_config(system)
    sd = load_system(system, cfg)
    hp = vigil_hp(system)
    hp.update(exp_cfg()["ablation118"]["variants"][variant])
    tag = f"abl_{variant}"
    det, _ = get_trained(sd, "VIGIL", hp, seed, tag, log)
    score_sets(det, sd, ["cal", "test"] + [f"test_{f}" for f in FAMILIES],
               score_path(system, "VIGIL", tag, seed), log)


def run_bsel(system: str, method: str, tag: str, hp: dict) -> None:
    out_file = selection_dir() / f"{system}_{method}_{tag}.json"
    if out_file.exists():
        return
    log = get_logger(f"exp.bsel.{system}.{method}.{tag}", f"exp_bsel_{system}_{method}_{tag}.log")
    cfg = load_config(system)
    sd = load_system(system, cfg)
    hp = dict(hp)
    hp["iters"] = exp_cfg()["budget"][system]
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
    log.info("%s %s %s val AUROC %.4f", system, method, tag, met["auroc"])


def run_bmain(system: str, method: str, seed: int) -> None:
    tag, hp = best_config(system, method)
    log = get_logger(f"exp.bmain.{system}.{method}.{seed}", f"exp_bmain_{system}_{method}_s{seed}.log")
    cfg = load_config(system)
    sd = load_system(system, cfg)
    det, _ = get_trained(sd, method, hp, seed, tag, log)
    sets = list(MAIN_SETS)
    if seed in cfg["eval"]["seeds_aux"]:
        if system == "case118":
            sets += E3_SETS
        if method == "CR-GAE":
            sets.append("val")
    score_sets(det, sd, sets, score_path(system, method, tag, seed), log)


def run_chrono(system: str, method: str) -> None:
    log = get_logger(f"exp.chrono.{system}.{method}", f"exp_chrono_{system}_{method}.log")
    cfg = load_config(system)
    sd = load_system(system, cfg, chrono=True)
    sel = load_json(results_dir() / "selected.json")[system][method]
    tag = f"chrono_{sel['tag']}"
    det, _ = get_trained(sd, method, sel["hp"], 0, tag, log)
    score_sets(det, sd, CHRONO_SETS, score_path(system, method, tag, 0), log)


# --------------------------------------------------------------------------- queue

def job_list() -> list[tuple[str, callable, tuple, callable]]:
    """(name, function, arguments, readiness test) in priority order."""
    r = exp_cfg()
    always = lambda: True  # noqa: E731
    jobs = []
    seeds_main = load_config("case14")["eval"]["seeds_main"]

    def gnn(system):
        for seed in seeds_main:
            jobs.append((f"gnn_{system}_s{seed}", run_gnn, (system, seed), always))

    def bsel(system):
        for method in LEARNED:
            for run in r["baselines"][method]:
                jobs.append((f"bsel_{system}_{method}_{run['tag']}", run_bsel,
                             (system, method, run["tag"], run["hp"]), always))

    def bmain(system):
        for seed in seeds_main:
            for method in LEARNED:
                jobs.append((f"bmain_{system}_{method}_s{seed}", run_bmain, (system, method, seed),
                             (lambda s=system, m=method: best_config(s, m) is not None)))

    def abl(seeds):
        for seed in seeds:
            for variant in r["ablation118"]["variants"]:
                jobs.append((f"abl118_{variant}_s{seed}", run_abl, (variant, seed), always))

    for system in ORDER:
        if system not in SYSTEMS:
            continue
        gnn(system)
        if system == "case118":
            abl([0])
        bsel(system)
        bmain(system)
        if system == "case118" and not QUICK:
            # the chronological split needs a full simulated year
            for chrono_system in ORDER:
                for method in r["chrono"]["methods"]:
                    jobs.append((f"chrono_{chrono_system}_{method}", run_chrono, (chrono_system, method), always))
    if "case118" in SYSTEMS:
        abl([s for s in r["ablation118"]["seeds"] if s != 0])
    return jobs


def claim(name: str) -> bool:
    try:
        fd = os.open(queue_dir("locks") / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def worker(only: str | None = None) -> None:
    done, failed = queue_dir("done"), queue_dir("failed")
    log = get_logger("exp.queue", "exp_queue.log")
    while True:
        jobs = [j for j in job_list() if only is None or j[0].startswith(only)]
        remaining = [j for j in jobs if not (done / j[0]).exists() and not (failed / j[0]).exists()]
        if not remaining:
            log.info("queue empty, worker %d exits", os.getpid())
            return
        ran = False
        for name, fn, args, ready in remaining:
            if not ready() or not claim(name):
                continue
            t0 = time.time()
            log.info("start %s (pid %d)", name, os.getpid())
            try:
                fn(*args)
                (done / name).write_text(f"{time.time() - t0:.0f}\n")
                log.info("done %s in %.0f s", name, time.time() - t0)
            except Exception:  # noqa: BLE001
                (failed / name).write_text(traceback.format_exc())
                log.error("failed %s\n%s", name, traceback.format_exc())
            ran = True
            break
        if not ran:
            time.sleep(20)


def status() -> None:
    done, failed, locks = queue_dir("done"), queue_dir("failed"), queue_dir("locks")
    jobs = job_list()
    n_done = sum((done / j[0]).exists() for j in jobs)
    running = [j[0] for j in jobs if (locks / j[0]).exists() and not (done / j[0]).exists()
               and not (failed / j[0]).exists()]
    print(f"{n_done}/{len(jobs)} done; running: {running}; "
          f"failed: {[p.name for p in failed.iterdir()]}")
    nxt = [j[0] for j in jobs if not (locks / j[0]).exists()][:6]
    print("next:", nxt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", default=None, help="run only jobs whose name starts with this prefix")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.status:
        status()
    else:
        worker(args.only)
