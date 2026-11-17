"""Telemetry loss and computational cost on IEEE 118 with the final models.

loss        VIGIL treats missing channels as masked inputs; the three strongest learned
            competitors of the main comparison receive last-observation-carried-forward
            values. Calibration data pass through the same loss process (three seeds).
efficiency  parameters, training time, stored size, and median single-thread latency per
            step (scoring, bus p-values, and BH) of every final model (seed 0).

Usage: python scripts/09_loss_efficiency.py loss [--setting k] | loss --merge | efficiency
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import pickle
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from vigil.conformal import bus_pvalues
from vigil.data.attacks import FAMILIES
from vigil.evaluate import load_scores, make_input, score_path
from vigil.localization import benjamini_hochberg
from vigil.metrics import detection_metrics
from vigil.models.common import ScoreInput, locf
from vigil.train import SUPERVISED, load_system, model_path
from vigil.utils import REPO_ROOT, get_logger, load_config


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


metrics = _load("metrics", "08_compute_metrics.py")
SYSTEM = "case118"
SETTINGS = [("loss", 0.05), ("loss", 0.1), ("loss", 0.2), ("loss", 0.3), ("outage", 0.05)]
LEARNED_OR_IF = ("IForest", "USAD", "GDN", "TranAD", "CR-GAE", "ARMA-GNN", "DLLD")


def availability(grid, steps: int, kind: str, value: float, seed: int) -> np.ndarray:
    """Availability bits: independent channel loss, or a fraction of gateways fully missing."""
    rng = np.random.default_rng(seed)
    if kind == "loss":
        return (rng.random((steps, grid.n_channels)) >= value).astype(np.float32)
    out = rng.random((steps, grid.n)) < value
    return (~out[:, grid.ch_bus]).astype(np.float32)


def model_bytes(det) -> int:
    """Serialized size of the learned parameters (state dict, or pickled estimator)."""
    buf = io.BytesIO()
    net = getattr(det, "net", None)
    if isinstance(net, nn.Module):
        torch.save(net.state_dict(), buf)
    elif hasattr(det, "model"):
        pickle.dump(det.model, buf)
    elif hasattr(det, "coef"):
        np.savez(buf, *det.coef)
    return buf.getbuffer().nbytes


def latency_ms(det, sd, cal_bus: np.ndarray | None, method: str, runs: int) -> float:
    """Median single-thread latency of one time step: scoring, bus p-values, and BH."""
    base = make_input(sd, "test")
    times = []
    for r in range(runs + 10):
        one = base.subset(slice(r % 500, r % 500 + 1))
        t0 = time.perf_counter()
        _, bus = det.score(one)
        if cal_bus is not None and bus is not None and method not in SUPERVISED:
            benjamini_hochberg(bus_pvalues(cal_bus, bus), 0.1)
        if r >= 10:
            times.append(time.perf_counter() - t0)
    return 1000.0 * float(np.median(times))


def competitors(k: int = 3) -> list[str]:
    det = pd.read_csv(metrics.out_dir() / "detection.csv")
    means = det[det.system == SYSTEM].groupby("method")["auroc"].mean()
    means = means[[m for m in means.index if m in LEARNED_OR_IF]]
    return list(means.sort_values(ascending=False).index[:k])


def loss_setting(j: int) -> None:
    out = metrics.out_dir() / "loss_settings"
    out.mkdir(exist_ok=True)
    path = out / f"setting_{j}.csv"
    if path.exists():
        return
    log = get_logger(f"loss.{j}", "telemetry_loss.log")
    kind, value = SETTINGS[j]
    cfg = load_config(SYSTEM)
    alpha = cfg["conformal"]["alpha"]
    sd = load_system(SYSTEM, cfg)
    avail = availability(sd.tel.grid, len(sd.tel.z), kind, value, 500 + j)
    z_locf = locf(sd.tel.z, avail)
    index = metrics.model_index(SYSTEM)

    def inp(name: str, native: bool) -> ScoreInput:
        base = make_input(sd, name)
        if native:
            return ScoreInput(base.idx, base.zc, sd.tel.z, avail[base.idx], avail)
        zc = np.where(avail[base.idx] > 0, base.zc, z_locf[base.idx - 1])
        return ScoreInput(base.idx, zc.astype(np.float32), z_locf)

    rows = []
    for label in ["VIGIL"] + competitors():
        meth, tag, _ = index[label]
        for seed in cfg["eval"]["seeds_aux"]:
            det = torch.load(model_path(SYSTEM, meth, tag, seed), weights_only=False)["detector"]
            native = det.handles_missing
            cal = det.score(inp("cal", native))[0]
            neg = det.score(inp("test", native))[0]
            pos = np.concatenate([det.score(inp(f"test_{f}", native))[0] for f in FAMILIES])
            m = detection_metrics(cal, neg, pos, alpha)
            rows.append({"method": label, "seed": seed, "kind": kind, "value": value, **m})
            log.info("%s %s=%.2f seed %d: %s", label, kind, value, seed, m)
    pd.DataFrame(rows).to_csv(path, index=False)


def loss_merge() -> None:
    cfg = load_config(SYSTEM)
    alpha = cfg["conformal"]["alpha"]
    index = metrics.model_index(SYSTEM)
    rows = []
    for label in ["VIGIL"] + competitors():
        meth, tag, _ = index[label]
        for seed in cfg["eval"]["seeds_aux"]:
            sc = load_scores(score_path(SYSTEM, meth, tag, seed))
            pos = np.concatenate([sc[f"test_{f}"][0] for f in FAMILIES])
            rows.append({"method": label, "seed": seed, "kind": "loss", "value": 0.0,
                         **detection_metrics(sc["cal"][0], sc["test"][0], pos, alpha)})
    parts = [pd.read_csv(p) for p in sorted((metrics.out_dir() / "loss_settings").glob("setting_*.csv"))]
    pd.concat([pd.DataFrame(rows)] + parts, ignore_index=True).to_csv(metrics.out_dir() / "telemetry_loss.csv",
                                                                       index=False)


def efficiency() -> None:
    log = get_logger("efficiency", "efficiency.log")
    cfg = load_config(SYSTEM)
    sd = load_system(SYSTEM, cfg)
    det_csv = pd.read_csv(metrics.out_dir() / "detection.csv")
    auroc = det_csv[det_csv.system == SYSTEM].groupby("method")["auroc"].mean()
    rows = []
    for label, (meth, tag, _) in metrics.model_index(SYSTEM).items():
        if label == "VIGIL-linear-S" or not model_path(SYSTEM, meth, tag, 0).exists():
            continue
        payload = torch.load(model_path(SYSTEM, meth, tag, 0), weights_only=False)
        det, info = payload["detector"], payload["info"]
        sc = load_scores(score_path(SYSTEM, meth, tag, 0))
        lat = latency_ms(det, sd, sc["cal"][1], meth, 300 if meth in ("BDD", "FASE") else 1000)
        base = getattr(det, "base", None)
        ridge = sum(int(b.size) for b in base.coef) if base is not None else 0
        net_params = int(info.get("n_params", 0)) if meth != "VIGIL-linear" else 0
        rows.append({"method": label, "params": net_params + ridge, "ridge_params": ridge,
                     "train_s": float(info.get("fit_seconds", 0.0)),
                     "size_kb": (model_bytes(det) if meth != "VIGIL-linear" else 0) / 1024 + 4 * ridge / 1024,
                     "latency_ms": lat,
                     "auroc": float(auroc.get(label, np.nan))})
        log.info("%s", rows[-1])
    pd.DataFrame(rows).to_csv(metrics.out_dir() / "efficiency.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["loss", "efficiency"])
    ap.add_argument("--setting", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.part == "efficiency":
        efficiency()
    elif args.merge:
        loss_merge()
    else:
        for j in ([args.setting] if args.setting is not None else range(len(SETTINGS))):
            loss_setting(j)
