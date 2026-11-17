"""Detector registry, data loading per system, and model training with caching."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from vigil.data.attacks import AttackSet
from vigil.data.measurements import Telemetry, load_telemetry
from vigil.data.splits import chrono_split, week_split
from vigil.models.common import Detector, FitContext, Standardizer
from vigil.utils import merge_dicts, data_dir

METHODS = ("VIGIL", "BDD", "IForest", "USAD", "GDN", "TranAD", "CR-GAE", "ARMA-GNN", "DLLD")
SUPERVISED = ("ARMA-GNN", "DLLD")
UNSUPERVISED = tuple(m for m in METHODS if m not in SUPERVISED and m != "VIGIL")


def build_detector(method: str, cfg: dict, hp: dict | None = None) -> Detector:
    """Instantiate a detector; hp overrides the method's default hyperparameters."""
    hp = hp or {}
    if method in ("VIGIL", "VIGIL-linear"):
        full = merge_dicts(cfg, {"model": {k: v for k, v in hp.items() if k != "score"}})
        if "score" in hp:
            full = merge_dicts(full, {"score": hp["score"]})
        if method == "VIGIL":
            from vigil.models.vigil import VigilDetector
            return VigilDetector(full)
        from vigil.models.baselines.linear import VigilLinear
        return VigilLinear(full)
    if method == "BDD":
        from vigil.models.baselines.bdd import BDDChi2
        return BDDChi2(cfg)
    if method == "FASE":
        from vigil.models.baselines.fase import FASEDetector
        return FASEDetector(cfg, hp)
    if method == "IForest":
        from vigil.models.baselines.iforest import IForestDetector
        return IForestDetector(cfg, hp)
    if method == "USAD":
        from vigil.models.baselines.usad import USADDetector
        return USADDetector(cfg, hp)
    if method == "GDN":
        from vigil.models.baselines.gdn import GDNDetector
        return GDNDetector(cfg, hp)
    if method == "TranAD":
        from vigil.models.baselines.tranad import TranADDetector
        return TranADDetector(cfg, hp)
    if method == "CR-GAE":
        from vigil.models.baselines.crgae import CRGAEDetector
        return CRGAEDetector(cfg, hp)
    if method == "ARMA-GNN":
        from vigil.models.baselines.arma import ARMADetector
        return ARMADetector(cfg, hp)
    if method == "DLLD":
        from vigil.models.baselines.dlld import DLLDDetector
        return DLLDDetector(cfg, hp)
    raise ValueError(method)


@dataclass
class SystemData:
    """Telemetry, splits, standardizer, and attack sets of one system."""

    name: str
    cfg: dict
    tel: Telemetry
    splits: dict[str, np.ndarray]
    scaler: Standardizer
    sets: dict[str, AttackSet]
    slack_angle: float


def load_system(name: str, cfg: dict, chrono: bool = False) -> SystemData:
    """Load cached telemetry and attack sets; chrono=True uses the chronological split."""
    tel = load_telemetry(name)
    window = cfg["data"]["window"]
    splits = chrono_split(tel.ok, window) if chrono else week_split(tel.ok, window)
    scaler = Standardizer.fit(tel.z[splits["train"]])
    sets: dict[str, AttackSet] = {}
    for fname in (f"{name}_attacks.npz", f"{name}_attacks_extended.npz"):
        if not (data_dir() / fname).exists():
            continue
        with np.load(data_dir() / fname) as data:
            prefixes = sorted({k.rsplit("_", 1)[0] for k in data.files if k.endswith("_idx")})
            for prefix in prefixes:
                fams = [tok for tok in prefix.split("_") if tok.startswith("F")]
                family = fams[-1] if fams else ("F2" if prefix.startswith("e3tau") else "F1")
                sets[prefix] = AttackSet.from_arrays(family, prefix, data)
    slack = tel.grid.slack
    slack_angle = float(np.angle(tel.volt[np.flatnonzero(tel.ok)[0], slack]))
    return SystemData(name, cfg, tel, splits, scaler, sets, slack_angle)


def fit_context(sd: SystemData, cfg: dict, seed: int, log: logging.Logger) -> FitContext:
    """Training context; supervised detectors also receive the F1 training attacks."""
    return FitContext(sd.tel.grid, sd.tel.z, sd.splits, sd.scaler, cfg, seed, log,
                      cfg["data"]["window"], sd.sets.get("train_F1"),
                      {k: v for k, v in sd.sets.items() if k.startswith("val_")}, sd.slack_angle)


def model_path(system: str, method: str, tag: str, seed: int) -> Path:
    path = data_dir() / "models" / system / method / f"{tag}_s{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_trained(sd: SystemData, method: str, hp: dict | None, seed: int, tag: str,
                log: logging.Logger, cfg: dict | None = None) -> tuple[Detector, dict]:
    """Return a trained detector, loading it from the cache when available."""
    path = model_path(sd.name, method, tag, seed)
    if path.exists():
        payload = torch.load(path, weights_only=False)
        return payload["detector"], payload["info"]
    cfg = cfg or sd.cfg
    torch.manual_seed(seed)
    np.random.seed(seed)
    det = build_detector(method, cfg, hp)
    t0 = time.time()
    info = det.fit(fit_context(sd, det.cfg if hasattr(det, "cfg") else cfg, seed, log))
    info = dict(info or {})
    info["fit_seconds"] = time.time() - t0
    info["n_params"] = det.n_params()
    torch.save({"detector": det, "info": info}, path)
    return det, info
