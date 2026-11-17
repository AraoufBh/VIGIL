"""Scoring of evaluation sets, score caching, and validation metrics."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from vigil.models.common import Detector, ScoreInput
from vigil.train import SystemData
from vigil.utils import data_dir

CLEAN_SETS = ("train", "val", "cal", "test")


def score_path(system: str, method: str, tag: str, seed: int) -> Path:
    path = data_dir() / "scores" / system / method / f"{tag}_s{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def make_input(sd: SystemData, name: str) -> ScoreInput:
    """ScoreInput for a clean split ("val", "cal", "test") or an attack set key."""
    if name in CLEAN_SETS or name == "trainsub":
        idx = sd.splits["train"][::4] if name == "trainsub" else sd.splits[name]
        return ScoreInput(idx, sd.tel.z[idx], sd.tel.z)
    aset = sd.sets[name]
    if name.startswith("ep_"):
        # persistent episodes: the history of an attacked step holds the earlier attacked
        # steps of its episode (episodes never overlap, see vigil.data.episodes)
        zsrc = np.array(sd.tel.z, dtype=np.float32, copy=True)
        zsrc[aset.idx] = aset.za
        return ScoreInput(aset.idx, aset.za, zsrc)
    return ScoreInput(aset.idx, aset.za, sd.tel.z)


def load_scores(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Read cached scores as {set name: (global, bus or None)}."""
    if not path.exists():
        return {}
    out = {}
    with np.load(path) as data:
        names = {k.split("__")[0] for k in data.files}
        for name in names:
            bus = data[f"{name}__b"] if f"{name}__b" in data.files else None
            out[name] = (data[f"{name}__g"], bus)
    return out


def save_scores(path: Path, scores: dict[str, tuple[np.ndarray, np.ndarray | None]]) -> None:
    arrays = {}
    for name, (glob, bus) in scores.items():
        arrays[f"{name}__g"] = glob.astype(np.float64)
        if bus is not None:
            arrays[f"{name}__b"] = bus.astype(np.float32)
    np.savez(path, **arrays)


def score_sets(det: Detector, sd: SystemData, names: list[str], path: Path,
               log=None) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Score every requested set not yet cached in path and update the cache."""
    scores = load_scores(path)
    todo = [n for n in names if n not in scores]
    for name in todo:
        t0 = time.time()
        scores[name] = det.score(make_input(sd, name))
        if log is not None:
            log.info("scored %s (%d samples, %.1f s)", name, len(scores[name][0]), time.time() - t0)
    if todo:
        save_scores(path, scores)
    return scores


def val_metrics(scores: dict) -> dict[str, float]:
    """Validation AUROC on F1 and F4 attacks against clean validation samples."""
    neg = scores["val"][0]
    out = {}
    pos_all = []
    for fam in ("F1", "F4"):
        pos = scores[f"val_{fam}"][0]
        pos_all.append(pos)
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        out[f"auroc_{fam}"] = float(roc_auc_score(y, np.r_[neg, pos]))
    pos = np.concatenate(pos_all)
    out["auroc"] = float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))
    return out
