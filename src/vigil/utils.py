"""Configuration, seeding, logging, and path helpers shared by all scripts."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICK = os.environ.get("VIGIL_QUICK", "0") == "1"
SYSTEMS = ("case14",) if QUICK else ("case14", "case57", "case118")


def data_dir() -> Path:
    """Directory that holds cached simulation arrays (regenerated, not versioned)."""
    default = REPO_ROOT / "data" / ("quick" if QUICK else "cache")
    path = Path(os.environ.get("VIGIL_DATA", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir() -> Path:
    """Directory that holds small CSV and JSON result files."""
    default = REPO_ROOT / ("results_quick" if QUICK else "results")
    path = Path(os.environ.get("VIGIL_RESULTS", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    """Directory for run logs."""
    path = REPO_ROOT / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def merge_dicts(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_dicts(out[key], value)
        else:
            out[key] = value
    return out


def load_config(system: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load configs/default.yaml merged with the system file and optional overrides."""
    with open(REPO_ROOT / "configs" / "default.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    sys_file = REPO_ROOT / "configs" / "systems" / f"{system}.yaml"
    if sys_file.exists():
        with open(sys_file, encoding="utf-8") as fh:
            cfg = merge_dicts(cfg, yaml.safe_load(fh) or {})
    if QUICK:
        with open(REPO_ROOT / "configs" / "quick.yaml", encoding="utf-8") as fh:
            cfg = merge_dicts(cfg, yaml.safe_load(fh))
    if overrides:
        cfg = merge_dicts(cfg, overrides)
    cfg["system"] = system
    return cfg


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (if available) for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """Return a logger that writes to stderr and, optionally, to logs/<log_file>."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file:
        handler = logging.FileHandler(logs_dir() / log_file)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def save_json(obj: Any, path: Path) -> None:
    """Write a JSON file with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=float)


def load_json(path: Path) -> Any:
    """Read a JSON file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
