"""Shared detector interface, input windows, and a small PyTorch training loop."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from vigil.data.attacks import AttackSet
from vigil.data.measurements import GridModel
from vigil.data.splits import calendar_features


@dataclass
class Standardizer:
    """Per-channel standardization with training statistics."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, z_train: np.ndarray) -> "Standardizer":
        return cls(z_train.mean(axis=0).astype(np.float32),
                   np.maximum(z_train.std(axis=0), 1e-6).astype(np.float32))

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return ((z - self.mean) / self.std).astype(np.float32)


@dataclass
class MinMaxScaler:
    """Per-channel min-max scaling to [0, 1] with training extremes (USAD and TranAD)."""

    lo: np.ndarray
    span: np.ndarray

    @classmethod
    def fit(cls, z_train: np.ndarray) -> "MinMaxScaler":
        lo, hi = z_train.min(axis=0), z_train.max(axis=0)
        return cls(lo.astype(np.float32), np.maximum(hi - lo, 1e-6).astype(np.float32))

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return ((z - self.lo) / self.span).astype(np.float32)


@dataclass
class FitContext:
    """Everything a detector may use for training (clean data, plus F1 for supervised)."""

    grid: GridModel
    z: np.ndarray
    splits: dict[str, np.ndarray]
    scaler: Standardizer
    cfg: dict
    seed: int
    log: logging.Logger
    window: int
    train_attacks: AttackSet | None = None
    val_attacks: dict[str, AttackSet] = field(default_factory=dict)
    slack_angle: float = 0.0


@dataclass
class ScoreInput:
    """Samples to score: time indices, current telemetry, and the history source."""

    idx: np.ndarray
    zc: np.ndarray
    zsrc: np.ndarray
    oc: np.ndarray | None = None
    osrc: np.ndarray | None = None

    def subset(self, sl: slice) -> "ScoreInput":
        return ScoreInput(self.idx[sl], self.zc[sl], self.zsrc,
                          None if self.oc is None else self.oc[sl], self.osrc)


class Detector:
    """Base class: fit on training data, return global and bus-level scores."""

    name = "base"
    supervised = False
    handles_missing = False
    has_bus_scores = True

    def fit(self, ctx: FitContext) -> dict:
        raise NotImplementedError

    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError

    def n_params(self) -> int:
        return 0


def history(zsrc: np.ndarray, idx: np.ndarray, window: int) -> np.ndarray:
    """History windows zsrc[t - W : t] for each t in idx, shape (N, W, D)."""
    offs = np.arange(-window, 0)
    return zsrc[idx[:, None] + offs[None, :]]


def calendar(idx: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Calendar features for the history steps (N, W, 4) and the current step (N, 4)."""
    offs = np.arange(-window, 0)
    return calendar_features(idx[:, None] + offs[None, :]), calendar_features(idx)


def locf(z: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """Last observation carried forward along time for missing entries (avail == 0)."""
    steps = z.shape[0]
    pos = np.where(avail > 0, np.arange(steps)[:, None], 0)
    np.maximum.accumulate(pos, axis=0, out=pos)
    return np.take_along_axis(z, pos, axis=0)


def bus_features(grid: GridModel, zs: np.ndarray) -> np.ndarray:
    """Seven standardized features per bus: P, Q, |V|, and mean and std of the
    bus-side branch-end P and Q. Input (..., D), output (..., n, 7)."""
    lead = zs.shape[:-1]
    flat = zs.reshape(-1, zs.shape[-1])
    n = grid.n
    out = np.zeros((flat.shape[0], n, 7), dtype=np.float32)
    out[:, :, 0] = flat[:, :n]
    out[:, :, 1] = flat[:, n:2 * n]
    out[:, :, 2] = flat[:, 2 * n:3 * n]
    inc = np.zeros((2 * grid.m, n), dtype=np.float32)
    inc[np.arange(2 * grid.m), grid.end_bus] = 1.0
    inc /= inc.sum(axis=0, keepdims=True)
    for k, chans in ((3, grid.end_p), (5, grid.end_q)):
        vals = flat[:, chans]
        mean = vals @ inc
        out[:, :, k] = mean
        out[:, :, k + 1] = np.sqrt(np.maximum((vals ** 2) @ inc - mean ** 2, 0.0))
    return out.reshape(*lead, n, 7)


def channel_to_bus_max(grid: GridModel, ch_scores: np.ndarray) -> np.ndarray:
    """Map channel scores (N, D) to bus scores (N, n) by the maximum over C_i."""
    out = np.empty((ch_scores.shape[0], grid.n), dtype=np.float64)
    for i, chans in enumerate(grid.bus_channels):
        out[:, i] = ch_scores[:, chans].max(axis=1)
    return out


def train_torch(model, step_loss: Callable[[np.random.Generator], "object"], iters: int,
                lr: float, weight_decay: float, seed: int, log: logging.Logger,
                val_loss: Callable[[], float] | None = None, eval_every: int = 250,
                warmup: int = 50) -> dict:
    """AdamW with linear warmup and cosine decay; keeps the state with the best val loss."""
    import torch

    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_at(it: int) -> float:
        if it < warmup:
            return (it + 1) / warmup
        return 0.5 * (1.0 + np.cos(np.pi * (it - warmup) / max(1, iters - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best, best_state, history_log = np.inf, None, []
    t0 = time.time()
    for it in range(iters):
        model.train()
        loss = step_loss(rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        last = it + 1 == iters
        if val_loss is not None and ((it + 1) % eval_every == 0 or last):
            model.eval()
            with torch.no_grad():
                v = float(val_loss())
            history_log.append((it + 1, float(loss.item()), v))
            log.info("iter %d train %.4f val %.4f (%.0f s)", it + 1, loss.item(), v, time.time() - t0)
            if v < best:
                best = v
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"train_seconds": time.time() - t0, "best_val": float(best), "curve": history_log}
