"""Training loop shared by the supervised baselines (trained on F1 attacks only)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from vigil.models.common import FitContext, train_torch


def fit_supervised(net: torch.nn.Module, ctx: FitContext, featurize: Callable, iters: int,
                   batch: int, lr: float) -> dict:
    """Balanced batches of clean training steps and F1-attacked training steps.

    featurize(idx, zc) returns model inputs; the network returns (graph_logit, bus_logits).
    The loss is binary cross-entropy on the sample label plus the multilabel bus loss.
    Early stopping uses the validation loss on clean and F1 validation samples only, so
    that no other attack family informs training.
    """
    tr = ctx.splits["train"]
    att = ctx.train_attacks
    n = ctx.grid.n

    def loss_of(x, y, ybus):
        g, b = net(x)
        loss_b = F.binary_cross_entropy_with_logits(b, ybus) if b is not None else 0.0
        loss_g = F.binary_cross_entropy_with_logits(g, y) if g is not None else 0.0
        return loss_g + loss_b

    def step(r: np.random.Generator):
        half = batch // 2
        ci = r.choice(tr, half)
        ai = r.integers(0, len(att.idx), batch - half)
        idx = np.concatenate([ci, att.idx[ai]])
        zc = np.concatenate([ctx.z[ci], att.za[ai]])
        y = torch.from_numpy(np.r_[np.zeros(half), np.ones(batch - half)].astype(np.float32))
        ybus = torch.from_numpy(np.concatenate([np.zeros((half, n)), att.labels[ai]]).astype(np.float32))
        return loss_of(featurize(idx, zc), y, ybus)

    rng = np.random.default_rng(ctx.seed)
    val_clean = np.sort(rng.choice(ctx.splits["val"], min(512, len(ctx.splits["val"])), replace=False))
    val_sets = [(val_clean, ctx.z[val_clean], np.zeros(len(val_clean)), np.zeros((len(val_clean), n)))]
    for key, aset in ctx.val_attacks.items():
        if key != "val_F1":
            continue
        val_sets.append((aset.idx, aset.za, np.ones(len(aset.idx)), aset.labels.astype(np.float64)))

    def val_loss() -> float:
        tot, cnt = 0.0, 0
        for idx, zc, y, ybus in val_sets:
            for s in range(0, len(idx), 256):
                sl = slice(s, s + 256)
                loss = loss_of(featurize(idx[sl], zc[sl]),
                               torch.from_numpy(y[sl].astype(np.float32)),
                               torch.from_numpy(ybus[sl].astype(np.float32)))
                tot += float(loss) * len(idx[sl])
                cnt += len(idx[sl])
        return tot / cnt

    return train_torch(net, step, iters, lr, 1e-4, ctx.seed, ctx.log, val_loss, 250)
