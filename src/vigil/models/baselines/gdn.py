"""B4: GDN, a learned sensor graph with attention-based forecasting of each channel."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vigil.models.common import (Detector, FitContext, ScoreInput, channel_to_bus_max, history,
                                 train_torch)


class GDNNet(nn.Module):
    """Sensor embeddings define a top-k graph; graph attention forecasts x_i(t)."""

    def __init__(self, n_sensors: int, window: int, emb: int, topk: int, hidden: int):
        super().__init__()
        self.emb = nn.Embedding(n_sensors, emb)
        nn.init.kaiming_uniform_(self.emb.weight, a=5 ** 0.5)
        self.lin = nn.Linear(window, emb, bias=False)
        self.att_i = nn.Parameter(torch.randn(2 * emb) * 0.1)
        self.att_j = nn.Parameter(torch.randn(2 * emb) * 0.1)
        self.bn = nn.BatchNorm1d(emb)
        self.out = nn.Sequential(nn.Linear(emb, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.topk = topk

    def neighbors(self) -> torch.Tensor:
        v = F.normalize(self.emb.weight, dim=1)
        sim = v @ v.T
        sim.fill_diagonal_(-2.0)
        nbr = sim.topk(self.topk, dim=1).indices
        own = torch.arange(v.shape[0])[:, None]
        return torch.cat([own, nbr], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x has shape (B, N, w); returns forecasts of shape (B, N)."""
        b, n, _ = x.shape
        v = self.emb.weight
        idx = self.neighbors()
        wx = self.lin(x)
        g = torch.cat([v.expand(b, n, -1), wx], -1)
        logits = F.leaky_relu((g @ self.att_i)[:, :, None] + (g @ self.att_j)[:, idx], 0.2)
        att = logits.softmax(-1)
        z = F.relu((att[..., None] * wx[:, idx]).sum(2))
        z = self.bn(z.reshape(b * n, -1)).reshape(b, n, -1)
        return self.out(F.relu(z) * v).squeeze(-1)


class GDNDetector(Detector):
    """Score: forecast error normalized by its median and interquartile range on clean
    validation data; global score is the maximum over channels."""

    name = "GDN"

    def __init__(self, cfg: dict, hp: dict):
        self.cfg = cfg
        self.hp = {"window": 5, "emb": 32, "topk": 10, "hidden": 64, "batch": 32,
                   "lr": 1e-3, "iters": cfg["baselines"]["iters"], **hp}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _io(self, idx, zc, zsrc):
        x = self.scaler(history(zsrc, idx, self.hp["window"])).transpose(0, 2, 1)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(self.scaler(zc))

    @torch.no_grad()
    def _errors(self, idx, zc, zsrc) -> np.ndarray:
        out = []
        for s in range(0, len(idx), 256):
            x, y = self._io(idx[s:s + 256], zc[s:s + 256], zsrc)
            out.append((self.net(x) - y).abs().numpy())
        return np.concatenate(out)

    def fit(self, ctx: FitContext) -> dict:
        torch.manual_seed(ctx.seed)
        self.scaler, self.grid = ctx.scaler, ctx.grid
        self.net = GDNNet(ctx.grid.n_channels, self.hp["window"], self.hp["emb"], self.hp["topk"],
                          self.hp["hidden"])
        tr = ctx.splits["train"]
        val = np.sort(np.random.default_rng(ctx.seed).choice(ctx.splits["val"], min(768, len(ctx.splits["val"])), replace=False))

        def step(r):
            idx = r.choice(tr, self.hp["batch"])
            x, y = self._io(idx, ctx.z[idx], ctx.z)
            return F.mse_loss(self.net(x), y)

        def val_loss() -> float:
            return float((self._errors(val, ctx.z[val], ctx.z) ** 2).mean())

        info = train_torch(self.net, step, self.hp["iters"], self.hp["lr"], 0.0, ctx.seed, ctx.log,
                           val_loss, 250)
        err = self._errors(ctx.splits["val"], ctx.z[ctx.splits["val"]], ctx.z)
        self.med = np.median(err, axis=0)
        q75, q25 = np.percentile(err, [75, 25], axis=0)
        self.iqr = np.maximum(q75 - q25, 1e-6)
        return info

    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        ch = (self._errors(inp.idx, inp.zc, inp.zsrc) - self.med) / self.iqr
        return ch.max(axis=1), channel_to_bus_max(self.grid, ch)
