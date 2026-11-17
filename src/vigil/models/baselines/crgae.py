"""B6: convolutional recurrent graph autoencoder (CR-GAE) trained on benign data.

Chebyshev graph convolutions encode each step of the window, a GRU runs over time per bus,
attention pools the time steps, and a Chebyshev decoder reconstructs the current-step bus
features. The bus score is the reconstruction error of that bus.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vigil.models.baselines.graph_ops import scaled_laplacian
from vigil.models.common import Detector, FitContext, ScoreInput, bus_features, history, train_torch


class ChebConv(nn.Module):
    def __init__(self, n_in: int, n_out: int, order: int, lap: torch.Tensor):
        super().__init__()
        self.lins = nn.ModuleList(nn.Linear(n_in, n_out, bias=(k == 0)) for k in range(order))
        self.register_buffer("lap", lap)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_prev, t_cur = x, self.lap @ x
        out = self.lins[0](t_prev)
        if len(self.lins) > 1:
            out = out + self.lins[1](t_cur)
        for k in range(2, len(self.lins)):
            t_prev, t_cur = t_cur, 2 * (self.lap @ t_cur) - t_prev
            out = out + self.lins[k](t_cur)
        return out


class CRGAENet(nn.Module):
    def __init__(self, lap: torch.Tensor, hidden: int, order: int):
        super().__init__()
        self.enc = ChebConv(7, hidden, order, lap)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.att = nn.Linear(hidden, 1)
        self.dec = ChebConv(hidden, hidden, order, lap)
        self.out = nn.Linear(hidden, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x has shape (B, W, n, 7); returns the reconstruction of step W, shape (B, n, 7)."""
        b, w, n, _ = x.shape
        h = F.relu(self.enc(x))
        seq, _ = self.gru(h.permute(0, 2, 1, 3).reshape(b * n, w, -1))
        alpha = self.att(torch.tanh(seq)).softmax(1)
        ctx = (alpha * seq).sum(1).view(b, n, -1)
        return self.out(F.relu(self.dec(ctx)))


class CRGAEDetector(Detector):
    name = "CR-GAE"

    def __init__(self, cfg: dict, hp: dict):
        self.cfg = cfg
        self.hp = {"window": 8, "hidden": 32, "order": 3, "batch": 64, "lr": 1e-3, "iters": cfg["baselines"]["iters"], **hp}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _x(self, idx, zc, zsrc) -> torch.Tensor:
        past = history(zsrc, idx, self.hp["window"] - 1)
        win = self.scaler(np.concatenate([past, zc[:, None, :]], 1))
        return torch.from_numpy(bus_features(self.grid, win))

    @torch.no_grad()
    def _bus_err(self, idx, zc, zsrc) -> np.ndarray:
        out = []
        for s in range(0, len(idx), 256):
            x = self._x(idx[s:s + 256], zc[s:s + 256], zsrc)
            out.append(((self.net(x) - x[:, -1]) ** 2).sum(-1).numpy())
        return np.concatenate(out)

    def fit(self, ctx: FitContext) -> dict:
        torch.manual_seed(ctx.seed)
        self.scaler, self.grid = ctx.scaler, ctx.grid
        self.net = CRGAENet(scaled_laplacian(ctx.grid), self.hp["hidden"], self.hp["order"])
        tr = ctx.splits["train"]
        val = np.sort(np.random.default_rng(ctx.seed).choice(ctx.splits["val"], min(768, len(ctx.splits["val"])), replace=False))

        def step(r):
            idx = r.choice(tr, self.hp["batch"])
            x = self._x(idx, ctx.z[idx], ctx.z)
            return F.mse_loss(self.net(x), x[:, -1])

        def val_loss() -> float:
            return float(self._bus_err(val, ctx.z[val], ctx.z).mean())

        return train_torch(self.net, step, self.hp["iters"], self.hp["lr"], 0.0, ctx.seed, ctx.log,
                           val_loss, 250)

    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        bus = self._bus_err(inp.idx, inp.zc, inp.zsrc)
        return bus.mean(axis=1), bus
