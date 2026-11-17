"""B3: USAD, two adversarially trained autoencoders sharing one encoder."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from vigil.models.common import (Detector, FitContext, MinMaxScaler, ScoreInput, channel_to_bus_max,
                                 history)


def _dense(sizes: list[int], last: nn.Module) -> nn.Sequential:
    layers: list[nn.Module] = []
    for k in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[k], sizes[k + 1]))
        layers.append(nn.ReLU() if k < len(sizes) - 2 else last)
    return nn.Sequential(*layers)


class USADNet(nn.Module):
    def __init__(self, n_in: int, hidden: int, latent: int):
        super().__init__()
        self.enc = _dense([n_in, hidden, hidden // 2, latent], nn.ReLU())
        self.dec1 = _dense([latent, hidden // 2, hidden, n_in], nn.Sigmoid())
        self.dec2 = _dense([latent, hidden // 2, hidden, n_in], nn.Sigmoid())

    def forward(self, x: torch.Tensor):
        z = self.enc(x)
        w1, w2 = self.dec1(z), self.dec2(z)
        w3 = self.dec2(self.enc(w1))
        return w1, w2, w3


class USADDetector(Detector):
    """Windows of W_u steps ending at the current step, min-max scaled to [0, 1] with
    sigmoid decoders as in the original design; score from the current step."""

    name = "USAD"

    def __init__(self, cfg: dict, hp: dict):
        self.cfg = cfg
        self.hp = {"window": 5, "hidden": 256, "latent": 32, "batch": 64,
                   "lr": 1e-3, "alpha": 0.5, "iters": cfg["baselines"]["iters"], **hp}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _windows(self, idx: np.ndarray, zc: np.ndarray, zsrc: np.ndarray) -> np.ndarray:
        w = self.hp["window"]
        past = history(zsrc, idx, w - 1)
        win = np.concatenate([past, zc[:, None, :]], axis=1)
        return self.scaler(win).reshape(len(idx), -1)

    def fit(self, ctx: FitContext) -> dict:
        torch.manual_seed(ctx.seed)
        self.scaler, self.grid = MinMaxScaler.fit(ctx.z[ctx.splits["train"]]), ctx.grid
        d = ctx.grid.n_channels
        self.net = USADNet(self.hp["window"] * d, self.hp["hidden"], self.hp["latent"])
        opt1 = torch.optim.Adam(list(self.net.enc.parameters()) + list(self.net.dec1.parameters()),
                                lr=self.hp["lr"])
        opt2 = torch.optim.Adam(list(self.net.enc.parameters()) + list(self.net.dec2.parameters()),
                                lr=self.hp["lr"])
        rng = np.random.default_rng(ctx.seed)
        idx_all = ctx.splits["train"]
        iters, batch = self.hp["iters"], self.hp["batch"]
        per_epoch = max(1, len(idx_all) // batch)
        t0 = time.time()
        for it in range(iters):
            n_ep = 1 + it // per_epoch
            idx = rng.choice(idx_all, batch)
            x = torch.from_numpy(self._windows(idx, ctx.z[idx], ctx.z))
            w1, w2, w3 = self.net(x)
            loss1 = (1 / n_ep) * ((x - w1) ** 2).mean() + (1 - 1 / n_ep) * ((x - w3) ** 2).mean()
            opt1.zero_grad()
            loss1.backward()
            opt1.step()
            w1, w2, w3 = self.net(x)
            loss2 = (1 / n_ep) * ((x - w2) ** 2).mean() - (1 - 1 / n_ep) * ((x - w3) ** 2).mean()
            opt2.zero_grad()
            loss2.backward()
            opt2.step()
        self.net.eval()
        return {"train_seconds": time.time() - t0}

    @torch.no_grad()
    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        d = self.grid.n_channels
        a = self.hp["alpha"]
        out = []
        for s in range(0, len(inp.idx), 512):
            sl = slice(s, s + 512)
            x = torch.from_numpy(self._windows(inp.idx[sl], inp.zc[sl], inp.zsrc))
            w1, _, w3 = self.net(x)
            err = a * (x - w1) ** 2 + (1 - a) * (x - w3) ** 2
            out.append(err[:, -d:].numpy())
        ch = np.concatenate(out)
        return ch.mean(axis=1), channel_to_bus_max(self.grid, ch)
