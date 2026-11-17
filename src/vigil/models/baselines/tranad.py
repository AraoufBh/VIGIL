"""B5: TranAD, a transformer with focus-score self-conditioning and two decoders."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from vigil.models.common import (Detector, FitContext, MinMaxScaler, ScoreInput, channel_to_bus_max,
                                 history, train_torch)


class TranADNet(nn.Module):
    """Two-phase reconstruction of the last window element on min-max scaled data with
    sigmoid outputs; the input projection maps the window plus focus score (2D features)
    to d_model, a CPU-sized simplification."""

    def __init__(self, n_feats: int, window: int, d_model: int, heads: int = 4, ff: int = 128):
        super().__init__()
        self.inp = nn.Linear(2 * n_feats, d_model)
        self.tgt = nn.Linear(n_feats, d_model)
        self.pos = nn.Parameter(torch.zeros(window, d_model))
        self.scale = math.sqrt(d_model)
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, 1, enable_nested_tensor=False)
        self.dec1 = nn.TransformerDecoder(nn.TransformerDecoderLayer(d_model, heads, ff, 0.1,
                                                                     batch_first=True), 1)
        self.dec2 = nn.TransformerDecoder(nn.TransformerDecoderLayer(d_model, heads, ff, 0.1,
                                                                     batch_first=True), 1)
        self.out = nn.Sequential(nn.Linear(d_model, n_feats), nn.Sigmoid())

    def _encode(self, src: torch.Tensor, focus: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mem = self.encoder(self.inp(torch.cat([src, focus], -1)) * self.scale + self.pos)
        return self.tgt(src[:, -1:, :]), mem

    def forward(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tgt, mem = self._encode(src, torch.zeros_like(src))
        x1 = self.out(self.dec1(tgt, mem))
        tgt, mem = self._encode(src, (x1 - src) ** 2)
        x2 = self.out(self.dec2(tgt, mem))
        return x1[:, 0], x2[:, 0]


class TranADDetector(Detector):
    """Channel score 0.5 (x1 - x)^2 + 0.5 (x2 - x)^2 at the current step; global mean."""

    name = "TranAD"

    def __init__(self, cfg: dict, hp: dict):
        self.cfg = cfg
        self.hp = {"window": 8, "d_model": 64, "batch": 64, "lr": 1e-3, "iters": cfg["baselines"]["iters"], **hp}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _win(self, idx, zc, zsrc) -> torch.Tensor:
        past = history(zsrc, idx, self.hp["window"] - 1)
        return torch.from_numpy(self.scaler(np.concatenate([past, zc[:, None, :]], 1)))

    def fit(self, ctx: FitContext) -> dict:
        torch.manual_seed(ctx.seed)
        self.scaler, self.grid = MinMaxScaler.fit(ctx.z[ctx.splits["train"]]), ctx.grid
        self.net = TranADNet(ctx.grid.n_channels, self.hp["window"], self.hp["d_model"])
        tr = ctx.splits["train"]
        iters, batch = self.hp["iters"], self.hp["batch"]
        per_epoch = max(1, len(tr) // batch)
        state = {"it": 0}

        def step(r):
            n_ep = 1 + state["it"] // per_epoch
            state["it"] += 1
            idx = r.choice(tr, batch)
            x = self._win(idx, ctx.z[idx], ctx.z)
            x1, x2 = self.net(x)
            last = x[:, -1]
            return (1 / n_ep) * ((x1 - last) ** 2).mean() + (1 - 1 / n_ep) * ((x2 - last) ** 2).mean()

        return train_torch(self.net, step, iters, self.hp["lr"], 0.0, ctx.seed, ctx.log)

    @torch.no_grad()
    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for s in range(0, len(inp.idx), 512):
            x = self._win(inp.idx[s:s + 512], inp.zc[s:s + 512], inp.zsrc)
            x1, x2 = self.net(x)
            last = x[:, -1]
            out.append((0.5 * (x1 - last) ** 2 + 0.5 * (x2 - last) ** 2).numpy())
        ch = np.concatenate(out)
        return ch.mean(axis=1), channel_to_bus_max(self.grid, ch)
