"""B8: supervised CNN multilabel locational detector (DLLD-style)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from vigil.models.baselines.supervised import fit_supervised
from vigil.models.common import Detector, FitContext, ScoreInput


class DLLDNet(nn.Module):
    """1-D CNN over the measurement vector with one sigmoid output per bus."""

    def __init__(self, n_channels: int, n_bus: int, c1: int, c2: int, hidden: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, c1, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c2 * (n_channels // 4), hidden), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(hidden, n_bus))

    def forward(self, x: torch.Tensor):
        return None, self.head(self.conv(x.unsqueeze(1)))


class DLLDDetector(Detector):
    """Detection score: maximum bus probability; localization: bus probabilities > 0.5."""

    name = "DLLD"
    supervised = True

    def __init__(self, cfg: dict, hp: dict):
        self.cfg = cfg
        self.hp = {"c1": 32, "c2": 64, "batch": 64, "lr": 1e-3, "iters": cfg["baselines"]["iters"], **hp}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _x(self, idx: np.ndarray, zc: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(self.scaler(zc))

    def fit(self, ctx: FitContext) -> dict:
        torch.manual_seed(ctx.seed)
        self.scaler, self.grid = ctx.scaler, ctx.grid
        self.net = DLLDNet(ctx.grid.n_channels, ctx.grid.n, self.hp["c1"], self.hp["c2"])
        return fit_supervised(self.net, ctx, self._x, self.hp["iters"], self.hp["batch"], self.hp["lr"])

    @torch.no_grad()
    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for s in range(0, len(inp.idx), 512):
            _, b = self.net(self._x(inp.idx[s:s + 512], inp.zc[s:s + 512]))
            out.append(torch.sigmoid(b).numpy())
        bus = np.concatenate(out)
        return bus.max(axis=1), bus
