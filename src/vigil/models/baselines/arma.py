"""B7: supervised ARMA graph neural network for joint detection and localization."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vigil.models.baselines.graph_ops import normalized_adjacency
from vigil.models.baselines.supervised import fit_supervised
from vigil.models.common import Detector, FitContext, ScoreInput, bus_features


class ARMAConv(nn.Module):
    """ARMA graph filter: K parallel stacks of T recursive propagations with shared weights."""

    def __init__(self, n_in: int, n_out: int, adj: torch.Tensor, stacks: int = 2, steps: int = 2):
        super().__init__()
        self.init = nn.Parameter(torch.randn(stacks, n_in, n_out) / np.sqrt(n_in))
        self.weight = nn.Parameter(torch.randn(stacks, n_out, n_out) / np.sqrt(n_out))
        self.root = nn.Parameter(torch.randn(stacks, n_in, n_out) / np.sqrt(n_in))
        self.bias = nn.Parameter(torch.zeros(stacks, 1, n_out))
        self.register_buffer("adj", adj)
        self.steps = steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x.unsqueeze(1)
        out = xs @ self.init
        root = xs @ self.root
        for t in range(self.steps):
            prop = self.adj @ out
            out = F.relu(prop + root + self.bias)
            if t < self.steps - 1:
                out = out @ self.weight
        return out.mean(1)


class ARMANet(nn.Module):
    def __init__(self, adj: torch.Tensor, hidden: int, layers: int):
        super().__init__()
        dims = [7] + [hidden] * layers
        self.convs = nn.ModuleList(ARMAConv(dims[k], dims[k + 1], adj) for k in range(layers))
        self.bus_head = nn.Linear(hidden, 1)
        self.graph_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor):
        h = x
        for conv in self.convs:
            h = conv(h)
        pooled = torch.cat([h.mean(1), h.max(1).values], -1)
        return self.graph_head(pooled).squeeze(-1), self.bus_head(h).squeeze(-1)


class ARMADetector(Detector):
    """Detection score: graph-level probability; localization: bus probabilities > 0.5."""

    name = "ARMA-GNN"
    supervised = True

    def __init__(self, cfg: dict, hp: dict):
        self.cfg = cfg
        self.hp = {"hidden": 64, "layers": 2, "batch": 64, "lr": 1e-3, "iters": cfg["baselines"]["iters"], **hp}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _x(self, idx: np.ndarray, zc: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(bus_features(self.grid, self.scaler(zc)))

    def fit(self, ctx: FitContext) -> dict:
        torch.manual_seed(ctx.seed)
        self.scaler, self.grid = ctx.scaler, ctx.grid
        self.net = ARMANet(normalized_adjacency(ctx.grid), self.hp["hidden"], self.hp["layers"])
        return fit_supervised(self.net, ctx, self._x, self.hp["iters"], self.hp["batch"], self.hp["lr"])

    @torch.no_grad()
    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        gs, bs = [], []
        for s in range(0, len(inp.idx), 512):
            g, b = self.net(self._x(inp.idx[s:s + 512], inp.zc[s:s + 512]))
            gs.append(torch.sigmoid(g).numpy())
            bs.append(torch.sigmoid(b).numpy())
        return np.concatenate(gs), np.concatenate(bs)
