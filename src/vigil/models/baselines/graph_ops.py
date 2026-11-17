"""Dense normalized graph operators shared by the graph baselines."""

from __future__ import annotations

import numpy as np
import torch

from vigil.data.measurements import GridModel


def normalized_adjacency(grid: GridModel, self_loops: bool = False) -> torch.Tensor:
    """D^{-1/2} A D^{-1/2} of the bus graph (parallel branches merged)."""
    a = np.zeros((grid.n, grid.n), dtype=np.float32)
    for u, v in grid.graph.edges():
        a[u, v] = a[v, u] = 1.0
    if self_loops:
        a += np.eye(grid.n, dtype=np.float32)
    d = a.sum(axis=1)
    inv = 1.0 / np.sqrt(np.maximum(d, 1e-9))
    return torch.from_numpy(inv[:, None] * a * inv[None, :])


def scaled_laplacian(grid: GridModel) -> torch.Tensor:
    """Chebyshev-scaled Laplacian 2 L / lambda_max - I with lambda_max = 2, i.e. -A_norm."""
    return -normalized_adjacency(grid)
