"""MLP baseline over flattened stock windows."""

from __future__ import annotations

import torch
from torch import nn


class MLPBaseline(nn.Module):
    def __init__(self, d_feat: int, window_size: int, hidden_dims: list[int] | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        hidden_dims = hidden_dims or [256, 128, 64]
        dims = [d_feat * window_size, *hidden_dims]
        layers: list[nn.Module] = []
        for left, right in zip(dims, dims[1:]):
            layers.extend([nn.Linear(left, right), nn.GELU(), nn.Dropout(dropout)])
        layers.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(start_dim=1)).squeeze(-1)
