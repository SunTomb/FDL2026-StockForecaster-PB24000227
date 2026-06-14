"""Scalar prediction head for stock return scores."""

from __future__ import annotations

import torch
from torch import nn


class PredictionHead(nn.Module):
    def __init__(self, d_model: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = max(d_model // 2, 1)
        self.net = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden).squeeze(-1)
