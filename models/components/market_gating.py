"""Market-guided feature gating."""

from __future__ import annotations

import torch
from torch import nn


class MarketGuidedGating(nn.Module):
    def __init__(self, d_feat: int, d_market: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_market, d_feat)

    def forward(self, x: torch.Tensor, market_feat: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate(market_feat)).unsqueeze(1)
        return x * gate
