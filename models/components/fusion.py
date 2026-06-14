"""Gated fusion between quantitative and news representations."""

from __future__ import annotations

import torch
from torch import nn


class GatedFusion(nn.Module):
    def __init__(self, d_quant: int, d_news: int) -> None:
        super().__init__()
        self.news_proj = nn.Linear(d_news, d_quant)
        self.gate = nn.Linear(d_quant + d_news, d_quant)

    def forward(self, h_quant: torch.Tensor, h_news: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate(torch.cat([h_quant, h_news], dim=-1)))
        news = self.news_proj(h_news)
        return gate * h_quant + (1 - gate) * news
