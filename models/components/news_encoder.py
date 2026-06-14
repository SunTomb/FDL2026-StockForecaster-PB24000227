"""News sentiment feature encoder."""

from __future__ import annotations

import torch
from torch import nn


class NewsEncoder(nn.Module):
    def __init__(self, d_input: int = 4, d_news: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_input, d_news), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_news, d_news))

    def forward(self, news_feat: torch.Tensor) -> torch.Tensor:
        return self.net(news_feat)
