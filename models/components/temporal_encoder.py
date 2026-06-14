"""Temporal Transformer encoder for per-stock windows."""

from __future__ import annotations

import torch
from torch import nn


class IntraStockTransformer(nn.Module):
    def __init__(self, d_feat: int, d_model: int = 128, nhead: int = 8, num_layers: int = 2, dropout: float = 0.1, max_len: int = 256) -> None:
        super().__init__()
        self.input_proj = nn.Linear(d_feat, d_model)
        self.positional = nn.Parameter(torch.zeros(1, max_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        hidden = self.input_proj(x) + self.positional[:, :seq_len, :]
        encoded = self.encoder(hidden)
        return encoded[:, -1, :]
