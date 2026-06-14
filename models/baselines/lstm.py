"""LSTM baseline over stock windows."""

from __future__ import annotations

import torch
from torch import nn


class LSTMBaseline(nn.Module):
    def __init__(self, d_feat: int, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.1, bidirectional: bool = False) -> None:
        super().__init__()
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=d_feat,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=recurrent_dropout,
            bidirectional=bidirectional,
            batch_first=True,
        )
        multiplier = 2 if bidirectional else 1
        self.head = nn.Linear(hidden_size * multiplier, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :]).squeeze(-1)
