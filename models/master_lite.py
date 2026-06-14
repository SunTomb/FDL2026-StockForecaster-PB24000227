"""MASTER-Lite model for A-share short-term return scoring."""

from __future__ import annotations

import torch
from torch import nn

from models.components.fusion import GatedFusion
from models.components.market_gating import MarketGuidedGating
from models.components.news_encoder import NewsEncoder
from models.components.prediction_head import PredictionHead
from models.components.temporal_encoder import IntraStockTransformer


class MasterLite(nn.Module):
    def __init__(
        self,
        d_feat: int,
        d_market: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        d_news: int = 64,
        news_input_dim: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.market_gating = MarketGuidedGating(d_feat=d_feat, d_market=d_market)
        self.d_market = d_market
        self.news_input_dim = news_input_dim
        self.temporal = IntraStockTransformer(d_feat=d_feat, d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=dropout)
        self.news_encoder = NewsEncoder(d_input=news_input_dim, d_news=d_news, dropout=dropout)
        self.fusion = GatedFusion(d_quant=d_model, d_news=d_news)
        self.head = PredictionHead(d_model=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor, market_feat: torch.Tensor, news_feat: torch.Tensor | None = None) -> torch.Tensor:
        gated = self.market_gating(x, market_feat)
        quant_hidden = self.temporal(gated)
        if news_feat is None:
            news_feat = torch.zeros(x.shape[0], 4, dtype=x.dtype, device=x.device)
        news_hidden = self.news_encoder(news_feat)
        fused = self.fusion(quant_hidden, news_hidden)
        return self.head(fused)
