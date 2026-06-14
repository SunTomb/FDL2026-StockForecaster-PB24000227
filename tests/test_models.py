"""Tests for MASTER-Lite model modules and baselines."""

from __future__ import annotations

import unittest

import torch

from models.baselines.gru import GRUBaseline
from models.baselines.lstm import LSTMBaseline
from models.baselines.mlp import MLPBaseline
from models.components.fusion import GatedFusion
from models.components.market_gating import MarketGuidedGating
from models.components.news_encoder import NewsEncoder
from models.components.prediction_head import PredictionHead
from models.master_lite import MasterLite


class ModelTests(unittest.TestCase):
    def test_market_guided_gating_preserves_input_shape(self) -> None:
        module = MarketGuidedGating(d_feat=5, d_market=3)
        x = torch.ones(2, 4, 5)
        market = torch.randn(2, 3)

        output = module(x, market)

        self.assertEqual(tuple(output.shape), (2, 4, 5))
        self.assertTrue(torch.isfinite(output).all())

    def test_news_encoder_projects_sentiment_features(self) -> None:
        module = NewsEncoder(d_input=4, d_news=8, dropout=0.0)
        output = module(torch.randn(2, 4))

        self.assertEqual(tuple(output.shape), (2, 8))

    def test_gated_fusion_outputs_quant_dimension(self) -> None:
        module = GatedFusion(d_quant=16, d_news=8)
        output = module(torch.randn(2, 16), torch.randn(2, 8))

        self.assertEqual(tuple(output.shape), (2, 16))

    def test_prediction_head_returns_flat_scores(self) -> None:
        module = PredictionHead(d_model=16, dropout=0.0)
        output = module(torch.randn(3, 16))

        self.assertEqual(tuple(output.shape), (3,))

    def test_master_lite_forward_returns_one_score_per_sample(self) -> None:
        model = MasterLite(d_feat=6, d_market=4, d_model=16, nhead=4, num_layers=1, d_news=8, dropout=0.0)
        x = torch.randn(3, 5, 6)
        market = torch.randn(3, 4)
        news = torch.randn(3, 4)

        output = model(x, market, news)

        self.assertEqual(tuple(output.shape), (3,))
        self.assertTrue(torch.isfinite(output).all())

    def test_baselines_return_flat_scores(self) -> None:
        x = torch.randn(4, 5, 6)

        self.assertEqual(tuple(MLPBaseline(d_feat=6, window_size=5, hidden_dims=[8]).forward(x).shape), (4,))
        self.assertEqual(tuple(LSTMBaseline(d_feat=6, hidden_size=8, num_layers=1).forward(x).shape), (4,))
        self.assertEqual(tuple(GRUBaseline(d_feat=6, hidden_size=8, num_layers=1).forward(x).shape), (4,))


if __name__ == "__main__":
    unittest.main()
