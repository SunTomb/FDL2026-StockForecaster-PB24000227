"""Tests for losses, metrics, and training utilities."""

from __future__ import annotations

import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from models.baselines.mlp import MLPBaseline
from models.losses import CombinedLoss, ic_loss, pairwise_rank_loss
from training.evaluator import compute_ic, evaluate_predictions
from training.trainer import train_one_epoch


class TrainingTests(unittest.TestCase):
    def test_ic_loss_rewards_positive_correlation(self) -> None:
        pred = torch.tensor([1.0, 2.0, 3.0])
        target = torch.tensor([2.0, 4.0, 6.0])

        loss = ic_loss(pred, target)

        self.assertLess(float(loss), -0.99)

    def test_ic_loss_constant_target_is_finite_and_differentiable(self) -> None:
        pred = torch.tensor([0.2, 0.3], requires_grad=True)
        target = torch.tensor([0.1, 0.1])

        value = ic_loss(pred, target)
        value.backward()

        self.assertTrue(torch.isfinite(value))
        self.assertIsNotNone(pred.grad)

    def test_ic_loss_constant_prediction_has_finite_gradient(self) -> None:
        pred = torch.tensor([0.2, 0.2], requires_grad=True)
        target = torch.tensor([0.1, 0.2])

        value = ic_loss(pred, target)
        value.backward()

        self.assertTrue(torch.isfinite(value))
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_pairwise_rank_loss_is_lower_for_correct_order(self) -> None:
        target = torch.tensor([0.1, 0.2, 0.3])
        good = torch.tensor([1.0, 2.0, 3.0])
        bad = torch.tensor([3.0, 2.0, 1.0])

        self.assertLess(float(pairwise_rank_loss(good, target)), float(pairwise_rank_loss(bad, target)))

    def test_pairwise_rank_loss_without_ordered_pairs_keeps_gradient(self) -> None:
        pred = torch.tensor([0.2, 0.3], requires_grad=True)
        target = torch.tensor([0.1, 0.1])

        value = pairwise_rank_loss(pred, target)
        value.backward()

        self.assertIsNotNone(pred.grad)

    def test_combined_loss_returns_finite_scalar(self) -> None:
        loss_fn = CombinedLoss(mse_weight=0.5, ic_weight=0.3, rank_weight=0.2)
        value = loss_fn(torch.tensor([0.1, 0.2, 0.3]), torch.tensor([0.1, 0.3, 0.2]))

        self.assertEqual(value.ndim, 0)
        self.assertTrue(torch.isfinite(value))

    def test_combined_loss_single_sample_keeps_gradient(self) -> None:
        pred = torch.tensor([0.2], requires_grad=True)
        target = torch.tensor([0.1])

        value = CombinedLoss()(pred, target)
        value.backward()

        self.assertIsNotNone(pred.grad)

    def test_evaluator_computes_ic_and_direction_accuracy(self) -> None:
        pred = torch.tensor([1.0, 2.0, 3.0, -1.0])
        target = torch.tensor([1.0, 1.5, 2.0, -0.5])

        self.assertGreater(compute_ic(pred, target), 0.9)
        metrics = evaluate_predictions(pred, target)

        self.assertIn("ic", metrics)
        self.assertEqual(metrics["direction_accuracy"], 1.0)

    def test_train_one_epoch_updates_model_and_returns_loss(self) -> None:
        x = torch.randn(8, 3, 2)
        y = torch.randn(8)
        loader = DataLoader(TensorDataset(x, y), batch_size=4)
        model = MLPBaseline(d_feat=2, window_size=3, hidden_dims=[4], dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = [param.detach().clone() for param in model.parameters()]

        loss = train_one_epoch(model, loader, optimizer, CombinedLoss(), device=torch.device("cpu"))

        self.assertTrue(loss > 0 or loss < 0)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))
    def test_train_one_epoch_supplies_default_market_and_news_features(self) -> None:
        class NeedsContextModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2, 1)

            def forward(self, x: torch.Tensor, market: torch.Tensor, news: torch.Tensor | None = None) -> torch.Tensor:
                self.seen_market_shape = tuple(market.shape)
                self.seen_news_shape = tuple(news.shape) if news is not None else None
                return self.linear(x[:, -1, :]).squeeze(-1) + 0.0 * market.sum(dim=1)

        x = torch.randn(6, 3, 2)
        y = torch.randn(6)
        loader = DataLoader(TensorDataset(x, y), batch_size=3)
        model = NeedsContextModel()
        model.d_market = 4
        model.news_input_dim = 5
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        train_one_epoch(model, loader, optimizer, CombinedLoss(), device=torch.device("cpu"))

        self.assertEqual(model.seen_market_shape, (3, 4))
        self.assertEqual(model.seen_news_shape, (3, 5))

    def test_train_one_epoch_accepts_amp_flag_on_cpu(self) -> None:
        x = torch.randn(8, 3, 2)
        y = torch.randn(8)
        loader = DataLoader(TensorDataset(x, y), batch_size=4)
        model = MLPBaseline(d_feat=2, window_size=3, hidden_dims=[4], dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        loss = train_one_epoch(model, loader, optimizer, CombinedLoss(), device=torch.device("cpu"), use_amp=True)

        self.assertTrue(loss > 0 or loss < 0)


if __name__ == "__main__":
    unittest.main()
