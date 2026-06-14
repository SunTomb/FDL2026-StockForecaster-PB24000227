"""Tests for checkpoint evaluation script."""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
import yaml

from data.dataset import StockWindowDataset
from models.baselines.mlp import MLPBaseline
from models.master_lite import MasterLite
from scripts.evaluate import _prediction_metadata, _select_split, _select_split_with_context, run_evaluation


class EvaluateScriptTests(unittest.TestCase):
    def test_select_split_only_sorts_requested_split(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 5,
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-10-01", "2025-01-01", "2025-01-02"]),
                "feature_a": [1, 2, 3, 4, 5],
                "label": [0.1, 0.2, 0.3, 0.4, 0.5],
            }
        )
        config = {
            "data": {
                "train_start": "20240101",
                "train_end": "20240930",
                "valid_start": "20241001",
                "valid_end": "20241231",
                "test_start": "20250101",
                "test_end": "20251231",
            }
        }

        self.assertNotIn("split_by_date", inspect.getsource(_select_split))
        selected = _select_split(config, frame, "valid")

        self.assertEqual(selected["trade_date"].dt.strftime("%Y%m%d").tolist(), ["20241001"])

    def test_select_split_with_context_keeps_prior_rows_for_window_history(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 5,
                "trade_date": pd.date_range("2024-01-01", periods=5),
                "feature_a": [1, 2, 3, 4, 5],
                "label": [0.1, 0.2, 0.3, 0.4, 0.5],
            }
        )
        config = {
            "data": {
                "valid_start": "20240104",
                "valid_end": "20240105",
            }
        }

        selected = _select_split_with_context(config, frame, "valid", window_size=3)

        self.assertEqual(selected["trade_date"].dt.strftime("%Y%m%d").tolist(), ["20240102", "20240103", "20240104", "20240105"])

    def test_prediction_metadata_uses_precomputed_dataset_arrays(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 4,
                "trade_date": pd.date_range("2024-01-01", periods=4),
                "feature_a": [1.0, 2.0, 3.0, 4.0],
                "label": [0.1, 0.2, 0.3, 0.4],
            }
        )
        dataset = StockWindowDataset(frame, feature_columns=["feature_a"], window_size=2)
        original_getitem = dataset.__class__.__getitem__

        def fail_on_getitem(self: StockWindowDataset, index: int):
            raise AssertionError("metadata extraction should not normalize windows")

        dataset.__class__.__getitem__ = fail_on_getitem
        try:
            metadata = _prediction_metadata(dataset, start=0, count=2)
        finally:
            dataset.__class__.__getitem__ = original_getitem

        self.assertEqual([row["ts_code"] for row in metadata], ["000001.SZ", "000001.SZ"])
        self.assertEqual([row["trade_date"].strftime("%Y%m%d") for row in metadata], ["20240102", "20240103"])
        for actual, expected in zip([row["label"] for row in metadata], [0.2, 0.3]):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_run_evaluation_loads_checkpoint_and_writes_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feature_path = root / "features.csv"
            checkpoint_path = root / "last_model.pth"
            output_path = root / "predictions.csv"
            frame = pd.DataFrame(
                {
                    "ts_code": ["000001.SZ"] * 6,
                    "trade_date": pd.date_range("2024-01-01", periods=6),
                    "feature_a": [1, 2, 3, 4, 5, 6],
                    "feature_b": [2, 3, 4, 5, 6, 7],
                    "label": [0.1, 0.2, 0.1, -0.1, 0.05, 0.03],
                }
            )
            frame.to_csv(feature_path, index=False)
            config = {
                "data": {
                    "feature_file": str(feature_path),
                    "window_size": 3,
                    "train_start": "20240101",
                    "train_end": "20240103",
                    "valid_start": "20240104",
                    "valid_end": "20240106",
                    "test_start": "20240104",
                    "test_end": "20240106",
                },
                "model": {"name": "mlp", "mlp": {"hidden_dims": [4]}},
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            model = MLPBaseline(d_feat=2, window_size=3, hidden_dims=[4], dropout=0.0)
            torch.save({"model_state_dict": model.state_dict(), "feature_columns": ["feature_a", "feature_b"], "config": config}, checkpoint_path)

            metrics = run_evaluation(config_path=config_path, checkpoint_path=checkpoint_path, split="valid", output_path=output_path, device=torch.device("cpu"))

            self.assertIn("ic", metrics)
            self.assertIn("mse", metrics)
            self.assertIn("direction_accuracy", metrics)
            self.assertTrue(output_path.exists())
            predictions = pd.read_csv(output_path)
            self.assertIn("score", predictions.columns)
            self.assertEqual(predictions["trade_date"].tolist(), ["2024-01-04", "2024-01-05", "2024-01-06"])

    def test_run_evaluation_writes_labels_aligned_across_partial_batches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feature_path = root / "features.csv"
            checkpoint_path = root / "last_model.pth"
            output_path = root / "predictions.csv"
            frame = pd.DataFrame(
                {
                    "ts_code": ["000001.SZ"] * 7,
                    "trade_date": pd.date_range("2024-01-01", periods=7),
                    "feature_a": [1, 2, 3, 4, 5, 6, 7],
                    "feature_b": [2, 3, 4, 5, 6, 7, 8],
                    "label": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                }
            )
            frame.to_csv(feature_path, index=False)
            config = {
                "data": {
                    "feature_file": str(feature_path),
                    "window_size": 3,
                    "train_start": "20240101",
                    "train_end": "20240107",
                    "valid_start": "20240101",
                    "valid_end": "20240107",
                    "test_start": "20240101",
                    "test_end": "20240107",
                },
                "model": {"name": "mlp", "mlp": {"hidden_dims": [4]}},
                "training": {"batch_size": 4},
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            model = MLPBaseline(d_feat=2, window_size=3, hidden_dims=[4], dropout=0.0)
            torch.save({"model_state_dict": model.state_dict(), "feature_columns": ["feature_a", "feature_b"], "config": config}, checkpoint_path)

            run_evaluation(config_path=config_path, checkpoint_path=checkpoint_path, split="valid", output_path=output_path, device=torch.device("cpu"))

            predictions = pd.read_csv(output_path)
            self.assertEqual(len(predictions), 5)
            for actual, expected in zip(predictions["label"].tolist(), [0.3, 0.4, 0.5, 0.6, 0.7]):
                self.assertAlmostEqual(actual, expected, places=6)
    def test_run_evaluation_supports_models_requiring_market_features(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feature_path = root / "features.csv"
            checkpoint_path = root / "last_model.pth"
            output_path = root / "predictions.csv"
            frame = pd.DataFrame(
                {
                    "ts_code": ["000001.SZ"] * 6,
                    "trade_date": pd.date_range("2024-01-01", periods=6),
                    "feature_a": [1, 2, 3, 4, 5, 6],
                    "feature_b": [2, 3, 4, 5, 6, 7],
                    "label": [0.1, 0.2, 0.1, -0.1, 0.05, 0.03],
                }
            )
            frame.to_csv(feature_path, index=False)
            config = {
                "data": {
                    "feature_file": str(feature_path),
                    "window_size": 3,
                    "train_start": "20240101",
                    "train_end": "20240106",
                    "valid_start": "20240101",
                    "valid_end": "20240106",
                    "test_start": "20240101",
                    "test_end": "20240106",
                },
                "model": {"name": "master_lite", "d_market": 4, "d_model": 8, "nhead": 2, "num_layers": 1, "d_news": 4, "dropout": 0.0},
                "training": {"batch_size": 2},
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            model = MasterLite(d_feat=2, d_market=4, d_model=8, nhead=2, num_layers=1, d_news=4, dropout=0.0)
            torch.save({"model_state_dict": model.state_dict(), "feature_columns": ["feature_a", "feature_b"], "config": config}, checkpoint_path)

            metrics = run_evaluation(config_path=config_path, checkpoint_path=checkpoint_path, split="valid", output_path=output_path, device=torch.device("cpu"))

            self.assertIn("ic", metrics)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
