"""Tests for the train.py orchestration helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
import yaml

from scripts.train import _training_collate, run_training


class TrainScriptTests(unittest.TestCase):
    def test_training_collate_normalizes_window_batch(self) -> None:
        x1 = torch.tensor([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        x2 = torch.tensor([[2.0, 7.0], [4.0, 7.0], [6.0, 7.0]])
        batch = [(x1, torch.tensor(0.1), {}), (x2, torch.tensor(0.2), {})]

        xs, ys = _training_collate(batch)

        self.assertEqual(tuple(xs.shape), (2, 3, 2))
        self.assertTrue(torch.allclose(xs.mean(dim=1), torch.zeros(2, 2), atol=1e-6))
        self.assertTrue(torch.equal(xs[:, :, 1], torch.zeros(2, 3)))
        self.assertEqual([round(value, 1) for value in ys.tolist()], [0.1, 0.2])

    def test_run_training_trains_tiny_mlp_and_saves_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feature_path = root / "features.csv"
            checkpoint_dir = root / "checkpoints"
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
            log_dir = root / "logs"
            config_path = root / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "paths": {"checkpoint_dir": str(checkpoint_dir), "log_dir": str(log_dir)},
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
                        "model": {"name": "mlp", "d_feat": 2, "mlp": {"hidden_dims": [4]}},
                        "training": {
                            "batch_size": 2,
                            "learning_rate": 1.0e-3,
                            "num_epochs": 1,
                            "gradient_clip": 1.0,
                            "num_workers": 0,
                            "log_interval": 1,
                            "use_amp": True,
                        },
                    },
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )

            result = run_training(config_path=config_path, device=torch.device("cpu"))

            self.assertEqual(result["epochs"], 1)
            self.assertTrue(Path(result["checkpoint_path"]).exists())
            self.assertTrue(result["train_loss"] == result["train_loss"])
            log_path = Path(result["log_path"])
            self.assertTrue(log_path.exists())
            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("epoch=1", log_text)
            self.assertIn("batch=", log_text)
            self.assertIn("use_amp=True", log_text)


if __name__ == "__main__":
    unittest.main()
