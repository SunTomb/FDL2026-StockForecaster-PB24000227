"""Tests for daily inference recommendation helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from inference.daily_predict import export_recommendations, make_recommendations
from inference.ensemble import rank_average_predictions
from inference.profiles import make_profile_recommendations


class InferenceTests(unittest.TestCase):
    def test_make_recommendations_returns_top_k_sorted_scores(self) -> None:
        scores = pd.DataFrame(
            {
                "ts_code": ["A", "B", "C"],
                "score": [0.2, 0.5, 0.1],
            }
        )

        recommendations = make_recommendations(scores, trade_date="20240601", top_k=2)

        self.assertEqual(recommendations["ts_code"].tolist(), ["B", "A"])
        self.assertEqual(recommendations["rank"].tolist(), [1, 2])
        self.assertEqual(recommendations["trade_date"].dt.strftime("%Y%m%d").unique().tolist(), ["20240601"])

    def test_make_recommendations_includes_weights_and_target_amounts(self) -> None:
        scores = pd.DataFrame(
            {
                "ts_code": ["A", "B", "C"],
                "score": [0.9, 0.8, 0.1],
            }
        )

        recommendations = make_recommendations(
            scores,
            trade_date="20240601",
            top_k=2,
            capital=1_000_000.0,
            min_exposure=0.8,
            max_exposure=0.8,
            max_weight=0.3,
        )

        self.assertEqual(recommendations["ts_code"].tolist(), ["A", "B"])
        self.assertEqual(recommendations["weight"].tolist(), [0.3, 0.3])
        self.assertEqual(recommendations["target_amount"].tolist(), [300_000.0, 300_000.0])

    def test_make_profile_recommendations_outputs_aggressive_robust_and_composite(self) -> None:
        scores = pd.DataFrame(
            {
                "ts_code": ["A", "B", "C", "D"],
                "score": [0.9, 0.8, 0.7, 0.6],
            }
        )

        profiles = make_profile_recommendations(scores, trade_date="20240601", capital=1_000_000.0)

        self.assertEqual(set(profiles), {"aggressive", "robust", "composite"})
        self.assertEqual(profiles["aggressive"]["ts_code"].tolist(), ["A", "B", "C", "D"])
        self.assertIn("profile", profiles["robust"].columns)
        self.assertTrue((profiles["composite"]["target_amount"] > 0).all())

    def test_rank_average_predictions_uses_daily_percentile_ranks(self) -> None:
        model_a = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
                "ts_code": ["A", "B"],
                "score": [10.0, 1.0],
                "label": [0.1, -0.1],
            }
        )
        model_b = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
                "ts_code": ["A", "B"],
                "score": [0.1, 0.9],
                "label": [0.1, -0.1],
            }
        )

        ensembled = rank_average_predictions([model_a, model_b])

        self.assertEqual(ensembled["ts_code"].tolist(), ["A", "B"])
        self.assertEqual(ensembled["score"].tolist(), [0.75, 0.75])
        self.assertEqual(ensembled["label"].tolist(), [0.1, -0.1])

    def test_make_recommendations_accepts_scores_with_trade_date(self) -> None:
        scores = pd.DataFrame(
            {
                "trade_date": ["2026-05-25", "2026-05-25"],
                "ts_code": ["000001.SZ", "000002.SZ"],
                "score": [0.9, 0.8],
            }
        )

        recommendations = make_recommendations(scores, trade_date="20260525", top_k=1)

        self.assertEqual(list(recommendations.columns), ["trade_date", "rank", "ts_code", "score"])
        self.assertEqual(recommendations.iloc[0]["ts_code"], "000001.SZ")

    def test_export_recommendations_writes_csv(self) -> None:
        recommendations = pd.DataFrame(
            {"trade_date": [pd.Timestamp("2024-06-01")], "rank": [1], "ts_code": ["B"], "score": [0.5]}
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "recommendations.csv"
            export_recommendations(recommendations, output)

            loaded = pd.read_csv(output)
            self.assertEqual(loaded.loc[0, "ts_code"], "B")


if __name__ == "__main__":
    unittest.main()
