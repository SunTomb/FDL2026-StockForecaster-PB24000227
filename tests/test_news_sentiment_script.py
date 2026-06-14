"""Tests for daily market-level news sentiment extraction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.extract_news_sentiment import aggregate_daily_sentiment, read_news_files


class NewsSentimentScriptTests(unittest.TestCase):
    def test_read_news_files_accepts_trade_date_and_datetime(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pd.DataFrame(
                {
                    "trade_date": ["20260520"],
                    "title": ["市场强势上涨"],
                    "content": ["科技股表现活跃"],
                }
            ).to_csv(root / "20260520.csv", index=False)
            pd.DataFrame(
                {
                    "datetime": ["2026-05-21 08:30:00"],
                    "title": ["市场承压"],
                    "content": ["风险偏好下降"],
                }
            ).to_csv(root / "20260521.csv", index=False)

            news = read_news_files(root)

        self.assertEqual(news["trade_date"].astype(str).tolist(), ["20260520", "20260521"])
        self.assertIn("text", news.columns)

    def test_aggregate_daily_sentiment_outputs_expected_columns(self) -> None:
        news = pd.DataFrame(
            {
                "trade_date": ["20260520", "20260520", "20260521"],
                "sentiment_score": [0.8, -0.2, 0.0],
            }
        )

        result = aggregate_daily_sentiment(news)

        self.assertEqual(result["trade_date"].astype(str).tolist(), ["20260520", "20260521"])
        self.assertEqual(
            list(result.columns),
            [
                "trade_date",
                "news_sentiment_mean",
                "news_positive_ratio",
                "news_negative_ratio",
                "news_sentiment_std",
                "news_count",
                "news_sentiment_momentum_3d",
            ],
        )
        first = result.iloc[0]
        self.assertAlmostEqual(first["news_sentiment_mean"], 0.3)
        self.assertAlmostEqual(first["news_positive_ratio"], 0.5)
        self.assertAlmostEqual(first["news_negative_ratio"], 0.5)


if __name__ == "__main__":
    unittest.main()
