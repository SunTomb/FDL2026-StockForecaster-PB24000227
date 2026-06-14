"""Tests for merging daily news sentiment into stock feature matrices."""

from __future__ import annotations

import unittest

import pandas as pd

from scripts.build_features_with_news import merge_news_features


class BuildFeaturesWithNewsTests(unittest.TestCase):
    def test_merge_news_features_preserves_rows_and_fills_neutral_values(self) -> None:
        features = pd.DataFrame(
            {
                "trade_date": ["20260520", "20260520", "20260521"],
                "ts_code": ["000001.SZ", "000002.SZ", "000001.SZ"],
                "close": [10.0, 20.0, 11.0],
                "label": [0.01, -0.01, 0.02],
            }
        )
        news = pd.DataFrame(
            {
                "trade_date": ["20260520"],
                "news_sentiment_mean": [0.25],
                "news_positive_ratio": [0.75],
                "news_negative_ratio": [0.25],
                "news_sentiment_std": [0.5],
                "news_count": [4],
                "news_sentiment_momentum_3d": [0.1],
            }
        )

        result = merge_news_features(features, news)

        self.assertEqual(len(result), 3)
        self.assertEqual(float(result.loc[0, "news_sentiment_mean"]), 0.25)
        self.assertEqual(float(result.loc[2, "news_sentiment_mean"]), 0.0)
        self.assertEqual(float(result.loc[2, "news_positive_ratio"]), 0.0)
        self.assertEqual(float(result.loc[2, "news_count"]), 0.0)


if __name__ == "__main__":
    unittest.main()
