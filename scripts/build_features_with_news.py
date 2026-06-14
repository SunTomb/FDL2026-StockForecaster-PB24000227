"""Merge market-level daily news sentiment into stock feature matrices."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

NEWS_COLUMNS = [
    "news_sentiment_mean",
    "news_positive_ratio",
    "news_negative_ratio",
    "news_sentiment_std",
    "news_count",
    "news_sentiment_momentum_3d",
]


def _read_table(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if file_path.suffix == ".parquet":
        return pd.read_parquet(file_path)
    return pd.read_csv(file_path)


def merge_news_features(features: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    base = features.copy()
    sentiment = news.copy()
    base["trade_date"] = pd.to_datetime(base["trade_date"].astype(str), errors="coerce").dt.strftime("%Y%m%d")
    sentiment["trade_date"] = pd.to_datetime(sentiment["trade_date"].astype(str), errors="coerce").dt.strftime("%Y%m%d")
    keep_columns = ["trade_date"] + [column for column in NEWS_COLUMNS if column in sentiment.columns]
    merged = base.merge(sentiment[keep_columns], on="trade_date", how="left")
    for column in NEWS_COLUMNS:
        if column not in merged.columns:
            merged[column] = 0.0
        merged[column] = merged[column].fillna(0.0).astype(float)
    return merged


def run(feature_file: str | Path, news_file: str | Path, output: str | Path) -> dict[str, int | str]:
    merged = merge_news_features(_read_table(feature_file), _read_table(news_file))
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)
    return {"rows": len(merged), "output": str(output_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge daily news sentiment into stock features")
    parser.add_argument("--feature_file", default="data/cache/features.parquet")
    parser.add_argument("--news_file", default="data/cache/news_sentiment.parquet")
    parser.add_argument("--output", default="data/cache/features_with_news.parquet")
    args = parser.parse_args()
    print(run(args.feature_file, args.news_file, args.output))


if __name__ == "__main__":
    main()
