"""Extract market-level daily sentiment features from raw news CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _normalise_trade_date(frame: pd.DataFrame, fallback_date: str | None = None) -> pd.Series:
    if "trade_date" in frame.columns:
        return pd.to_datetime(frame["trade_date"].astype(str), format="%Y%m%d", errors="coerce").dt.strftime("%Y%m%d")
    if "datetime" in frame.columns:
        return pd.to_datetime(frame["datetime"], errors="coerce").dt.strftime("%Y%m%d")
    if fallback_date is not None:
        return pd.Series([fallback_date] * len(frame), index=frame.index)
    raise ValueError("News file must contain trade_date or datetime")


def read_news_files(news_dir: str | Path) -> pd.DataFrame:
    root = Path(news_dir)
    frames: list[pd.DataFrame] = []
    for path in sorted(root.glob("*.csv")):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        fallback_date = path.stem if path.stem.isdigit() and len(path.stem) == 8 else None
        title = frame["title"].fillna("").astype(str) if "title" in frame.columns else ""
        content = frame["content"].fillna("").astype(str) if "content" in frame.columns else ""
        item = pd.DataFrame(
            {
                "trade_date": _normalise_trade_date(frame, fallback_date=fallback_date),
                "text": (title + "。" + content).astype(str),
            }
        )
        frames.append(item.dropna(subset=["trade_date"]))
    if not frames:
        return pd.DataFrame(columns=["trade_date", "text"])
    return pd.concat(frames, ignore_index=True).sort_values("trade_date").reset_index(drop=True)


def score_sentiment_keyword(text: str) -> float:
    positive_words = ("上涨", "增长", "利好", "活跃", "强势", "突破", "回暖", "盈利", "修复", "买入")
    negative_words = ("下跌", "下降", "利空", "承压", "风险", "亏损", "回落", "减持", "违约", "卖出")
    positive = sum(1 for word in positive_words if word in text)
    negative = sum(1 for word in negative_words if word in text)
    if positive == 0 and negative == 0:
        return 0.0
    return max(-1.0, min(1.0, (positive - negative) / max(positive + negative, 1)))


def attach_keyword_sentiment(news: pd.DataFrame) -> pd.DataFrame:
    data = news.copy()
    data["sentiment_score"] = data["text"].fillna("").astype(str).map(score_sentiment_keyword)
    return data


def aggregate_daily_sentiment(news: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "trade_date",
        "news_sentiment_mean",
        "news_positive_ratio",
        "news_negative_ratio",
        "news_sentiment_std",
        "news_count",
        "news_sentiment_momentum_3d",
    ]
    if news.empty:
        return pd.DataFrame(columns=columns)

    data = news.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"].astype(str), format="%Y%m%d", errors="coerce").dt.strftime("%Y%m%d")
    data = data.dropna(subset=["trade_date"])
    grouped = data.groupby("trade_date")["sentiment_score"]
    result = grouped.agg(news_sentiment_mean="mean", news_sentiment_std="std", news_count="count").reset_index()
    result = result.merge(grouped.apply(lambda scores: float((scores > 0).mean())).rename("news_positive_ratio").reset_index(), on="trade_date")
    result = result.merge(grouped.apply(lambda scores: float((scores < 0).mean())).rename("news_negative_ratio").reset_index(), on="trade_date")
    result["news_sentiment_std"] = result["news_sentiment_std"].fillna(0.0)
    result = result.sort_values("trade_date").reset_index(drop=True)
    result["news_sentiment_momentum_3d"] = result["news_sentiment_mean"] - result["news_sentiment_mean"].rolling(3, min_periods=1).mean()
    return result[columns]


def run(news_dir: str | Path, output: str | Path) -> dict[str, int | str]:
    daily = aggregate_daily_sentiment(attach_keyword_sentiment(read_news_files(news_dir)))
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(output_path, index=False)
    return {"rows": len(daily), "output": str(output_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract daily market-level news sentiment features")
    parser.add_argument("--news_dir", required=True)
    parser.add_argument("--output", default="data/cache/news_sentiment.parquet")
    args = parser.parse_args()
    print(run(args.news_dir, args.output))


if __name__ == "__main__":
    main()
