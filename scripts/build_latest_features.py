"""Incrementally append feature rows for the latest trading date."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

from features.pipeline import build_feature_matrix
from data.loader import _normalize_dates


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _parse_date(value: str) -> pd.Timestamp:
    return pd.to_datetime(str(value), format="%Y%m%d").normalize()


def _history_slice(frame: pd.DataFrame, target_date: pd.Timestamp, lookback_rows: int) -> pd.DataFrame:
    data = frame.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"])
    data = data[data["trade_date"] <= target_date]
    return (
        data.sort_values(["ts_code", "trade_date"])
        .groupby("ts_code", group_keys=False)
        .tail(lookback_rows)
        .reset_index(drop=True)
    )


def _load_recent_raw_table(raw_dir: Path, table_name: str, target_date: pd.Timestamp, lookback_files: int) -> pd.DataFrame | None:
    table_dir = raw_dir / table_name
    if not table_dir.exists():
        return None
    candidates: list[Path] = []
    for path in sorted(table_dir.glob("*.csv")):
        try:
            file_date = _parse_date(path.stem)
        except ValueError:
            continue
        if file_date <= target_date:
            candidates.append(path)
    selected = candidates[-lookback_files:]
    if not selected:
        return None
    return _normalize_dates(pd.concat([pd.read_csv(path) for path in selected], ignore_index=True))


def build_latest_features(
    config_path: str | Path,
    target_date: str,
    output_path: str | Path | None = None,
    lookback_rows: int = 120,
    prediction_window_only: bool = False,
    checkpoint_path: str | Path | None = None,
) -> dict[str, object]:
    config = _load_config(config_path)
    data_config = config.get("data", {})
    cache_dir = Path(data_config.get("cache_dir", "data/cache"))
    raw_dir = Path(data_config.get("raw_dir") or data_config.get("data_dir") or "A股数据")
    feature_file = Path(data_config.get("feature_file", cache_dir / "features.parquet"))
    output = Path(output_path) if output_path else feature_file
    target = _parse_date(target_date)

    if prediction_window_only:
        daily_slice = _load_recent_raw_table(raw_dir, "daily", target, lookback_rows)
        if daily_slice is None:
            raise FileNotFoundError(f"No recent daily CSV files found under {raw_dir / 'daily'}")
        metric_slice = _load_recent_raw_table(raw_dir, "metric", target, lookback_rows)
        moneyflow_slice = _load_recent_raw_table(raw_dir, "moneyflow", target, lookback_rows)
    else:
        daily = pd.read_parquet(cache_dir / "daily.parquet")
        metric_path = cache_dir / "metric.parquet"
        moneyflow_path = cache_dir / "moneyflow.parquet"
        metric = pd.read_parquet(metric_path) if metric_path.exists() else None
        moneyflow = pd.read_parquet(moneyflow_path) if moneyflow_path.exists() else None
        daily_slice = _history_slice(daily, target, lookback_rows)
        metric_slice = _history_slice(metric, target, lookback_rows) if metric is not None else None
        moneyflow_slice = _history_slice(moneyflow, target, lookback_rows) if moneyflow is not None else None

    latest_matrix = build_feature_matrix(
        daily=daily_slice,
        metric=metric_slice,
        moneyflow=moneyflow_slice,
        horizon=int(data_config.get("label_horizon", 1)),
        execution_lag=int(data_config.get("execution_lag", 1)),
    )
    latest_matrix["trade_date"] = pd.to_datetime(latest_matrix["trade_date"])
    latest_rows = latest_matrix[latest_matrix["trade_date"] == target].copy()
    if latest_rows.empty:
        raise ValueError(f"No latest feature rows built for {target.date()}")

    if feature_file.exists():
        existing_columns = pq.ParquetFile(feature_file).schema.names
    elif checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        existing_columns = ["ts_code", "trade_date", *checkpoint["feature_columns"], "label"]
    else:
        existing_columns = latest_matrix.columns.tolist()

    for column in existing_columns:
        if column not in latest_matrix.columns:
            latest_matrix[column] = pd.NA
    latest_matrix = latest_matrix[existing_columns]

    if prediction_window_only:
        combined = latest_matrix.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    else:
        existing = pd.read_parquet(feature_file)
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        existing = existing[existing["trade_date"] != target]
        latest_rows = latest_matrix[latest_matrix["trade_date"] == target].copy()
        combined = (
            pd.concat([existing, latest_rows], ignore_index=True)
            .sort_values(["ts_code", "trade_date"])
            .reset_index(drop=True)
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output, index=False)
    return {
        "output_path": str(output),
        "rows": int(len(combined)),
        "latest_rows": int(len(latest_rows)),
        "max_date": str(combined["trade_date"].max().date()),
        "lookback_rows": int(lookback_rows),
        "prediction_window_only": bool(prediction_window_only),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Append latest-day features without recomputing the full matrix")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--date", required=True, help="Latest trading date in YYYYMMDD format")
    parser.add_argument("--output", default=None, help="Output feature parquet; defaults to config data.feature_file")
    parser.add_argument("--lookback_rows", type=int, default=120)
    parser.add_argument("--prediction_window_only", action="store_true")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint used to infer feature columns when feature_file is unavailable")
    args = parser.parse_args()

    result = build_latest_features(
        args.config,
        args.date,
        output_path=args.output,
        lookback_rows=args.lookback_rows,
        prediction_window_only=args.prediction_window_only,
        checkpoint_path=args.checkpoint,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
