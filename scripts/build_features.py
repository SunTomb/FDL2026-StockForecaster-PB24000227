"""Build model-ready feature matrix from cached Parquet tables."""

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
import yaml

from features.pipeline import build_feature_matrix


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def run_build_features(config_path: str | Path) -> dict[str, Any]:
    config = _load_config(config_path)
    data_config = config.get("data", {})
    cache_dir = Path(data_config.get("cache_dir", "data/cache"))
    output_path = Path(data_config.get("feature_file", cache_dir / "features.parquet"))
    daily = pd.read_parquet(cache_dir / "daily.parquet")
    metric_path = cache_dir / "metric.parquet"
    moneyflow_path = cache_dir / "moneyflow.parquet"
    metric = pd.read_parquet(metric_path) if metric_path.exists() else None
    moneyflow = pd.read_parquet(moneyflow_path) if moneyflow_path.exists() else None

    matrix = build_feature_matrix(
        daily=daily,
        metric=metric,
        moneyflow=moneyflow,
        horizon=int(data_config.get("label_horizon", 1)),
        execution_lag=int(data_config.get("execution_lag", 1)),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(output_path, index=False)
    return {"output_path": str(output_path), "rows": int(len(matrix)), "columns": int(len(matrix.columns))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FDL2026 feature matrix from cached Parquet tables")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(json.dumps(run_build_features(args.config), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
