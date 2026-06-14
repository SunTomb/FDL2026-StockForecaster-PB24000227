"""Build Parquet caches for configured raw data tables."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import yaml

from data.loader import load_table

logger = logging.getLogger(__name__)


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if "data" not in config:
        raise KeyError("config.yaml must contain a data section")
    return config


def run_preprocess(config_path: str | Path) -> dict[str, pd.DataFrame]:
    config = _load_config(config_path)
    data_config = config["data"]
    raw_dir = Path(data_config.get("raw_dir") or data_config.get("data_dir") or "A股数据")
    cache_dir = Path(data_config.get("cache_dir") or "data/cache")
    tables = data_config.get("tables") or ["daily", "metric", "moneyflow"]

    outputs: dict[str, pd.DataFrame] = {}
    for table in tables:
        table_raw_dir = raw_dir / table
        logger.info("Preprocessing %s from %s", table, table_raw_dir)
        outputs[table] = load_table(raw_dir=table_raw_dir, cache_dir=cache_dir, table_name=table)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FDL2026 Parquet data caches")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    outputs = run_preprocess(args.config)
    for table, frame in outputs.items():
        logger.info("%s: %s rows", table, len(frame))


if __name__ == "__main__":
    main()
