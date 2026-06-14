"""CSV and Parquet loading utilities for A-share daily data."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def _parse_yyyymmdd(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype(str)
    if text.str.fullmatch(r"\d{8}").all():
        return pd.to_datetime(text, format="%Y%m%d")
    return pd.to_datetime(series)


def _normalize_dates(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in ("trade_date", "cal_date", "list_date"):
        if column in result.columns:
            result[column] = _parse_yyyymmdd(result[column])
    return result


def load_table(raw_dir: str | Path, cache_dir: str | Path, table_name: str, use_cache: bool = True) -> pd.DataFrame:
    raw_path = Path(raw_dir)
    cache_path = Path(cache_dir)
    parquet_path = cache_path / f"{table_name}.parquet"

    if use_cache and parquet_path.exists():
        logger.info("Loading %s from cache: %s", table_name, parquet_path)
        return _normalize_dates(pd.read_parquet(parquet_path))

    csv_files = sorted(raw_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_path}")

    frames = [pd.read_csv(path) for path in csv_files]
    data = _normalize_dates(pd.concat(frames, ignore_index=True))
    sort_columns = [column for column in ("ts_code", "trade_date") if column in data.columns]
    if sort_columns:
        data = data.sort_values(sort_columns).reset_index(drop=True)

    cache_path.mkdir(parents=True, exist_ok=True)
    data.to_parquet(parquet_path, index=False)
    logger.info("Cached %s rows for %s to %s", len(data), table_name, parquet_path)
    return data


def load_trade_calendar(path: str | Path) -> pd.Series:
    calendar = _normalize_dates(pd.read_csv(path))
    if "is_open" in calendar.columns:
        calendar = calendar[calendar["is_open"] == 1]
    return calendar["cal_date"].sort_values().reset_index(drop=True)
