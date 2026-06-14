"""PyTorch datasets for stock sliding-window training samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

EPS = 1e-4


def _parse_date(value: str | pd.Timestamp) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        return value
    return pd.to_datetime(value, format="%Y%m%d")


def split_by_date(
    frame: pd.DataFrame,
    train_start: str,
    train_end: str,
    valid_start: str,
    valid_end: str,
    test_start: str,
    test_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = frame.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"])

    def select(start: str, end: str) -> pd.DataFrame:
        mask = (data["trade_date"] >= _parse_date(start)) & (data["trade_date"] <= _parse_date(end))
        return data.loc[mask].sort_values(["trade_date", "ts_code"]).reset_index(drop=True)

    return select(train_start, train_end), select(valid_start, valid_end), select(test_start, test_end)


@dataclass(frozen=True)
class WindowIndex:
    start: int
    end: int


class StockWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]]):
    def __init__(
        self,
        frame: pd.DataFrame,
        feature_columns: list[str],
        window_size: int = 20,
        label_column: str = "label",
        normalize_windows: bool = True,
    ) -> None:
        self.frame = frame.sort_values(["ts_code", "trade_date"]).reset_index(drop=True).copy()
        self.frame["trade_date"] = pd.to_datetime(self.frame["trade_date"])
        self.feature_columns = feature_columns
        self.window_size = window_size
        self.label_column = label_column
        self.normalize_windows = normalize_windows
        self.features = self.frame[self.feature_columns].to_numpy(dtype=np.float32, copy=True)
        self.labels = self.frame[self.label_column].to_numpy(dtype=np.float32, copy=True)
        self.ts_codes = self.frame["ts_code"].to_numpy(copy=True)
        self.trade_dates = self.frame["trade_date"].to_numpy(copy=True)
        self.indices = self._build_indices()

    def _build_indices(self) -> list[WindowIndex]:
        indices: list[WindowIndex] = []
        for _, group in self.frame.groupby("ts_code", sort=False):
            positions = list(group.index)
            for offset in range(self.window_size - 1, len(positions)):
                end = positions[offset]
                if pd.isna(self.frame.at[end, self.label_column]):
                    continue
                indices.append(WindowIndex(start=positions[offset - self.window_size + 1], end=end))
        return indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        window = self.indices[index]
        values = self.features[window.start : window.end + 1]
        x = torch.from_numpy(values.copy())
        if self.normalize_windows:
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            mean = x.mean(dim=0, keepdim=True)
            std = x.std(dim=0, unbiased=False, keepdim=True)
            x = torch.where(std < EPS, torch.zeros_like(x), (x - mean) / std)

        label = torch.tensor(float(self.labels[window.end]), dtype=torch.float32)
        meta = {"ts_code": self.ts_codes[window.end], "trade_date": pd.Timestamp(self.trade_dates[window.end])}
        return x, label, meta
