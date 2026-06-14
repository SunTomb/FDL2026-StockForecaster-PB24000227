"""Export predictions for a latest trading date without requiring labels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
import yaml

from data.dataset import EPS
from scripts.train import _build_model
from training.trainer import _forward_model


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _parse_date(value: str | pd.Timestamp) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        return value.normalize()
    return pd.to_datetime(str(value), format="%Y%m%d").normalize()


def build_latest_windows(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_date: str | pd.Timestamp,
    window_size: int,
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    target = _parse_date(target_date)
    data = frame.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"])
    data = data[data["trade_date"] <= target].sort_values(["ts_code", "trade_date"])
    latest_codes = set(data.loc[data["trade_date"] == target, "ts_code"].astype(str))
    data["ts_code"] = data["ts_code"].astype(str)
    data = data[data["ts_code"].isin(latest_codes)]
    windows: list[torch.Tensor] = []
    metadata: list[dict[str, object]] = []

    for code, group in data.groupby("ts_code", sort=False):
        history = group[group["trade_date"] <= target].tail(window_size)
        if len(history) < window_size or pd.Timestamp(history["trade_date"].iloc[-1]).normalize() != target:
            continue
        values = torch.tensor(history[feature_columns].to_numpy(dtype="float32", copy=True))
        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        mean = values.mean(dim=0, keepdim=True)
        std = values.std(dim=0, unbiased=False, keepdim=True)
        values = torch.where(std < EPS, torch.zeros_like(values), (values - mean) / std)
        windows.append(values)
        metadata.append({"trade_date": target, "ts_code": str(code)})

    if not windows:
        return torch.empty((0, window_size, len(feature_columns)), dtype=torch.float32), metadata
    return torch.stack(windows), metadata


def run_latest_prediction(
    config_path: str | Path,
    checkpoint_path: str | Path,
    target_date: str,
    output_path: str | Path,
    device: torch.device | None = None,
) -> dict[str, object]:
    config = _load_config(config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    feature_columns = checkpoint["feature_columns"]
    data_config = config.get("data", {})
    feature_file = Path(data_config["feature_file"])
    frame = pd.read_parquet(feature_file) if feature_file.suffix == ".parquet" else pd.read_csv(feature_file)
    print({"stage": "loaded_features", "rows": int(len(frame)), "feature_file": str(feature_file)}, flush=True)
    window_size = int(data_config.get("window_size", 20))
    windows, metadata = build_latest_windows(frame, feature_columns, target_date=target_date, window_size=window_size)
    print({"stage": "built_windows", "windows": int(len(metadata)), "window_size": window_size}, flush=True)
    if len(metadata) == 0:
        raise ValueError(f"No prediction windows available for {target_date}")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(config, d_feat=len(feature_columns), window_size=window_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    rows: list[dict[str, object]] = []
    batch_size = int(config.get("training", {}).get("batch_size", 2048))
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = windows[start : start + batch_size].to(device)
            pred = _forward_model(model, batch, None, None).detach().cpu().tolist()
            for value, meta in zip(pred, metadata[start : start + batch_size]):
                rows.append({"trade_date": meta["trade_date"], "ts_code": meta["ts_code"], "score": float(value)})

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return {"rows": len(rows), "output": str(output), "date": str(_parse_date(target_date).date())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict scores for a latest date without labels")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", default=None)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}") if args.gpu is not None and torch.cuda.is_available() else None
    print(run_latest_prediction(args.config, args.checkpoint, args.date, args.output, device=device))


if __name__ == "__main__":
    main()
