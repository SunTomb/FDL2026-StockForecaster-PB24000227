"""Evaluate a saved checkpoint on a configured date split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from data.dataset import StockWindowDataset
from scripts.train import _build_model, _training_collate
from training.trainer import _forward_model
from training.evaluator import evaluate_predictions


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _select_split(config: dict[str, Any], frame: pd.DataFrame, split: str) -> pd.DataFrame:
    data_config = config.get("data", {})
    defaults = {
        "train": ("19000101", "29991231"),
        "valid": (data_config.get("train_start", "19000101"), data_config.get("train_end", "29991231")),
        "test": (data_config.get("train_start", "19000101"), data_config.get("train_end", "29991231")),
    }
    default_start, default_end = defaults[split]
    start = pd.to_datetime(data_config.get(f"{split}_start", default_start), format="%Y%m%d")
    end = pd.to_datetime(data_config.get(f"{split}_end", default_end), format="%Y%m%d")
    mask = (frame["trade_date"] >= start) & (frame["trade_date"] <= end)
    return frame.loc[mask].sort_values(["trade_date", "ts_code"]).reset_index(drop=True)


def _select_split_with_context(config: dict[str, Any], frame: pd.DataFrame, split: str, window_size: int) -> pd.DataFrame:
    data_config = config.get("data", {})
    split_start = pd.to_datetime(data_config.get(f"{split}_start", "19000101"), format="%Y%m%d")
    split_end = pd.to_datetime(data_config.get(f"{split}_end", "29991231"), format="%Y%m%d")
    data = frame.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"])
    pieces: list[pd.DataFrame] = []
    for _, group in data.sort_values(["ts_code", "trade_date"]).groupby("ts_code", sort=False):
        target_positions = group.index[(group["trade_date"] >= split_start) & (group["trade_date"] <= split_end)].tolist()
        if not target_positions:
            continue
        first_position = group.index.get_loc(target_positions[0])
        context_start_position = max(0, first_position - window_size + 1)
        pieces.append(group.iloc[context_start_position:])
    if not pieces:
        return data.iloc[0:0].copy()
    selected = pd.concat(pieces, ignore_index=True)
    selected = selected[selected["trade_date"] <= split_end]
    return selected.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)


def _split_bounds(config: dict[str, Any], split: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    data_config = config.get("data", {})
    return (
        pd.to_datetime(data_config.get(f"{split}_start", "19000101"), format="%Y%m%d"),
        pd.to_datetime(data_config.get(f"{split}_end", "29991231"), format="%Y%m%d"),
    )


def _prediction_metadata(dataset: StockWindowDataset, start: int, count: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(start, start + count):
        end = dataset.indices[index].end
        rows.append(
            {
                "trade_date": pd.Timestamp(dataset.trade_dates[end]),
                "ts_code": dataset.ts_codes[end],
                "label": float(dataset.labels[end]),
            }
        )
    return rows


def run_evaluation(
    config_path: str | Path,
    checkpoint_path: str | Path,
    split: str = "valid",
    output_path: str | Path | None = None,
    device: torch.device | None = None,
) -> dict[str, float]:
    config = _load_config(config_path)
    start_time = time.time()
    print(f"loading_checkpoint={checkpoint_path}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    print(f"checkpoint_loaded elapsed_sec={time.time() - start_time:.2f}", flush=True)
    feature_columns = checkpoint["feature_columns"]
    data_config = config.get("data", {})
    feature_file = Path(data_config["feature_file"])
    read_start = time.time()
    print(f"loading_features={feature_file}", flush=True)
    frame = pd.read_parquet(feature_file) if feature_file.suffix == ".parquet" else pd.read_csv(feature_file)
    print(f"features_loaded rows={len(frame)} cols={len(frame.columns)} elapsed_sec={time.time() - read_start:.2f}", flush=True)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    split_start = time.time()
    window_size = data_config.get("window_size", 20)
    split_frame = _select_split_with_context(config, frame, split, window_size=window_size)
    target_start, target_end = _split_bounds(config, split)
    print(f"split_selected split={split} rows={len(split_frame)} elapsed_sec={time.time() - split_start:.2f}", flush=True)
    dataset_start = time.time()
    dataset = StockWindowDataset(split_frame, feature_columns=feature_columns, window_size=window_size)
    print(f"dataset_built windows={len(dataset)} elapsed_sec={time.time() - dataset_start:.2f}", flush=True)
    loader = DataLoader(dataset, batch_size=config.get("training", {}).get("batch_size", 2048), shuffle=False, collate_fn=_training_collate)

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(config, d_feat=len(feature_columns), window_size=data_config.get("window_size", 20))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    preds: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    rows: list[dict[str, object]] = []
    cursor = 0
    with torch.no_grad():
        for batch_index, (x, y) in enumerate(loader, start=1):
            x = x.to(device)
            pred = _forward_model(model, x, None, None).detach().cpu()
            batch_metadata = _prediction_metadata(dataset, start=cursor, count=len(y))
            for value, target_value, metadata in zip(pred.tolist(), y.tolist(), batch_metadata):
                trade_date = metadata["trade_date"]
                if target_start <= trade_date <= target_end:
                    preds.append(torch.tensor([value]))
                    targets.append(torch.tensor([target_value]))
                    rows.append({"trade_date": trade_date, "ts_code": metadata["ts_code"], "score": value, "label": metadata["label"]})
            cursor += len(y)
            if batch_index == 1 or batch_index % 100 == 0 or batch_index == len(loader):
                print(f"inference split={split} batch={batch_index}/{len(loader)}", flush=True)

    pred_tensor = torch.cat(preds) if preds else torch.tensor([])
    target_tensor = torch.cat(targets) if targets else torch.tensor([])
    metrics = evaluate_predictions(pred_tensor, target_tensor)
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output, index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--output", default=None)
    parser.add_argument("--gpu", default=None)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.gpu}") if args.gpu is not None and torch.cuda.is_available() else None
    print(json.dumps(run_evaluation(args.config, args.checkpoint, args.split, args.output, device=device), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
