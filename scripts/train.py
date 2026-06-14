"""Training CLI for MASTER-Lite and baseline experiments."""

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

from data.dataset import EPS, StockWindowDataset, split_by_date
from models.baselines.gru import GRUBaseline
from models.baselines.lstm import LSTMBaseline
from models.baselines.mlp import MLPBaseline
from models.losses import CombinedLoss
from models.master_lite import MasterLite
from training.trainer import train_one_epoch


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"ts_code", "trade_date", "label"}
    return [column for column in frame.columns if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])]


def _build_model(config: dict[str, Any], d_feat: int, window_size: int) -> torch.nn.Module:
    model_config = config.get("model", {})
    name = model_config.get("name", "mlp")
    if name == "mlp":
        return MLPBaseline(d_feat=d_feat, window_size=window_size, hidden_dims=model_config.get("mlp", {}).get("hidden_dims", [256, 128, 64]))
    if name == "lstm":
        lstm_config = model_config.get("lstm", {})
        return LSTMBaseline(d_feat=d_feat, hidden_size=lstm_config.get("hidden_size", 128), num_layers=lstm_config.get("num_layers", 2))
    if name == "gru":
        gru_config = model_config.get("gru", {})
        return GRUBaseline(d_feat=d_feat, hidden_size=gru_config.get("hidden_size", 128), num_layers=gru_config.get("num_layers", 2))
    return MasterLite(
        d_feat=d_feat,
        d_market=model_config.get("d_market", 10),
        d_model=model_config.get("d_model", 128),
        nhead=model_config.get("nhead", 8),
        num_layers=model_config.get("num_layers", 2),
        d_news=model_config.get("d_news", 64),
        dropout=model_config.get("dropout", 0.1),
    )


def _training_collate(batch: list[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]]) -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.stack([item[0] for item in batch])
    xs = torch.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0)
    mean = xs.mean(dim=1, keepdim=True)
    std = xs.std(dim=1, unbiased=False, keepdim=True)
    xs = torch.where(std < EPS, torch.zeros_like(xs), (xs - mean) / std)
    ys = torch.stack([item[1] for item in batch])
    return xs, ys


def run_training(config_path: str | Path, device: torch.device | None = None) -> dict[str, Any]:
    config = _load_config(config_path)
    data_config = config.get("data", {})
    training_config = config.get("training", {})
    paths_config = config.get("paths", {})

    feature_file = data_config.get("feature_file")
    if feature_file is None:
        raise ValueError("data.feature_file must point to a CSV or Parquet feature matrix")
    feature_path = Path(feature_file)
    frame = pd.read_parquet(feature_path) if feature_path.suffix == ".parquet" else pd.read_csv(feature_path)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])

    train_frame, _, _ = split_by_date(
        frame,
        train_start=data_config.get("train_start", "19000101"),
        train_end=data_config.get("train_end", "29991231"),
        valid_start=data_config.get("valid_start", data_config.get("train_start", "19000101")),
        valid_end=data_config.get("valid_end", data_config.get("train_end", "29991231")),
        test_start=data_config.get("test_start", data_config.get("train_start", "19000101")),
        test_end=data_config.get("test_end", data_config.get("train_end", "29991231")),
    )
    features = _feature_columns(train_frame)
    log_dir = Path(paths_config.get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train_{Path(config_path).stem}_{int(time.time())}.log"

    def write_log(message: str) -> None:
        with log_path.open("a", encoding="utf-8") as file:
            file.write(message + "\n")
            file.flush()

    write_log(f"feature_file={feature_path}")
    write_log(f"train_rows={len(train_frame)} feature_count={len(features)}")
    dataset = StockWindowDataset(train_frame, feature_columns=features, window_size=data_config.get("window_size", 20), normalize_windows=False)
    if len(dataset) == 0:
        raise ValueError("No training windows available; check date range, labels, and window_size")

    num_workers = int(training_config.get("num_workers", 0))
    loader = DataLoader(
        dataset,
        batch_size=training_config.get("batch_size", 2048),
        shuffle=True,
        collate_fn=_training_collate,
        num_workers=num_workers,
        pin_memory=device is not None and device.type == "cuda",
    )
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(config, d_feat=len(features), window_size=data_config.get("window_size", 20))
    write_log(f"dataset_windows={len(dataset)} batches={len(loader)} batch_size={training_config.get('batch_size', 2048)} num_workers={num_workers} device={device} use_amp={bool(training_config.get('use_amp', False))}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.get("learning_rate", training_config.get("lr", 1.0e-4)),
        weight_decay=training_config.get("weight_decay", 1.0e-5),
    )
    loss_config = training_config.get("loss", {})
    loss_fn = CombinedLoss(
        mse_weight=loss_config.get("mse_weight", 0.5),
        ic_weight=loss_config.get("ic_weight", 0.3),
        rank_weight=loss_config.get("rank_weight", 0.2),
    )

    train_loss = 0.0
    epochs = int(training_config.get("num_epochs", training_config.get("epochs", 1)))
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        def on_progress(batch_index: int, total_batches: int, batch_loss: float) -> None:
            write_log(f"epoch={epoch} batch={batch_index}/{total_batches} loss={batch_loss:.8f}")

        train_loss = train_one_epoch(
            model,
            loader,
            optimizer,
            loss_fn,
            device=device,
            gradient_clip=training_config.get("gradient_clip"),
            log_interval=int(training_config.get("log_interval", 100)),
            progress_callback=on_progress,
            use_amp=bool(training_config.get("use_amp", False)),
        )
        write_log(f"epoch={epoch} train_loss={train_loss:.8f} elapsed_sec={time.time() - epoch_start:.2f}")

    checkpoint_dir = Path(paths_config.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "last_model.pth"
    torch.save({"model_state_dict": model.state_dict(), "feature_columns": features, "config": config}, checkpoint_path)
    write_log(f"checkpoint_path={checkpoint_path}")
    return {"epochs": epochs, "train_loss": float(train_loss), "checkpoint_path": str(checkpoint_path), "n_samples": len(dataset), "log_path": str(log_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MASTER-Lite or baseline model")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--gpu", default=None)
    args = parser.parse_args()

    device = None
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    result = run_training(args.config, device=device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
