"""Rank-average prediction ensembling helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def rank_average_predictions(predictions: list[pd.DataFrame]) -> pd.DataFrame:
    if not predictions:
        return pd.DataFrame(columns=["trade_date", "ts_code", "score"])

    ranked_frames: list[pd.DataFrame] = []
    for model_index, frame in enumerate(predictions):
        pred = frame.copy()
        pred["trade_date"] = pd.to_datetime(pred["trade_date"])
        pred["ts_code"] = pred["ts_code"].astype(str)
        pred[f"rank_score_{model_index}"] = pred.groupby("trade_date")["score"].rank(method="average", pct=True)
        columns = ["trade_date", "ts_code", f"rank_score_{model_index}"]
        if model_index == 0 and "label" in pred.columns:
            columns.append("label")
        ranked_frames.append(pred[columns])

    merged = ranked_frames[0]
    for frame in ranked_frames[1:]:
        merged = merged.merge(frame, on=["trade_date", "ts_code"], how="inner")

    rank_columns = [column for column in merged.columns if column.startswith("rank_score_")]
    merged["score"] = merged[rank_columns].mean(axis=1)
    output_columns = ["trade_date", "ts_code", "score"]
    if "label" in merged.columns:
        output_columns.append("label")
    return merged[output_columns].sort_values(["trade_date", "ts_code"]).reset_index(drop=True)


def rank_average_prediction_files(input_paths: list[str | Path], output_path: str | Path) -> pd.DataFrame:
    predictions = [pd.read_csv(path) for path in input_paths]
    ensembled = rank_average_predictions(predictions)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ensembled.to_csv(output, index=False)
    return ensembled
