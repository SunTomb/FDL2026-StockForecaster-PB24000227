"""Trading recommendation profiles for daily execution."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from inference.daily_predict import make_recommendations

PROFILE_CONFIGS: dict[str, dict[str, float | int | None]] = {
    "aggressive": {"top_k": 15, "min_exposure": 0.9, "max_exposure": 1.0, "max_weight": 0.08},
    "robust": {"top_k": 50, "min_exposure": 0.8, "max_exposure": 0.95, "max_weight": 0.03},
    "composite": {"top_k": 30, "min_exposure": 0.8, "max_exposure": 1.0, "max_weight": 0.05},
}


def make_profile_recommendations(
    scores: pd.DataFrame,
    trade_date: str | pd.Timestamp,
    capital: float = 1_000_000.0,
) -> dict[str, pd.DataFrame]:
    recommendations: dict[str, pd.DataFrame] = {}
    for name, config in PROFILE_CONFIGS.items():
        frame = make_recommendations(
            scores,
            trade_date=trade_date,
            top_k=int(config["top_k"]),
            capital=capital,
            min_exposure=float(config["min_exposure"]),
            max_exposure=float(config["max_exposure"]),
            max_weight=config["max_weight"],
        )
        frame.insert(0, "profile", name)
        recommendations[name] = frame
    return recommendations


def export_profile_recommendations(
    scores: pd.DataFrame,
    trade_date: str | pd.Timestamp,
    output_dir: str | Path,
    capital: float = 1_000_000.0,
) -> dict[str, Path]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}
    for name, frame in make_profile_recommendations(scores, trade_date=trade_date, capital=capital).items():
        output_path = output_root / f"{name}_recommendations.csv"
        frame.to_csv(output_path, index=False)
        exported[name] = output_path
    return exported
