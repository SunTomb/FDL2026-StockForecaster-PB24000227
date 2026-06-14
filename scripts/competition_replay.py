"""Post-competition replay analysis for the FDL2026 simulated trading window.

The replay uses only locally saved latest prediction folders and daily close data.
Missing prediction dates carry forward the most recent saved signal folder, which
is recorded in daily_signal_map.csv for transparent post-hoc reporting.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_FILES = {
    "gru": "gru_full_2016_2024q3_latest_predictions.csv",
    "lstm": "lstm_full_2016_2024q3_latest_predictions.csv",
    "master_lite": "master_lite_full_2016_2024q3_latest_predictions.csv",
    "master_v2_a100": "master_v2_a100_2019_2024q3_latest_predictions.csv",
    "master_v2_a40": "master_v2_a40_2019_2024q3_latest_predictions.csv",
    "ensemble": "latest_predictions.csv",
}


@dataclass(frozen=True)
class ReplayConfig:
    start_date: str = "20260601"
    end_date: str = "20260612"
    latest_root: Path = Path("results")
    daily_dir: Path = Path("A股数据/daily")
    dashboard_dir: Path = Path("dashboard")
    output_dir: Path = Path("results/competition_replay")
    top_ks: tuple[int, ...] = (16, 30)
    official_final_return: float = -0.0329


def normalize_date(value: str | int | pd.Timestamp) -> str:
    """Return YYYYMMDD for common date representations."""
    text = str(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y%m%d")
    if "-" in text:
        return pd.to_datetime(text).strftime("%Y%m%d")
    return text[:8]


def discover_trading_days(daily_dir: Path, start_date: str, end_date: str) -> list[str]:
    """Discover available daily CSV dates in the inclusive competition window."""
    days: list[str] = []
    for path in sorted(daily_dir.glob("*.csv")):
        day = path.stem
        if start_date <= day <= end_date:
            days.append(day)
    return days


def build_signal_map(trading_days: Iterable[str], latest_root: Path) -> pd.DataFrame:
    """Map each trading day to the latest saved signal folder at or before that day."""
    available = sorted(
        path.name.replace("latest_", "")
        for path in latest_root.glob("latest_????????")
        if path.is_dir()
    )
    rows: list[dict[str, object]] = []
    last_signal: str | None = None
    for day in trading_days:
        day = normalize_date(day)
        if day in available:
            last_signal = day
        if last_signal is None:
            eligible = [signal_day for signal_day in available if signal_day <= day]
            if eligible:
                last_signal = eligible[-1]
        if last_signal is None:
            rows.append(
                {
                    "trade_date": day,
                    "signal_date": "",
                    "signal_folder": "",
                    "is_carried_forward": True,
                }
            )
            continue
        rows.append(
            {
                "trade_date": day,
                "signal_date": last_signal,
                "signal_folder": f"latest_{last_signal}",
                "is_carried_forward": last_signal != day,
            }
        )
    return pd.DataFrame(rows)


def _prediction_path(latest_root: Path, signal_date: str, model_name: str) -> Path:
    folder = latest_root / f"latest_{signal_date}"
    filename = MODEL_FILES[model_name]
    direct = folder / filename
    nested = folder / "predictions" / filename
    if direct.exists():
        return direct
    return nested


def load_prediction_file(path: Path) -> pd.DataFrame:
    """Load a prediction CSV and normalize the required columns."""
    frame = pd.read_csv(path)
    missing = {"ts_code", "score"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    out = frame[["ts_code", "score"]].copy()
    out["ts_code"] = out["ts_code"].astype(str)
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    return out.dropna(subset=["score"])


def load_predictions(latest_root: Path, signal_dates: Iterable[str]) -> dict[tuple[str, str], pd.DataFrame]:
    """Load all available model predictions for the requested signal dates."""
    predictions: dict[tuple[str, str], pd.DataFrame] = {}
    for signal_date in sorted({date for date in signal_dates if date}):
        for model_name in MODEL_FILES:
            path = _prediction_path(latest_root, signal_date, model_name)
            if path.exists():
                predictions[(model_name, signal_date)] = load_prediction_file(path)
    return predictions


def load_daily_returns(daily_dir: Path, trading_days: Iterable[str]) -> pd.DataFrame:
    """Load daily stock returns for competition trading days."""
    frames: list[pd.DataFrame] = []
    for day in trading_days:
        path = daily_dir / f"{normalize_date(day)}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        required = {"ts_code", "trade_date", "close", "pre_close", "pct_chg"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        part = frame[["ts_code", "trade_date", "close", "pre_close", "pct_chg"]].copy()
        part["trade_date"] = part["trade_date"].map(normalize_date)
        part["ts_code"] = part["ts_code"].astype(str)
        pct = pd.to_numeric(part["pct_chg"], errors="coerce") / 100.0
        close = pd.to_numeric(part["close"], errors="coerce")
        pre_close = pd.to_numeric(part["pre_close"], errors="coerce")
        reconstructed = close / pre_close - 1.0
        part["daily_return"] = pct.where(pct.notna(), reconstructed)
        frames.append(part[["trade_date", "ts_code", "daily_return"]])
    if not frames:
        return pd.DataFrame(columns=["trade_date", "ts_code", "daily_return"])
    return pd.concat(frames, ignore_index=True).dropna(subset=["daily_return"])


def _mean_market_return(day_returns: pd.DataFrame) -> float:
    if day_returns.empty:
        return 0.0
    return float(day_returns["daily_return"].mean())


def _daily_ic(selected_predictions: pd.DataFrame, day_returns: pd.DataFrame) -> float:
    merged = selected_predictions.merge(day_returns, on="ts_code", how="inner")
    if len(merged) < 2:
        return math.nan
    if merged["score"].nunique() < 2 or merged["daily_return"].nunique() < 2:
        return math.nan
    return float(merged["score"].corr(merged["daily_return"]))


def _format_holdings(holdings: list[str]) -> str:
    return ",".join(holdings)


def _turnover(previous: list[str], current: list[str]) -> float:
    if not current:
        return 0.0
    if not previous:
        return 1.0
    previous_set = set(previous)
    current_set = set(current)
    changed = len(current_set - previous_set)
    return changed / max(len(current_set), 1)


def _top_holdings(prediction: pd.DataFrame, top_k: int) -> list[str]:
    ranked = prediction.sort_values("score", ascending=False)
    return ranked.head(top_k)["ts_code"].astype(str).tolist()


def _portfolio_return(holdings: list[str], day_returns: pd.DataFrame) -> float:
    if not holdings:
        return 0.0
    selected = day_returns[day_returns["ts_code"].isin(holdings)]
    if selected.empty:
        return 0.0
    return float(selected["daily_return"].mean())


def simulate_topk_strategy(
    model_name: str,
    top_k: int,
    signal_map: pd.DataFrame,
    predictions: dict[tuple[str, str], pd.DataFrame],
    daily_returns: pd.DataFrame,
    rebalance_every: int = 1,
) -> pd.DataFrame:
    """Simulate equal-weight TopK strategy with optional fixed holding period."""
    rows: list[dict[str, object]] = []
    equity = 1.0
    previous_holdings: list[str] = []
    current_holdings: list[str] = []
    for idx, row in signal_map.reset_index(drop=True).iterrows():
        day = normalize_date(row["trade_date"])
        signal_date = str(row["signal_date"])
        prediction = predictions.get((model_name, signal_date), pd.DataFrame(columns=["ts_code", "score"]))
        should_rebalance = idx % rebalance_every == 0 or not current_holdings
        if should_rebalance:
            current_holdings = _top_holdings(prediction, top_k)
        day_returns = daily_returns[daily_returns["trade_date"] == day]
        daily_return = _portfolio_return(current_holdings, day_returns)
        equity *= 1.0 + daily_return
        turnover = _turnover(previous_holdings, current_holdings) if should_rebalance else 0.0
        rows.append(
            {
                "trade_date": day,
                "signal_date": signal_date,
                "model": model_name,
                "strategy": f"top{top_k}_rebalance_{rebalance_every}d",
                "top_k": top_k,
                "daily_return": daily_return,
                "equity": equity,
                "benchmark_return": _mean_market_return(day_returns),
                "daily_ic": _daily_ic(prediction, day_returns),
                "turnover_rate": turnover,
                "holding_count": len(current_holdings),
                "holdings": _format_holdings(current_holdings),
                "is_carried_forward": bool(row.get("is_carried_forward", False)),
            }
        )
        previous_holdings = list(current_holdings)
    return pd.DataFrame(rows)


def simulate_top50_retention(
    signal_map: pd.DataFrame,
    predictions: dict[tuple[str, str], pd.DataFrame],
    daily_returns: pd.DataFrame,
    target_k: int = 16,
    retain_top_n: int = 50,
) -> pd.DataFrame:
    """Simulate the live-style rule: keep old names still in top50, refill to target_k."""
    rows: list[dict[str, object]] = []
    equity = 1.0
    previous_holdings: list[str] = []
    for _, row in signal_map.reset_index(drop=True).iterrows():
        day = normalize_date(row["trade_date"])
        signal_date = str(row["signal_date"])
        prediction = predictions.get(("ensemble", signal_date), pd.DataFrame(columns=["ts_code", "score"]))
        ranked = _top_holdings(prediction, max(retain_top_n, target_k))
        retainable = set(ranked[:retain_top_n])
        kept = [code for code in previous_holdings if code in retainable]
        additions = [code for code in ranked if code not in kept]
        holdings = (kept + additions)[:target_k]
        day_returns = daily_returns[daily_returns["trade_date"] == day]
        daily_return = _portfolio_return(holdings, day_returns)
        equity *= 1.0 + daily_return
        rows.append(
            {
                "trade_date": day,
                "signal_date": signal_date,
                "model": "ensemble",
                "strategy": f"top50_retention_top{target_k}",
                "top_k": target_k,
                "daily_return": daily_return,
                "equity": equity,
                "benchmark_return": _mean_market_return(day_returns),
                "daily_ic": _daily_ic(prediction, day_returns),
                "turnover_rate": _turnover(previous_holdings, holdings),
                "holding_count": len(holdings),
                "holdings": _format_holdings(holdings),
                "is_carried_forward": bool(row.get("is_carried_forward", False)),
            }
        )
        previous_holdings = list(holdings)
    return pd.DataFrame(rows)


def calculate_metrics_from_daily(daily: pd.DataFrame) -> dict[str, float]:
    """Calculate compact metrics from a daily replay curve."""
    if daily.empty:
        return {
            "total_return": 0.0,
            "mean_daily_return": 0.0,
            "win_rate": 0.0,
            "max_drawdown": 0.0,
            "mean_daily_ic": math.nan,
            "mean_turnover_rate": 0.0,
        }
    equity = pd.to_numeric(daily["equity"], errors="coerce").ffill().fillna(1.0)
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    daily_return = pd.to_numeric(daily["daily_return"], errors="coerce").fillna(0.0)
    return {
        "total_return": float(equity.iloc[-1] - 1.0),
        "mean_daily_return": float(daily_return.mean()),
        "win_rate": float((daily_return > 0).mean()),
        "max_drawdown": float(abs(drawdown.min())),
        "mean_daily_ic": float(pd.to_numeric(daily.get("daily_ic"), errors="coerce").mean()),
        "mean_turnover_rate": float(pd.to_numeric(daily.get("turnover_rate"), errors="coerce").fillna(0.0).mean()),
    }


def build_metrics_table(daily_curves: pd.DataFrame) -> pd.DataFrame:
    """Aggregate model daily curves into one metrics table."""
    rows: list[dict[str, object]] = []
    if daily_curves.empty:
        return pd.DataFrame()
    for keys, group in daily_curves.groupby(["model", "strategy", "top_k"], dropna=False):
        model, strategy, top_k = keys
        metrics = calculate_metrics_from_daily(group.sort_values("trade_date"))
        rows.append({"model": model, "strategy": strategy, "top_k": top_k, **metrics})
    return pd.DataFrame(rows)


def _numeric_series(frame: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for column in candidates:
        if column in frame.columns:
            return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series([np.nan] * len(frame), index=frame.index, dtype="float64")


def _normalize_positions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "ts_code" not in frame.columns:
        return pd.DataFrame(columns=["ts_code", "shares", "market_value"])
    out = pd.DataFrame({"ts_code": frame["ts_code"].astype(str)})
    out["shares"] = _numeric_series(frame, ["shares", "actual_shares", "balance"]).fillna(0.0)
    out["market_value"] = _numeric_series(frame, ["market_value"]).fillna(0.0)
    price = _numeric_series(frame, ["close_price", "screen_price", "cost_price"])
    reconstructed = out["shares"] * price
    out["market_value"] = out["market_value"].where(out["market_value"] > 0, reconstructed).fillna(0.0)
    return out[out["shares"] > 0].copy()


def _snapshot_date(path: Path) -> str:
    for token in path.stem.split("_"):
        if len(token) == 8 and token.isdigit():
            return token
    return ""


def build_actual_account_proxy(dashboard_dir: Path, official_final_return: float) -> pd.DataFrame:
    """Build a best-effort actual-account proxy from local dashboard snapshots."""
    rows: list[dict[str, object]] = []
    for path in sorted(dashboard_dir.glob("current_positions_*.csv")):
        day = _snapshot_date(path)
        if not day:
            continue
        positions = _normalize_positions(path)
        market_value = float(positions["market_value"].sum()) if not positions.empty else 0.0
        rows.append(
            {
                "trade_date": day,
                "source": path.name,
                "holding_count": int(len(positions)),
                "market_value_proxy": market_value,
                "return_proxy": math.nan,
                "official_final_return": math.nan,
                "note": "positions snapshot proxy; cash may be incomplete",
            }
        )
    proxy = pd.DataFrame(rows).sort_values("trade_date") if rows else pd.DataFrame(columns=["trade_date"])
    if not proxy.empty and proxy["market_value_proxy"].iloc[0] > 0:
        base = float(proxy["market_value_proxy"].iloc[0])
        proxy["return_proxy"] = proxy["market_value_proxy"] / base - 1.0
    official = pd.DataFrame(
        [
            {
                "trade_date": "20260612",
                "source": "official_final_return",
                "holding_count": math.nan,
                "market_value_proxy": math.nan,
                "return_proxy": official_final_return,
                "official_final_return": official_final_return,
                "note": "official competition final return anchor",
            }
        ]
    )
    return pd.concat([proxy, official], ignore_index=True)


def build_execution_gap_summary(
    signal_map: pd.DataFrame,
    predictions: dict[tuple[str, str], pd.DataFrame],
    dashboard_dir: Path,
    target_k: int = 16,
) -> pd.DataFrame:
    """Compare ensemble target holdings with available real position snapshots."""
    rows: list[dict[str, object]] = []
    snapshot_paths = {_snapshot_date(path): path for path in dashboard_dir.glob("current_positions_*.csv")}
    for _, row in signal_map.iterrows():
        day = normalize_date(row["trade_date"])
        if day not in snapshot_paths:
            continue
        positions = _normalize_positions(snapshot_paths[day])
        actual = set(positions["ts_code"].astype(str))
        prediction = predictions.get(("ensemble", str(row["signal_date"])), pd.DataFrame(columns=["ts_code", "score"]))
        target = set(_top_holdings(prediction, target_k))
        overlap = len(actual & target)
        union = len(actual | target)
        market_value = float(positions["market_value"].sum()) if not positions.empty else 0.0
        rows.append(
            {
                "trade_date": day,
                "signal_date": row["signal_date"],
                "target_k": target_k,
                "target_count": len(target),
                "actual_count": len(actual),
                "overlap_count": overlap,
                "jaccard": overlap / union if union else math.nan,
                "actual_market_value_proxy": market_value,
                "position_snapshot": snapshot_paths[day].name,
                "note": "overlap only; unmatched causes include fills, cash, limit-up/down, queue, and manual execution constraints",
            }
        )
    return pd.DataFrame(rows)


def write_outputs(config: ReplayConfig) -> dict[str, str]:
    """Run the full replay and write all CSV/JSON artifacts."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    trading_days = discover_trading_days(config.daily_dir, config.start_date, config.end_date)
    signal_map = build_signal_map(trading_days, config.latest_root)
    predictions = load_predictions(config.latest_root, signal_map["signal_date"].dropna().astype(str).tolist())
    daily_returns = load_daily_returns(config.daily_dir, trading_days)

    model_daily_frames: list[pd.DataFrame] = []
    for model_name in MODEL_FILES:
        for top_k in config.top_ks:
            model_daily_frames.append(
                simulate_topk_strategy(model_name, top_k, signal_map, predictions, daily_returns)
            )
    model_daily = pd.concat(model_daily_frames, ignore_index=True) if model_daily_frames else pd.DataFrame()
    model_metrics = build_metrics_table(model_daily)

    turnover_frames = [
        simulate_topk_strategy("ensemble", 16, signal_map, predictions, daily_returns, rebalance_every=1).assign(
            strategy="daily_rebalance_top16"
        ),
        simulate_topk_strategy("ensemble", 16, signal_map, predictions, daily_returns, rebalance_every=2).assign(
            strategy="hold_2d_top16"
        ),
        simulate_topk_strategy("ensemble", 16, signal_map, predictions, daily_returns, rebalance_every=3).assign(
            strategy="hold_3d_top16"
        ),
        simulate_top50_retention(signal_map, predictions, daily_returns, target_k=16, retain_top_n=50),
    ]
    turnover_daily = pd.concat(turnover_frames, ignore_index=True)
    turnover_metrics = build_metrics_table(turnover_daily)

    actual_proxy = build_actual_account_proxy(config.dashboard_dir, config.official_final_return)
    execution_gap = build_execution_gap_summary(signal_map, predictions, config.dashboard_dir, target_k=16)

    outputs = {
        "daily_signal_map": config.output_dir / "daily_signal_map.csv",
        "model_daily_returns": config.output_dir / "model_daily_returns.csv",
        "model_strategy_metrics": config.output_dir / "model_strategy_metrics.csv",
        "turnover_sensitivity_daily": config.output_dir / "turnover_sensitivity_daily.csv",
        "turnover_sensitivity_metrics": config.output_dir / "turnover_sensitivity_metrics.csv",
        "actual_account_proxy": config.output_dir / "actual_account_proxy.csv",
        "execution_gap_summary": config.output_dir / "execution_gap_summary.csv",
        "summary": config.output_dir / "summary.json",
    }
    signal_map.to_csv(outputs["daily_signal_map"], index=False)
    model_daily.to_csv(outputs["model_daily_returns"], index=False)
    model_metrics.to_csv(outputs["model_strategy_metrics"], index=False)
    turnover_daily.to_csv(outputs["turnover_sensitivity_daily"], index=False)
    turnover_metrics.to_csv(outputs["turnover_sensitivity_metrics"], index=False)
    actual_proxy.to_csv(outputs["actual_account_proxy"], index=False)
    execution_gap.to_csv(outputs["execution_gap_summary"], index=False)

    summary = {
        "start_date": config.start_date,
        "end_date": config.end_date,
        "trading_days": trading_days,
        "available_signal_dates": sorted({date for _, date in predictions}),
        "missing_signal_policy": "carry forward the most recent saved latest_YYYYMMDD folder",
        "official_final_return": config.official_final_return,
        "outputs": {name: str(path) for name, path in outputs.items()},
    }
    outputs["summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {name: str(path) for name, path in outputs.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay FDL2026 competition-window model strategies.")
    parser.add_argument("--start_date", default="20260601")
    parser.add_argument("--end_date", default="20260612")
    parser.add_argument("--latest_root", default="results")
    parser.add_argument("--daily_dir", default="A股数据/daily")
    parser.add_argument("--dashboard_dir", default="dashboard")
    parser.add_argument("--output_dir", default="results/competition_replay")
    parser.add_argument("--official_final_return", type=float, default=-0.0329)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ReplayConfig(
        start_date=normalize_date(args.start_date),
        end_date=normalize_date(args.end_date),
        latest_root=Path(args.latest_root),
        daily_dir=Path(args.daily_dir),
        dashboard_dir=Path(args.dashboard_dir),
        output_dir=Path(args.output_dir),
        official_final_return=args.official_final_return,
    )
    outputs = write_outputs(config)
    print(outputs)


if __name__ == "__main__":
    main()
