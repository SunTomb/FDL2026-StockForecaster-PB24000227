"""Run strategy parameter sweeps from prediction and return CSV files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from backtest.sweep import run_strategy_sweep


def _parse_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def _parse_floats_or_none(value: str) -> list[float | None]:
    result: list[float | None] = []
    for item in value.split(","):
        if not item:
            continue
        result.append(None if item.lower() == "none" else float(item))
    return result


def _parse_exposure_ranges(value: str) -> list[tuple[float, float]]:
    ranges: list[tuple[float, float]] = []
    for item in value.split(","):
        if not item:
            continue
        left, right = item.split(":")
        ranges.append((float(left), float(right)))
    return ranges


def _read_table(path: str | Path) -> pd.DataFrame:
    table_path = Path(path)
    if table_path.suffix == ".parquet":
        return pd.read_parquet(table_path)
    return pd.read_csv(table_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dynamic strategy parameter sweep")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--returns", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_stocks", default="15,30,50")
    parser.add_argument("--k_turnover", default="3,5,10")
    parser.add_argument("--exposures", default="0.8:1.0,0.85:1.0,1.0:1.0")
    parser.add_argument("--max_weights", default="none,0.05,0.07")
    parser.add_argument("--initial_capital", type=float, default=1_000_000.0)
    args = parser.parse_args()

    sweep = run_strategy_sweep(
        _read_table(args.predictions),
        _read_table(args.returns),
        n_stocks_values=_parse_ints(args.n_stocks),
        k_turnover_values=_parse_ints(args.k_turnover),
        exposure_ranges=_parse_exposure_ranges(args.exposures),
        max_weight_values=_parse_floats_or_none(args.max_weights),
        initial_capital=args.initial_capital,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(output, index=False)
    print({"rows": len(sweep), "output": str(output)})


if __name__ == "__main__":
    main()
