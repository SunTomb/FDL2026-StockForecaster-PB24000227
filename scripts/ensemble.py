"""Create rank-average ensemble predictions from model prediction CSV files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.ensemble import rank_average_prediction_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank-average ensemble prediction CSV files")
    parser.add_argument("--inputs", nargs="+", required=True, help="Prediction CSV files with trade_date, ts_code, score")
    parser.add_argument("--output", required=True, help="Output ensembled prediction CSV")
    args = parser.parse_args()

    ensembled = rank_average_prediction_files(args.inputs, args.output)
    print({"rows": len(ensembled), "output": args.output})


if __name__ == "__main__":
    main()
