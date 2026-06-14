"""Export aggressive, robust, and composite daily recommendation lists."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from inference.profiles import export_profile_recommendations


def main() -> None:
    parser = argparse.ArgumentParser(description="Export three daily trading recommendation profiles")
    parser.add_argument("--scores", required=True, help="CSV with ts_code and score columns")
    parser.add_argument("--date", required=True, help="Signal date in YYYYMMDD format")
    parser.add_argument("--capital", type=float, default=1_000_000.0)
    parser.add_argument("--output_dir", default="results/daily_profiles")
    args = parser.parse_args()

    outputs = export_profile_recommendations(pd.read_csv(args.scores), args.date, args.output_dir, capital=args.capital)
    print({name: str(path) for name, path in outputs.items()})


if __name__ == "__main__":
    main()
