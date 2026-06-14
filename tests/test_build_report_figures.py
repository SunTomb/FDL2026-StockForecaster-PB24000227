"""Tests for report figure generation from competition replay outputs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.build_report_figures import build_all_figures


class BuildReportFiguresTests(unittest.TestCase):
    def test_build_all_figures_writes_expected_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            replay_dir = root / "replay"
            output_dir = root / "figures"
            replay_dir.mkdir()
            pd.DataFrame(
                {
                    "trade_date": ["20260601", "20260602", "20260601", "20260602"],
                    "model": ["ensemble", "ensemble", "gru", "gru"],
                    "top_k": [16, 16, 16, 16],
                    "equity": [1.01, 1.02, 1.00, 0.99],
                    "benchmark_return": [0.001, -0.002, 0.001, -0.002],
                }
            ).to_csv(replay_dir / "model_daily_returns.csv", index=False)
            pd.DataFrame(
                {
                    "trade_date": ["20260612"],
                    "source": ["official_final_return"],
                    "return_proxy": [-0.0329],
                    "official_final_return": [-0.0329],
                }
            ).to_csv(replay_dir / "actual_account_proxy.csv", index=False)
            pd.DataFrame(
                {
                    "model": ["ensemble", "gru"],
                    "strategy": ["top16_rebalance_1d", "top16_rebalance_1d"],
                    "top_k": [16, 16],
                    "total_return": [0.02, -0.01],
                    "mean_daily_ic": [0.03, -0.02],
                }
            ).to_csv(replay_dir / "model_strategy_metrics.csv", index=False)
            pd.DataFrame(
                {
                    "strategy": ["daily_rebalance_top16", "hold_2d_top16"],
                    "total_return": [0.02, 0.01],
                    "max_drawdown": [0.03, 0.02],
                    "mean_turnover_rate": [1.0, 0.5],
                }
            ).to_csv(replay_dir / "turnover_sensitivity_metrics.csv", index=False)
            pd.DataFrame(
                {
                    "trade_date": ["20260601", "20260602"],
                    "overlap_count": [10, 8],
                    "target_count": [16, 16],
                    "actual_count": [15, 14],
                    "jaccard": [0.5, 0.4],
                }
            ).to_csv(replay_dir / "execution_gap_summary.csv", index=False)

            outputs = build_all_figures(replay_dir, output_dir)

            self.assertEqual(
                set(outputs),
                {
                    "competition_replay_equity",
                    "competition_model_comparison",
                    "holding_turnover_sensitivity",
                    "execution_gap_attribution",
                },
            )
            for path in outputs.values():
                figure_path = Path(path)
                self.assertTrue(figure_path.exists())
                self.assertGreater(figure_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
