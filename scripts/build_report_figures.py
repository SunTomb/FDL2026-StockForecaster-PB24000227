"""Build report figures from post-competition replay outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _pct(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce") * 100.0


def build_equity_figure(replay_dir: Path, output_dir: Path) -> Path:
    daily = pd.read_csv(replay_dir / "model_daily_returns.csv")
    actual = pd.read_csv(replay_dir / "actual_account_proxy.csv")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for top_k in [16, 30]:
        subset = daily[(daily["model"] == "ensemble") & (daily["top_k"] == top_k)].sort_values("trade_date")
        if not subset.empty:
            ax.plot(subset["trade_date"], subset["equity"], marker="o", label=f"Ensemble Top{top_k}")
    benchmark = daily[(daily["model"] == "ensemble") & (daily["top_k"] == 16)].sort_values("trade_date")
    if not benchmark.empty:
        bench_equity = (1.0 + pd.to_numeric(benchmark["benchmark_return"], errors="coerce").fillna(0.0)).cumprod()
        ax.plot(benchmark["trade_date"], bench_equity, linestyle="--", color="gray", label="全市场等权基准")
    official = actual[actual["source"] == "official_final_return"]
    if not official.empty:
        ax.scatter(
            [official.iloc[-1]["trade_date"]],
            [1.0 + float(official.iloc[-1]["official_final_return"])],
            color="red",
            zorder=5,
            label="官方最终收益 -3.29%",
        )
    ax.axhline(1.0, color="black", linewidth=0.8)
    ax.set_title("比赛期赛后回放净值曲线")
    ax.set_xlabel("交易日")
    ax.set_ylabel("净值（起点=1）")
    ax.tick_params(axis="x", rotation=35)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = output_dir / "competition_replay_equity.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def build_model_comparison_figure(replay_dir: Path, output_dir: Path) -> Path:
    metrics = pd.read_csv(replay_dir / "model_strategy_metrics.csv")
    subset = metrics[metrics["top_k"].isin([16, 30])].copy()
    subset["label"] = subset["model"] + " Top" + subset["top_k"].astype(str)
    subset = subset.sort_values(["top_k", "total_return"], ascending=[True, False])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    axes[0].barh(subset["label"], _pct(subset["total_return"]), color="#4C78A8")
    axes[0].set_title("TopK总收益")
    axes[0].set_xlabel("收益率(%)")
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[1].barh(subset["label"], subset["mean_daily_ic"], color="#F58518")
    axes[1].set_title("日均IC")
    axes[1].set_xlabel("IC")
    axes[1].axvline(0, color="black", linewidth=0.8)
    fig.suptitle("五模型与Competition Ensemble比赛期对比")
    fig.tight_layout()
    path = output_dir / "competition_model_comparison.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def build_turnover_figure(replay_dir: Path, output_dir: Path) -> Path:
    metrics = pd.read_csv(replay_dir / "turnover_sensitivity_metrics.csv")
    labels = metrics["strategy"].astype(str)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    axes[0].bar(labels, _pct(metrics["total_return"]), color="#54A24B")
    axes[0].set_title("总收益")
    axes[0].set_ylabel("%")
    axes[1].bar(labels, _pct(metrics["max_drawdown"]), color="#E45756")
    axes[1].set_title("最大回撤")
    axes[1].set_ylabel("%")
    axes[2].bar(labels, _pct(metrics["mean_turnover_rate"]), color="#72B7B2")
    axes[2].set_title("平均换手率")
    axes[2].set_ylabel("%")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("持仓周期与Top50留存规则敏感性")
    fig.tight_layout()
    path = output_dir / "holding_turnover_sensitivity.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def build_execution_gap_figure(replay_dir: Path, output_dir: Path) -> Path:
    gap = pd.read_csv(replay_dir / "execution_gap_summary.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    if not gap.empty:
        axes[0].plot(gap["trade_date"], gap["overlap_count"], marker="o", label="重合持仓数")
        axes[0].plot(gap["trade_date"], gap["target_count"], linestyle="--", label="目标持仓数")
        axes[0].plot(gap["trade_date"], gap["actual_count"], linestyle="--", label="真实持仓数")
        axes[1].bar(gap["trade_date"], gap["jaccard"], color="#B279A2", label="Jaccard重合度")
    axes[0].set_title("模型目标组合与真实持仓数量对比")
    axes[0].set_ylabel("股票数")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_title("目标-真实持仓重合度")
    axes[1].set_ylabel("Jaccard")
    axes[1].set_xlabel("交易日")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "execution_gap_attribution.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def build_all_figures(replay_dir: Path, output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "competition_replay_equity": build_equity_figure(replay_dir, output_dir),
        "competition_model_comparison": build_model_comparison_figure(replay_dir, output_dir),
        "holding_turnover_sensitivity": build_turnover_figure(replay_dir, output_dir),
        "execution_gap_attribution": build_execution_gap_figure(replay_dir, output_dir),
    }
    return {name: str(path) for name, path in paths.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build report figures from competition replay outputs.")
    parser.add_argument("--replay_dir", default="results/competition_replay")
    parser.add_argument("--output_dir", default="report/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = build_all_figures(Path(args.replay_dir), Path(args.output_dir))
    print(outputs)


if __name__ == "__main__":
    main()
