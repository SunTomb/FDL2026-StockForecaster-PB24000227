"""Baseline training CLI placeholder."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline sequence models")
    parser.add_argument("--model", choices=["mlp", "lstm", "gru"], default="mlp")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--gpu", default="0")
    parser.parse_args()
    raise SystemExit("Baseline training orchestration is not wired yet; baseline model modules are available.")


if __name__ == "__main__":
    main()
