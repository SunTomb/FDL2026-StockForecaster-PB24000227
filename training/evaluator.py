"""Evaluation metrics for prediction quality."""

from __future__ import annotations

import torch

EPS = 1e-8


def _valid_pair(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pred = pred.detach().flatten().float()
    target = target.detach().flatten().float()
    mask = torch.isfinite(pred) & torch.isfinite(target)
    return pred[mask], target[mask]


def compute_ic(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred, target = _valid_pair(pred, target)
    if pred.numel() < 2:
        return 0.0
    pred_centered = pred - pred.mean()
    target_centered = target - target.mean()
    corr = (pred_centered * target_centered).sum() / (torch.sqrt(pred_centered.square().sum()) * torch.sqrt(target_centered.square().sum()) + EPS)
    return float(corr)


def evaluate_predictions(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred, target = _valid_pair(pred, target)
    if pred.numel() == 0:
        return {"ic": 0.0, "direction_accuracy": 0.0, "mse": 0.0}
    direction = (torch.sign(pred) == torch.sign(target)).float().mean()
    mse = torch.mean((pred - target).square())
    return {"ic": compute_ic(pred, target), "direction_accuracy": float(direction), "mse": float(mse)}
