"""Loss functions for return prediction and cross-sectional ranking."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

EPS = 1e-8


def _valid_pair(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mask = torch.isfinite(pred) & torch.isfinite(target)
    return pred[mask], target[mask]


def ic_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred, target = _valid_pair(pred.flatten(), target.flatten())
    if pred.numel() < 2:
        return pred.sum() * 0.0
    pred_centered = pred - pred.mean()
    target_centered = target - target.mean()
    pred_norm = torch.sqrt(pred_centered.square().sum() + EPS)
    target_norm = torch.sqrt(target_centered.square().sum() + EPS)
    corr = (pred_centered * target_centered).sum() / (pred_norm * target_norm)
    return -corr


def pairwise_rank_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred, target = _valid_pair(pred.flatten(), target.flatten())
    if pred.numel() < 2:
        return pred.sum() * 0.0
    pred_diff = pred.unsqueeze(0) - pred.unsqueeze(1)
    target_diff = target.unsqueeze(0) - target.unsqueeze(1)
    mask = target_diff > 0
    if not mask.any():
        return pred.sum() * 0.0
    return F.softplus(-pred_diff[mask]).mean()


class CombinedLoss(nn.Module):
    def __init__(self, mse_weight: float = 0.5, ic_weight: float = 0.3, rank_weight: float = 0.2) -> None:
        super().__init__()
        self.mse_weight = mse_weight
        self.ic_weight = ic_weight
        self.rank_weight = rank_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_valid, target_valid = _valid_pair(pred.flatten(), target.flatten())
        if pred_valid.numel() == 0:
            return pred.sum() * 0.0
        mse = F.mse_loss(pred_valid, target_valid)
        return self.mse_weight * mse + self.ic_weight * ic_loss(pred_valid, target_valid) + self.rank_weight * pairwise_rank_loss(pred_valid, target_valid)
