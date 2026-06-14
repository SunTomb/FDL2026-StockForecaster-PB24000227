"""Training loop utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn


def _unpack_batch(batch: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if isinstance(batch, (list, tuple)) and len(batch) == 2:
        x, y = batch
        return x.to(device), y.to(device), None, None
    if isinstance(batch, (list, tuple)) and len(batch) >= 4:
        x, y, market, news = batch[:4]
        return x.to(device), y.to(device), market.to(device), news.to(device)
    if isinstance(batch, (list, tuple)) and len(batch) == 3:
        x, y, _meta = batch
        return x.to(device), y.to(device), None, None
    raise TypeError("Unsupported batch format")


def _forward_model(model: nn.Module, x: torch.Tensor, market: torch.Tensor | None, news: torch.Tensor | None) -> torch.Tensor:
    if market is not None:
        return model(x, market, news)
    if hasattr(model, "d_market"):
        market = torch.zeros(x.shape[0], int(getattr(model, "d_market")), dtype=x.dtype, device=x.device)
        news_input_dim = int(getattr(model, "news_input_dim", 4))
        news = torch.zeros(x.shape[0], news_input_dim, dtype=x.dtype, device=x.device)
        return model(x, market, news)
    return model(x)


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[Any],
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    gradient_clip: float | None = None,
    log_interval: int = 0,
    progress_callback: Callable[[int, int, float], None] | None = None,
    use_amp: bool = False,
) -> float:
    model.to(device)
    model.train()
    total_loss = 0.0
    total_items = 0
    total_batches = len(loader) if hasattr(loader, "__len__") else 0
    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    for batch_index, batch in enumerate(loader, start=1):
        x, y, market, news = _unpack_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            pred = _forward_model(model, x, market, news)
            loss = loss_fn(pred, y)
        scaler.scale(loss).backward()
        if gradient_clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        batch_loss = float(loss.detach())
        total_loss += batch_loss * x.shape[0]
        total_items += x.shape[0]
        if progress_callback is not None and log_interval > 0 and (batch_index == 1 or batch_index % log_interval == 0 or batch_index == total_batches):
            progress_callback(batch_index, total_batches, batch_loss)
    return total_loss / max(total_items, 1)
