from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import endpoint_from_velocity


def paired_flow_times(
    shape: tuple[int, int],
    generator: torch.Generator,
    *,
    strategy: str = "low_high",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if strategy == "uniform_independent":
        first = torch.rand(shape, generator=generator, device=device, dtype=dtype)
        second = torch.rand(shape, generator=generator, device=device, dtype=dtype)
    elif strategy == "low_high":
        first = 0.05 + 0.40 * torch.rand(shape, generator=generator, device=device, dtype=dtype)
        second = 0.55 + 0.40 * torch.rand(shape, generator=generator, device=device, dtype=dtype)
    elif strategy == "adjacent":
        first = 0.05 + 0.85 * torch.rand(shape, generator=generator, device=device, dtype=dtype)
        gap = 0.05 * torch.rand(shape, generator=generator, device=device, dtype=dtype)
        second = (first + gap).clamp_max(0.95)
    else:
        raise ValueError(f"unsupported flow-time strategy: {strategy}")
    return first, second


def flow_state(x0: torch.Tensor, x1: torch.Tensor, tau: torch.Tensor, sigma_min: float):
    return (1.0 - (1.0 - sigma_min) * tau.unsqueeze(-1)) * x0 + tau.unsqueeze(-1) * x1


def consistency_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    mask: torch.Tensor,
    *,
    teacher_side: str = "higher",
    symmetric: bool = False,
) -> torch.Tensor:
    if first.shape != second.shape or first.shape[:2] != mask.shape:
        raise ValueError("endpoint and mask shapes do not align")
    if symmetric:
        left, right = first, second
    elif teacher_side == "lower":
        left, right = first.detach(), second
    elif teacher_side == "higher":
        left, right = first, second.detach()
    elif teacher_side == "random":
        if bool(torch.randint(0, 2, ()).item()):
            left, right = first.detach(), second
        else:
            left, right = first, second.detach()
    else:
        raise ValueError(f"unsupported teacher side: {teacher_side}")
    error = (left - right).abs().sum(-1)
    weight = mask.to(error)
    return (error * weight).sum() / weight.sum().clamp_min(1.0)


def transition_consistency_loss(
    first: torch.Tensor, second: torch.Tensor, mask: torch.Tensor, order: int = 1
) -> torch.Tensor:
    if order not in (1, 2):
        raise ValueError("transition order must be one or two")
    left, right, valid = first, second.detach(), mask
    for _ in range(order):
        left = left[:, 1:] - left[:, :-1]
        right = right[:, 1:] - right[:, :-1]
        valid = valid[:, 1:] & valid[:, :-1]
    error = (left - right).abs().sum(-1)
    weight = valid.to(error)
    return (error * weight).sum() / weight.sum().clamp_min(1.0)
