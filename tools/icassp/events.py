from __future__ import annotations

import math

import torch
from torch import nn


def token_change_mask(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim not in (2, 3):
        raise ValueError("tokens must be [B,T] or [B,T,K]")
    changed = tokens[:, 1:].ne(tokens[:, :-1])
    if changed.ndim == 3:
        changed = changed.any(-1)
    return torch.cat([torch.zeros_like(changed[:, :1]), changed], dim=1)


def expand_event_mask(mask: torch.Tensor, radius: int, gaussian: bool = True) -> torch.Tensor:
    if mask.ndim != 2 or radius < 0:
        raise ValueError("mask must be [B,T] and radius non-negative")
    if radius == 0:
        return mask.float()
    offsets = torch.arange(-radius, radius + 1, device=mask.device, dtype=torch.float32)
    if gaussian:
        sigma = max(radius / 2.0, 0.5)
        kernel = torch.exp(-0.5 * (offsets / sigma).square())
    else:
        kernel = torch.ones_like(offsets)
    kernel = kernel.view(1, 1, -1)
    expanded = torch.nn.functional.conv1d(mask.float().unsqueeze(1), kernel, padding=radius)
    return expanded.squeeze(1).clamp_max(1.0)


def fixed_event_weights(mask: torch.Tensor, alpha: float, radius: int = 0) -> torch.Tensor:
    if alpha < 0:
        raise ValueError("event alpha must be non-negative")
    return 1.0 + alpha * expand_event_mask(mask, radius)


class EventGate(nn.Module):
    """Small positive gate with per-utterance mean-one normalization."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[:2] != mask.shape:
            raise ValueError("gate features and mask do not align")
        raw = torch.nn.functional.softplus(self.network(features).squeeze(-1)) + 1e-4
        valid = mask.to(raw)
        mean = (raw * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1.0)
        return (raw / mean.clamp_min(1e-6)) * valid


def gate_regularization(weights: torch.Tensor, mask: torch.Tensor, min_effective_fraction: float = 0.2):
    valid = mask.to(weights)
    probability = weights * valid / (weights * valid).sum(1, keepdim=True).clamp_min(1e-8)
    entropy = -(probability.clamp_min(1e-8).log() * probability).sum(1)
    effective = entropy.exp()
    minimum = valid.sum(1) * min_effective_fraction
    collapse = torch.relu(minimum - effective).mean()
    return {"entropy": entropy.mean(), "effective_frames": effective.mean(), "anti_collapse": collapse}
