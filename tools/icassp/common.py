from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import torch


def endpoint_from_velocity(
    x_tau: torch.Tensor,
    tau: torch.Tensor,
    velocity: torch.Tensor,
    x0: torch.Tensor,
    sigma_min: float,
) -> torch.Tensor:
    """Recover the clean endpoint implied by a conditional velocity."""
    if x_tau.shape != velocity.shape or x_tau.shape != x0.shape:
        raise ValueError("x_tau, velocity, and x0 must have the same shape")
    if tau.shape != x_tau.shape[:2]:
        raise ValueError("tau must have shape [batch, frames]")
    return x_tau + (1.0 - tau.unsqueeze(-1)) * velocity - sigma_min * x0


def _canonical(value):
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float):
        return float(f"{value:.12g}")
    return value


def stable_config_id(config: Mapping, length: int = 16) -> str:
    """Return an order-independent deterministic experiment identifier."""
    if length < 8:
        raise ValueError("config IDs shorter than eight hex characters are unsafe")
    payload = json.dumps(_canonical(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:length]
