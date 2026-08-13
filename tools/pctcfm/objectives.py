"""Modular PC-TCFM projected, transition, and margin losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tools.disttcfm.losses import energy_distance, moment_matching_loss


def distribution_match(
    generated: torch.Tensor,
    target: torch.Tensor,
    kind: str,
    *,
    center: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    normalized = center is not None or scale is not None
    if normalized:
        if center is None or scale is None or center.numel() != generated.shape[-1] or scale.shape != center.shape:
            raise ValueError("fixed descriptor center/scale do not match the descriptor width")
        generated = (generated.float() - center.to(generated)) / scale.to(generated).clamp_min(1e-4)
        target = (target.float() - center.to(target)) / scale.to(target).clamp_min(1e-4)
    if kind == "meanvar":
        return moment_matching_loss(generated, target, covariance="diagonal", normalized=not normalized)
    if kind == "energy":
        return energy_distance(generated, target, normalized=not normalized)
    raise ValueError(f"unsupported PC-TCFM distribution loss: {kind}")


def masked_transition_reconstruction(
    predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    if predicted.shape != target.shape or mask.shape != predicted.shape[:2]:
        raise ValueError("transition tensors/mask are not aligned")
    weight = mask.unsqueeze(-1).to(predicted)
    return ((predicted.float() - target.float()).square() * weight).sum() / (
        weight.sum() * predicted.shape[-1]
    ).clamp_min(1.0)


def target_margin_loss(
    predicted_distance_sq: torch.Tensor,
    target_codes: torch.Tensor,
    mask: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Hinge against the closest non-target code for a single RVQ stage."""
    if predicted_distance_sq.ndim != 3 or target_codes.shape != predicted_distance_sq.shape[:2]:
        raise ValueError("distances must be [B,T,C] and targets [B,T]")
    target_distance = predicted_distance_sq.gather(-1, target_codes[..., None]).squeeze(-1)
    wrong = predicted_distance_sq.clone()
    wrong.scatter_(-1, target_codes[..., None], torch.inf)
    nearest_wrong = wrong.min(-1).values
    losses = F.relu(float(margin) + target_distance - nearest_wrong)
    weight = mask.to(losses)
    return (losses * weight).sum() / weight.sum().clamp_min(1.0)
