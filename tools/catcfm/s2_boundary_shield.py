"""Mask and margin primitives for the preregistered S2-BoundaryShield."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class BoundaryShieldMasks:
    correction_btk: torch.Tensor
    boundary_fix_btk: torch.Tensor
    boundary_keep_btk: torch.Tensor
    interior_btk: torch.Tensor


def boundary_shield_masks(
    combined_correction_btk: torch.Tensor,
    teacher_codes_btk: torch.Tensor,
    target_codes_btk: torch.Tensor,
    valid_bt: torch.Tensor,
    boundary_frames: int,
) -> BoundaryShieldMasks:
    if combined_correction_btk.shape != teacher_codes_btk.shape or teacher_codes_btk.shape != target_codes_btk.shape:
        raise ValueError("code and correction tensors must all be [B,T,K]")
    if valid_bt.shape != teacher_codes_btk.shape[:2]:
        raise ValueError("valid mask must be [B,T]")
    if boundary_frames < 1:
        raise ValueError("boundary_frames must be positive")
    valid = valid_bt.bool().unsqueeze(-1)
    boundary = (
        torch.arange(teacher_codes_btk.shape[1], device=teacher_codes_btk.device)
        .view(1, -1, 1)
        .lt(boundary_frames)
    ) & valid
    interior = (~boundary) & valid
    teacher_correct = teacher_codes_btk.eq(target_codes_btk)
    boundary_fix = boundary & ~teacher_correct
    boundary_keep = boundary & teacher_correct
    correction = torch.where(
        boundary,
        boundary_fix.to(combined_correction_btk.dtype),
        combined_correction_btk,
    ) * valid.to(combined_correction_btk.dtype)
    return BoundaryShieldMasks(correction, boundary_fix, boundary_keep, interior)


def boundary_retention_loss(
    target_margin_btk: torch.Tensor,
    boundary_keep_btk: torch.Tensor,
    keep_margin: float,
) -> torch.Tensor:
    weights = boundary_keep_btk.to(target_margin_btk)
    loss = torch.relu(float(keep_margin) - target_margin_btk)
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)
