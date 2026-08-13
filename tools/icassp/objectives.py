from __future__ import annotations

import torch
import torch.nn.functional as F


def weighted_endpoint_trajectory_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    frame_weights: torch.Tensor,
    *,
    curvature_weight: float = 0.5,
) -> torch.Tensor:
    if predicted.shape != target.shape or predicted.shape[:2] != mask.shape:
        raise ValueError("trajectory inputs do not align")
    if frame_weights.shape != mask.shape:
        raise ValueError("frame weights do not align")
    valid = mask.to(predicted) * frame_weights.to(predicted)
    endpoint = ((predicted - target).abs().sum(-1) * valid).sum() / valid.sum().clamp_min(1.0)
    if predicted.shape[1] < 2:
        return endpoint
    delta_error = (predicted[:, 1:] - predicted[:, :-1]) - (target[:, 1:] - target[:, :-1])
    delta_weight = 0.5 * (frame_weights[:, 1:] + frame_weights[:, :-1])
    delta_valid = (mask[:, 1:] & mask[:, :-1]).to(predicted) * delta_weight.to(predicted)
    motion = (delta_error.abs().sum(-1) * delta_valid).sum() / delta_valid.sum().clamp_min(1.0)
    curvature = predicted.new_tensor(0.0)
    if predicted.shape[1] >= 3:
        dd_predicted = predicted[:, 2:] - 2 * predicted[:, 1:-1] + predicted[:, :-2]
        dd_target = target[:, 2:] - 2 * target[:, 1:-1] + target[:, :-2]
        dd_weight = (frame_weights[:, 2:] + frame_weights[:, 1:-1] + frame_weights[:, :-2]) / 3
        dd_valid = (mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]).to(predicted) * dd_weight.to(predicted)
        curvature = ((dd_predicted - dd_target).abs().sum(-1) * dd_valid).sum() / dd_valid.sum().clamp_min(1.0)
    return endpoint + motion + curvature_weight * curvature


def chunk_boundary_trajectory_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    chunk_frames: int,
    radius: int = 1,
) -> torch.Tensor:
    if chunk_frames < 2 or radius < 0:
        raise ValueError("invalid chunk boundary settings")
    frames = predicted.shape[1]
    event = torch.zeros_like(mask, dtype=predicted.dtype)
    for boundary in range(chunk_frames, frames, chunk_frames):
        event[:, max(0, boundary - radius) : min(frames, boundary + radius + 1)] = 1.0
    return weighted_endpoint_trajectory_loss(predicted, target, mask, 1.0 + 4.0 * event)
