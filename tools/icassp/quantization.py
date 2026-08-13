from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def squared_distances(frames: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Memory-stable squared Euclidean distances for [N,D] and [C,D]."""
    if frames.ndim != 2 or codebook.ndim != 2 or frames.shape[1] != codebook.shape[1]:
        raise ValueError("frames and codebook must be [N,D] and [C,D]")
    frames_f = frames.float()
    codebook_f = codebook.float()
    result = (
        frames_f.square().sum(-1, keepdim=True)
        + codebook_f.square().sum(-1).unsqueeze(0)
        - 2.0 * frames_f @ codebook_f.T
    )
    return result.clamp_min_(0.0)


def soft_assignments(
    frames: torch.Tensor, codebook: torch.Tensor, temperature: float
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return torch.softmax(-squared_distances(frames, codebook) / temperature, dim=-1)


def nearest_negative_indices(distances: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if distances.ndim != 2 or targets.shape != distances.shape[:1]:
        raise ValueError("distances must be [N,C] and targets [N]")
    masked = distances.clone()
    masked.scatter_(1, targets.long().unsqueeze(1), torch.inf)
    return masked.argmin(dim=1)


def target_margin(
    frames: torch.Tensor, codebook: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    distances = squared_distances(frames, codebook)
    target_distance = distances.gather(1, targets.long().unsqueeze(1)).squeeze(1)
    negative = nearest_negative_indices(distances, targets)
    negative_distance = distances.gather(1, negative.unsqueeze(1)).squeeze(1)
    return negative_distance - target_distance, target_distance, negative_distance


def qce_loss(
    frames: torch.Tensor,
    codebook: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = -squared_distances(frames, codebook) / temperature
    loss = F.cross_entropy(logits, targets.long(), reduction="none")
    if mask is None:
        return loss.mean()
    weight = mask.reshape(-1).to(loss)
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


def codebook_margin_loss(
    frames: torch.Tensor,
    codebook: torch.Tensor,
    targets: torch.Tensor,
    margin: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if margin < 0:
        raise ValueError("margin must be non-negative")
    signed_margin, _, _ = target_margin(frames, codebook, targets)
    loss = F.relu(float(margin) - signed_margin)
    if mask is None:
        return loss.mean()
    weight = mask.reshape(-1).to(loss)
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


def transition_labels(codes: torch.Tensor) -> torch.Tensor:
    """Return change/no-change labels for [B,T,K] code sequences."""
    if codes.ndim != 3:
        raise ValueError("codes must have shape [batch, frames, codebooks]")
    return codes[:, 1:].ne(codes[:, :-1])


@dataclass(frozen=True)
class FlipCounts:
    desired: torch.Tensor
    undesired: torch.Tensor
    changed: torch.Tensor


def flip_counts(before: torch.Tensor, after: torch.Tensor, target: torch.Tensor) -> FlipCounts:
    if before.shape != after.shape or before.shape != target.shape:
        raise ValueError("before, after, and target code tensors must align")
    changed = after.ne(before)
    desired = changed & after.eq(target) & before.ne(target)
    undesired = changed & (~desired)
    return FlipCounts(desired=desired, undesired=undesired, changed=changed)


def straight_through_quantize(frames: torch.Tensor, codebook: torch.Tensor):
    distances = squared_distances(frames, codebook)
    indices = distances.argmin(dim=-1)
    hard = F.embedding(indices, codebook)
    return frames + (hard - frames).detach(), indices


def soft_quantize(frames: torch.Tensor, codebook: torch.Tensor, temperature: float):
    probabilities = soft_assignments(frames, codebook, temperature)
    return probabilities @ codebook.to(probabilities), probabilities
