"""Projected-embedding and soft codec-transition temporal descriptors."""

from __future__ import annotations

import torch

from tools.disttcfm.descriptors import local_window_descriptor, pooled_trajectory_descriptor


CODEBOOK_GROUPS = {
    "q0": (0,),
    "q0_q3": tuple(range(4)),
    "q4_q7": tuple(range(4, 8)),
    "q8_q15": tuple(range(8, 16)),
    "all": tuple(range(16)),
}


def soft_change_probability(previous: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    if previous.shape != current.shape or previous.ndim != 3:
        raise ValueError("soft assignments must be aligned [B,T,C]")
    return 1.0 - (previous * current).sum(-1)


def code_change_probabilities(probabilities: tuple[torch.Tensor, ...]) -> torch.Tensor:
    if not probabilities:
        raise ValueError("at least one codebook probability tensor is required")
    shapes = {tuple(value.shape[:2]) for value in probabilities}
    if len(shapes) != 1:
        raise ValueError("codebook probabilities must share batch/time dimensions")
    return torch.stack(
        [soft_change_probability(value[:, :-1], value[:, 1:]) for value in probabilities],
        dim=-1,
    )


def hard_change_targets(codes_btk: torch.Tensor) -> torch.Tensor:
    if codes_btk.ndim != 3:
        raise ValueError("hard codes must be [B,T,K]")
    return codes_btk[:, 1:].ne(codes_btk[:, :-1]).float()


def _masked_stats(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weight = mask.to(values)
    while weight.ndim < values.ndim:
        weight = weight.unsqueeze(-1)
    count = weight.sum(1).clamp_min(1.0)
    mean = (values * weight).sum(1) / count
    variance = ((values - mean[:, None]).square() * weight).sum(1) / count
    return mean, (variance + 1e-12).sqrt()


def transition_descriptor(
    change_btk: torch.Tensor,
    mask_bt: torch.Tensor,
    *,
    groups: tuple[str, ...] = ("q0", "q0_q3", "q4_q7", "q8_q15", "all"),
) -> torch.Tensor:
    """Summarize soft or hard adjacent-frame code transitions per sequence."""
    if change_btk.ndim != 3 or mask_bt.shape != change_btk.shape[:2]:
        raise ValueError("change must be [B,T-1,K] and mask must be [B,T-1]")
    parts = []
    for name in groups:
        indices = [index for index in CODEBOOK_GROUPS[name] if index < change_btk.shape[-1]]
        if not indices:
            continue
        selected = change_btk[..., indices]
        mean, std = _masked_stats(selected, mask_bt)
        count = selected.sum(-1)
        count_mean, count_std = _masked_stats(count, mask_bt)
        rate = selected.mean(-1)
        repeated = rate[:, 1:] * rate[:, :-1] if rate.shape[1] > 1 else rate[:, :0]
        repeated_mask = mask_bt[:, 1:] & mask_bt[:, :-1] if mask_bt.shape[1] > 1 else mask_bt[:, :0]
        repeated_mean, _ = _masked_stats(repeated, repeated_mask)
        expected_run = 1.0 / count_mean.clamp_min(1e-4)
        boundary = selected[:, 0] if selected.shape[1] else selected.new_zeros(selected.shape[0], len(indices))
        parts.extend([mean, std, count_mean[:, None], count_std[:, None], expected_run[:, None], repeated_mean[:, None], boundary])
    return torch.cat(parts, dim=-1)


def projected_descriptors(
    projected_btc: torch.Tensor,
    mask: torch.Tensor,
    *,
    prefix_last_two: torch.Tensor,
    vector_projection: torch.Tensor,
    local_window_frames: int = 6,
    local_max_frames: int = 62,
) -> tuple[torch.Tensor, torch.Tensor]:
    pooled = pooled_trajectory_descriptor(
        projected_btc, mask, prefix_last_two=prefix_last_two, vector_projection=vector_projection
    )
    local = local_window_descriptor(
        projected_btc, mask, window_frames=local_window_frames, max_frames=local_max_frames
    )
    return pooled, local
