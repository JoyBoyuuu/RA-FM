from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TemporalComponent:
    values: torch.Tensor
    mask: torch.Tensor


def trajectory_components(
    trajectory: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, TemporalComponent]:
    """Return motion, shape, magnitude, direction, and directional-change tracks."""
    if trajectory.ndim != 3 or mask.shape != trajectory.shape[:2]:
        raise ValueError("trajectory must be [B,T,D] and mask must be [B,T]")
    motion = trajectory[:, 1:] - trajectory[:, :-1]
    motion_mask = mask[:, 1:] & mask[:, :-1]
    shape = motion[:, 1:] - motion[:, :-1]
    shape_mask = motion_mask[:, 1:] & motion_mask[:, :-1]
    direction = F.normalize(motion.float(), dim=-1, eps=1e-8).to(motion)
    motion_magnitude = torch.linalg.vector_norm(motion.float(), dim=-1).to(motion)
    shape_magnitude = torch.linalg.vector_norm(shape.float(), dim=-1).to(shape)
    if motion.shape[1] >= 2:
        directional_change = (
            1.0 - F.cosine_similarity(motion[:, 1:].float(), motion[:, :-1].float(), dim=-1)
        ).to(motion)
    else:
        directional_change = motion.new_zeros(motion.shape[0], 0)
    return {
        "motion": TemporalComponent(motion, motion_mask),
        "shape": TemporalComponent(shape, shape_mask),
        "direction": TemporalComponent(direction, motion_mask),
        "motion_magnitude": TemporalComponent(motion_magnitude, motion_mask),
        "shape_magnitude": TemporalComponent(shape_magnitude, shape_mask),
        "directional_change": TemporalComponent(directional_change, shape_mask),
    }


def _masked_scalar_stats(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.ndim != 2 or mask.shape != values.shape:
        raise ValueError("scalar values and mask must both be [B,T]")
    rows = []
    for sample, valid in zip(values, mask):
        selected = sample[valid]
        if selected.numel() == 0:
            rows.append(torch.zeros(7, device=values.device, dtype=values.dtype))
            continue
        mean = selected.mean()
        std = selected.float().std(unbiased=False).to(values)
        quantiles = torch.quantile(selected.float(), selected.new_tensor([0.1, 0.25, 0.5, 0.75, 0.9])).to(values)
        rows.append(torch.cat([mean.reshape(1), std.reshape(1), quantiles]))
    return torch.stack(rows)


def _masked_vector_stats(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.unsqueeze(-1).to(values)
    count = weight.sum(dim=1).clamp_min(1.0)
    mean = (values * weight).sum(dim=1) / count
    variance = ((values - mean[:, None]).square() * weight).sum(dim=1) / count
    return torch.cat([mean, (variance + 1e-12).sqrt()], dim=-1)


def pooled_trajectory_descriptor(
    trajectory: torch.Tensor,
    mask: torch.Tensor,
    *,
    prefix_last_two: torch.Tensor | None = None,
    vector_projection: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a differentiable fixed-length descriptor for batch distribution matching.

    The default descriptor uses scalar motion/shape/direction statistics plus
    path length and endpoint displacement. An optional fixed projection adds
    projected mean/std motion and shape without materializing full covariance.
    """
    components = trajectory_components(trajectory, mask)
    scalar_parts = [
        _masked_scalar_stats(components[name].values, components[name].mask)
        for name in ("motion_magnitude", "shape_magnitude", "directional_change")
    ]
    motion = components["motion"]
    path_length = (components["motion_magnitude"].values * motion.mask.to(trajectory)).sum(dim=1, keepdim=True)
    lengths = mask.sum(dim=1).clamp_min(1)
    first = trajectory[:, 0]
    last = trajectory[torch.arange(trajectory.shape[0], device=trajectory.device), lengths - 1]
    displacement = torch.linalg.vector_norm((last - first).float(), dim=-1, keepdim=True).to(trajectory)
    descriptor = [*scalar_parts, path_length, displacement]

    if prefix_last_two is not None:
        if prefix_last_two.shape != (trajectory.shape[0], 2, trajectory.shape[2]):
            raise ValueError("prefix_last_two must be [B,2,D]")
        boundary_motion = trajectory[:, 0] - prefix_last_two[:, -1]
        prefix_motion = prefix_last_two[:, -1] - prefix_last_two[:, -2]
        boundary_shape = boundary_motion - prefix_motion
        descriptor.extend(
            [
                torch.linalg.vector_norm(boundary_motion.float(), dim=-1, keepdim=True).to(trajectory),
                torch.linalg.vector_norm(boundary_shape.float(), dim=-1, keepdim=True).to(trajectory),
                F.cosine_similarity(boundary_motion.float(), prefix_motion.float(), dim=-1).to(trajectory).unsqueeze(-1),
            ]
        )

    if vector_projection is not None:
        if vector_projection.ndim != 2 or vector_projection.shape[0] != trajectory.shape[-1]:
            raise ValueError("vector_projection must be [latent_dim, projected_dim]")
        projection = vector_projection.to(device=trajectory.device, dtype=trajectory.dtype)
        descriptor.extend(
            [
                _masked_vector_stats(motion.values @ projection, motion.mask),
                _masked_vector_stats(components["shape"].values @ projection, components["shape"].mask),
            ]
        )
    return torch.cat(descriptor, dim=-1)


def local_window_descriptor(
    trajectory: torch.Tensor,
    mask: torch.Tensor,
    *,
    window_frames: int = 6,
    max_frames: int | None = None,
) -> torch.Tensor:
    """Summarize local motion/shape behavior in fixed non-overlapping windows.

    Each window contributes masked mean and standard deviation for motion
    magnitude, shape magnitude, and directional change.  The output width is
    fixed by the padded trajectory length, while padded frames contribute
    zeros and never affect a valid window statistic.
    """
    if window_frames < 1:
        raise ValueError("window_frames must be positive")
    if max_frames is not None and max_frames < 2:
        raise ValueError("max_frames must be at least two")
    components = trajectory_components(trajectory, mask)
    motion_frames = (max_frames - 1) if max_frames is not None else max(trajectory.shape[1] - 1, 1)
    tracks = []
    for name in ("motion_magnitude", "shape_magnitude", "directional_change"):
        component = components[name]
        values = component.values
        valid = component.mask
        if values.shape[1] < motion_frames:
            padding = motion_frames - values.shape[1]
            values = F.pad(values, (0, padding))
            valid = F.pad(valid, (0, padding), value=False)
        tracks.append((values[:, :motion_frames], valid[:, :motion_frames]))

    rows = []
    for start in range(0, motion_frames, window_frames):
        stop = min(start + window_frames, motion_frames)
        for values, valid in tracks:
            window_values = values[:, start:stop]
            window_mask = valid[:, start:stop]
            weight = window_mask.to(window_values)
            count = weight.sum(dim=1).clamp_min(1.0)
            mean = (window_values * weight).sum(dim=1) / count
            variance = ((window_values - mean[:, None]).square() * weight).sum(dim=1) / count
            rows.extend([mean[:, None], (variance + 1e-12).sqrt()[:, None]])
    return torch.cat(rows, dim=-1)


def deterministic_projection(
    input_dim: int,
    output_dim: int,
    seed: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if not 0 < output_dim <= input_dim:
        raise ValueError("projection dimension must be in [1,input_dim]")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(input_dim, output_dim, generator=generator, dtype=torch.float64)
    orthogonal, _ = torch.linalg.qr(matrix, mode="reduced")
    return orthogonal.to(device=device, dtype=dtype)


def deterministic_directions(
    input_dim: int,
    count: int,
    seed: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return deterministic normalized directions; count may exceed input_dim."""
    if input_dim < 1 or count < 1:
        raise ValueError("input_dim and count must be positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    directions = torch.randn(input_dim, count, generator=generator, dtype=torch.float64)
    directions = directions / torch.linalg.vector_norm(directions, dim=0, keepdim=True).clamp_min(1e-12)
    return directions.to(device=device, dtype=dtype)
