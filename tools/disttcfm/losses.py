from __future__ import annotations

import torch


def _validate_pair(generated: torch.Tensor, target: torch.Tensor) -> None:
    if generated.ndim != 2 or target.ndim != 2:
        raise ValueError("distribution samples must be [B,D]")
    if generated.shape[1] != target.shape[1]:
        raise ValueError("generated and target descriptor dimensions differ")
    if generated.shape[0] < 2 or target.shape[0] < 2:
        raise ValueError("distribution losses require at least two samples")


def moment_matching_loss(
    generated: torch.Tensor,
    target: torch.Tensor,
    *,
    covariance: str = "diagonal",
    variance_weight: float = 1.0,
    covariance_weight: float = 1.0,
    shrinkage: float = 1e-4,
    normalized: bool = True,
) -> torch.Tensor:
    _validate_pair(generated, target)
    if covariance not in {"none", "diagonal", "full"}:
        raise ValueError("covariance must be none, diagonal, or full")
    generated = generated.float()
    target = target.detach().float()
    if normalized:
        scale = target.std(0, unbiased=False).clamp_min(1e-4)
        center = target.mean(0)
        generated = (generated - center) / scale
        target = (target - center) / scale
    mean_loss = (generated.mean(0) - target.mean(0)).square().mean()
    if covariance == "none":
        return mean_loss
    generated_centered = generated - generated.mean(0)
    target_centered = target - target.mean(0)
    if covariance == "diagonal":
        generated_std = generated_centered.square().mean(0).add(shrinkage).sqrt()
        target_std = target_centered.square().mean(0).add(shrinkage).sqrt()
        return mean_loss + variance_weight * (generated_std - target_std).square().mean()
    generated_cov = generated_centered.T @ generated_centered / (generated.shape[0] - 1)
    target_cov = target_centered.T @ target_centered / (target.shape[0] - 1)
    identity = torch.eye(generated_cov.shape[0], device=generated.device, dtype=generated.dtype)
    generated_cov = generated_cov + shrinkage * identity
    target_cov = target_cov + shrinkage * identity
    return mean_loss + covariance_weight * (generated_cov - target_cov).square().mean()


def energy_distance(
    generated: torch.Tensor,
    target: torch.Tensor,
    *,
    normalized: bool = True,
) -> torch.Tensor:
    _validate_pair(generated, target)
    generated = generated.float()
    target = target.detach().float()
    if normalized:
        scale = target.std(0, unbiased=False).clamp_min(1e-4)
        generated = (generated - target.mean(0)) / scale
        target = (target - target.mean(0)) / scale
    # V-statistic over the two empirical distributions. Diagonal terms are
    # retained (and are exactly zero), making the empirical energy distance
    # non-negative for Euclidean distance without a gradient-killing clamp.
    # Work in float32 and use an explicit epsilon inside the norm so nearly
    # identical samples retain finite derivatives under mixed precision.
    def pairwise(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        difference = first[:, None, :] - second[None, :, :]
        return (difference.square().sum(dim=-1) + 1e-12).sqrt()

    cross = pairwise(generated, target).mean()
    within_generated = pairwise(generated, generated).mean()
    within_target = pairwise(target, target).mean()
    return 2.0 * cross - within_generated - within_target


def sliced_wasserstein_distance(
    generated: torch.Tensor,
    target: torch.Tensor,
    *,
    projections: torch.Tensor,
    p: int = 1,
    normalized: bool = True,
) -> torch.Tensor:
    _validate_pair(generated, target)
    if generated.shape[0] != target.shape[0]:
        raise ValueError("sliced Wasserstein currently requires matched batch sizes")
    if projections.ndim != 2 or projections.shape[0] != generated.shape[1]:
        raise ValueError("projections must be [descriptor_dim,num_projections]")
    if p not in {1, 2}:
        raise ValueError("p must be 1 or 2")
    generated = generated.float()
    target = target.detach().float()
    if normalized:
        scale = target.std(0, unbiased=False).clamp_min(1e-4)
        center = target.mean(0)
        generated = (generated - center) / scale
        target = (target - center) / scale
    directions = projections.to(generated).float()
    directions = directions / torch.linalg.vector_norm(directions, dim=0, keepdim=True).clamp_min(1e-8)
    generated_projected = torch.sort(generated @ directions, dim=0).values
    target_projected = torch.sort(target @ directions, dim=0).values
    difference = (generated_projected - target_projected).abs()
    return difference.mean() if p == 1 else difference.square().mean().sqrt()
