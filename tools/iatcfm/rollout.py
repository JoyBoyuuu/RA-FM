"""Differentiable inference-matched fixed-step rollout primitives."""

from __future__ import annotations

import torch

from endpoint_losses import prefix_anchored_trajectory_loss
from tcfm_utils import masked_mse


def parse_step_choices(value: str | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(value, str):
        values = tuple(int(item) for item in value.split(",") if item.strip())
    else:
        values = tuple(int(item) for item in value)
    if any(item <= 0 for item in values):
        raise ValueError("rollout step choices must be positive")
    if len(values) != len(set(values)):
        raise ValueError("rollout step choices must be unique")
    return values


def choose_rollout_steps(
    fixed_steps: int,
    choices: tuple[int, ...],
    generator: torch.Generator,
    device: torch.device,
) -> int:
    if fixed_steps > 0 and choices:
        raise ValueError("use fixed rollout steps or random choices, not both")
    if fixed_steps > 0:
        return int(fixed_steps)
    if not choices:
        return 0
    index = int(torch.randint(len(choices), (), device=device, generator=generator))
    return int(choices[index])


def euler_rollout(
    flow_loss,
    condition: torch.Tensor,
    *,
    steps: int,
    generator: torch.Generator | None = None,
    initial_noise: torch.Tensor | None = None,
    temperature: float = 0.8,
    cfg_scale: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the exact fixed-step Euler update used by ``FlowLoss.sample``.

    Unlike the inference helper, this function intentionally retains the full
    autograd graph and returns the initial noise for matched evaluation.
    """
    if steps <= 0:
        raise ValueError("Euler rollout requires a positive number of steps")
    if temperature <= 0:
        raise ValueError("rollout temperature must be positive")
    if cfg_scale < 0:
        raise ValueError("CFG scale must be nonnegative")
    shape = (condition.shape[0], condition.shape[1], flow_loss.target_dim)
    if initial_noise is None:
        initial_noise = torch.randn(
            shape,
            device=condition.device,
            dtype=condition.dtype,
            generator=generator,
        ) * temperature
    elif initial_noise.shape != shape:
        raise ValueError(
            f"initial noise shape {tuple(initial_noise.shape)} does not match {shape}"
        )
    x = initial_noise
    dt = x.new_tensor(1.0 / steps)
    null = flow_loss.null_emb.weight.to(condition).view(1, 1, -1)
    for index in range(steps):
        tau = x.new_full(x.shape[:2], index / steps)
        if cfg_scale > 0:
            combined_x = torch.cat([x, x], dim=0)
            combined_tau = torch.cat([tau, tau], dim=0)
            combined_condition = torch.cat(
                [condition, null.expand_as(condition)], dim=0
            )
            conditional, unconditional = flow_loss.net(
                combined_x, combined_tau, combined_condition
            ).chunk(2, dim=0)
            velocity = conditional + cfg_scale * (conditional - unconditional)
        else:
            velocity = flow_loss.net(x, tau, condition)
        x = x + dt * velocity
    return x, initial_noise


def long_range_drift(predicted, target, mask):
    """Error in first-to-last future displacement for each valid sequence."""
    lengths = mask.long().sum(dim=1).clamp_min(1)
    batch = torch.arange(predicted.shape[0], device=predicted.device)
    last = lengths - 1
    predicted_delta = predicted[batch, last] - predicted[:, 0]
    target_delta = target[batch, last] - target[:, 0]
    return (predicted_delta - target_delta).abs().sum(dim=-1).mean()


def rollout_temporal_losses(
    generated,
    target,
    mask,
    prefix_last_two,
    *,
    boundary_frames=16,
    curvature_weight=0.5,
    direction_weight=0.1,
):
    temporal = prefix_anchored_trajectory_loss(
        generated,
        target,
        mask,
        prefix_last_two,
        boundary_frames=boundary_frames,
        curvature_weight=curvature_weight,
        direction_weight=direction_weight,
    )
    return {
        "rollout_total": temporal["transition"] + temporal["boundary"],
        "rollout_trajectory": temporal["transition"],
        "rollout_boundary": temporal["boundary"],
        "rollout_motion": temporal["motion"],
        "rollout_curvature": temporal["curvature"],
        "rollout_direction": temporal["direction"],
        "rollout_boundary_motion": temporal["boundary_motion"],
        "rollout_boundary_curvature": temporal["boundary_curvature"],
        "rollout_endpoint_mse": masked_mse(generated, target, mask),
        "rollout_long_range_drift": long_range_drift(generated, target, mask),
    }
