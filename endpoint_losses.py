import torch
import torch.nn.functional as F


def _valid_mean(x, mask, weight=None, eps=1e-8):
    mask = mask.to(dtype=x.dtype, device=x.device)
    if weight is not None:
        weight = weight.to(dtype=x.dtype, device=x.device)
        mask = mask * weight
    return (x * mask).sum() / mask.sum().clamp_min(eps)


def _tau_weight(tau, mask, mode):
    if mode == "none":
        return torch.ones_like(mask, dtype=tau.dtype)
    if mode == "one_minus_tau":
        return 1.0 - tau
    if mode == "sqrt_one_minus_tau":
        return torch.sqrt((1.0 - tau).clamp_min(0.0))
    if mode == "tau_lt_0p8":
        return (tau < 0.8).to(tau.dtype)
    raise ValueError(f"unsupported tau_weighting: {mode}")


def _delta_terms(x_hat, x_ref, mask, tau, tau_weighting, boundary_frames=None):
    if x_hat.shape[1] < 2:
        zero = x_hat.new_tensor(0.0)
        return {"dx_l1": zero, "dx_cos": zero, "ddx_l1": zero}

    dx_hat = x_hat[:, 1:] - x_hat[:, :-1]
    dx_ref = x_ref[:, 1:] - x_ref[:, :-1]
    dx_mask = mask[:, 1:] & mask[:, :-1]
    dx_weight = _tau_weight(tau[:, 1:], dx_mask, tau_weighting)
    if boundary_frames is not None:
        keep = torch.arange(dx_mask.shape[1], device=dx_mask.device).unsqueeze(0) < max(boundary_frames - 1, 1)
        dx_mask = dx_mask & keep

    dx_l1 = _valid_mean((dx_hat - dx_ref).abs().sum(dim=-1), dx_mask, dx_weight)
    cosine_distance = (1.0 - F.cosine_similarity(dx_hat.float(), dx_ref.float(), dim=-1)).clamp_min(0.0)
    dx_cos = _valid_mean(cosine_distance, dx_mask, dx_weight)

    if x_hat.shape[1] >= 3:
        ddx_hat = x_hat[:, 2:] - 2 * x_hat[:, 1:-1] + x_hat[:, :-2]
        ddx_ref = x_ref[:, 2:] - 2 * x_ref[:, 1:-1] + x_ref[:, :-2]
        ddx_mask = mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
        ddx_weight = _tau_weight(tau[:, 2:], ddx_mask, tau_weighting)
        if boundary_frames is not None:
            keep = torch.arange(ddx_mask.shape[1], device=ddx_mask.device).unsqueeze(0) < max(boundary_frames - 2, 1)
            ddx_mask = ddx_mask & keep
        ddx_l1 = _valid_mean((ddx_hat - ddx_ref).abs().sum(dim=-1), ddx_mask, ddx_weight)
    else:
        ddx_l1 = x_hat.new_tensor(0.0)
    return {"dx_l1": dx_l1, "dx_cos": dx_cos, "ddx_l1": ddx_l1}


def endpoint_transition_boundary_loss(
    x_hat,
    x_ref,
    mask,
    tau,
    extra_loss="none",
    boundary_frames=16,
    delta2_weight=0.5,
    dx_cos_weight=0.1,
    tau_weighting="none",
):
    if extra_loss == "none":
        return x_hat.new_tensor(0.0), {
            "extra_transition_loss": 0.0,
            "extra_boundary_loss": 0.0,
            "extra_dx_l1": 0.0,
            "extra_ddx_l1": 0.0,
            "extra_dx_cos": 0.0,
        }
    if extra_loss not in {"transition", "boundary", "transition_boundary"}:
        raise ValueError(f"unsupported extra_loss for this helper: {extra_loss}")

    total = x_hat.new_tensor(0.0)
    out = {}
    if extra_loss in {"transition", "transition_boundary"}:
        tr = _delta_terms(x_hat, x_ref, mask, tau, tau_weighting, boundary_frames=None)
        tr_loss = tr["dx_l1"] + delta2_weight * tr["ddx_l1"] + dx_cos_weight * tr["dx_cos"]
        total = total + tr_loss
        out.update(
            {
                "extra_transition_loss": float(tr_loss.detach().item()),
                "extra_dx_l1": float(tr["dx_l1"].detach().item()),
                "extra_ddx_l1": float(tr["ddx_l1"].detach().item()),
                "extra_dx_cos": float(tr["dx_cos"].detach().item()),
            }
        )
    else:
        out.update({"extra_transition_loss": 0.0, "extra_dx_l1": 0.0, "extra_ddx_l1": 0.0, "extra_dx_cos": 0.0})

    if extra_loss in {"boundary", "transition_boundary"}:
        bd = _delta_terms(x_hat, x_ref, mask, tau, tau_weighting, boundary_frames=boundary_frames)
        bd_loss = bd["dx_l1"] + delta2_weight * bd["ddx_l1"]
        total = total + bd_loss
        out.update(
            {
                "extra_boundary_loss": float(bd_loss.detach().item()),
                "extra_boundary_dx_l1": float(bd["dx_l1"].detach().item()),
                "extra_boundary_ddx_l1": float(bd["ddx_l1"].detach().item()),
            }
        )
    else:
        out.update({"extra_boundary_loss": 0.0, "extra_boundary_dx_l1": 0.0, "extra_boundary_ddx_l1": 0.0})
    out["extra_loss_total_unweighted"] = float(total.detach().item())
    return total, out


def _weighted_valid_mean(x, mask, weight=None, eps=1e-8):
    mask = mask.to(dtype=x.dtype, device=x.device)
    if weight is not None:
        mask = mask * weight.to(dtype=x.dtype, device=x.device)
    return (x * mask).sum() / mask.sum().clamp_min(eps)


def prefix_anchored_trajectory_loss(
    x_hat,
    x_ref,
    mask,
    prefix_last_two,
    *,
    boundary_frames=16,
    curvature_weight=0.5,
    direction_weight=0.1,
    q0_target=None,
    q0_change_weight=1.0,
):
    """TCFM losses with a real prefix-to-future speech-time boundary.

    Global motion/curvature/direction terms operate within the future segment.
    The boundary term prepends the final two clean prefix latents, so its first
    displacement and curvature cross the observed-prefix/generated-future splice.
    """
    if prefix_last_two.ndim != 3 or prefix_last_two.shape[1] != 2:
        raise ValueError("prefix_last_two must have shape [batch, 2, latent_dim]")
    if x_hat.shape != x_ref.shape or x_hat.shape[:2] != mask.shape:
        raise ValueError("x_hat, x_ref, and mask shapes are inconsistent")

    zero = x_hat.new_tensor(0.0)
    if x_hat.shape[1] < 2:
        global_motion = global_curvature = global_direction = zero
    else:
        dx_hat = x_hat[:, 1:] - x_hat[:, :-1]
        dx_ref = x_ref[:, 1:] - x_ref[:, :-1]
        dx_mask = mask[:, 1:] & mask[:, :-1]
        global_motion = _weighted_valid_mean((dx_hat - dx_ref).abs().sum(dim=-1), dx_mask)
        global_direction = _weighted_valid_mean(
            (1.0 - F.cosine_similarity(dx_hat.float(), dx_ref.float(), dim=-1)).clamp_min(0.0),
            dx_mask,
        )
        if x_hat.shape[1] >= 3:
            ddx_hat = x_hat[:, 2:] - 2 * x_hat[:, 1:-1] + x_hat[:, :-2]
            ddx_ref = x_ref[:, 2:] - 2 * x_ref[:, 1:-1] + x_ref[:, :-2]
            ddx_mask = mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
            global_curvature = _weighted_valid_mean((ddx_hat - ddx_ref).abs().sum(dim=-1), ddx_mask)
        else:
            global_curvature = zero

    # Prefix states are observed clean latents and are identical on both sides.
    anchored_hat = torch.cat([prefix_last_two, x_hat], dim=1)
    anchored_ref = torch.cat([prefix_last_two, x_ref], dim=1)
    prefix_mask = torch.ones(mask.shape[0], 2, dtype=torch.bool, device=mask.device)
    anchored_mask = torch.cat([prefix_mask, mask], dim=1)

    bd_dx_hat = anchored_hat[:, 1:] - anchored_hat[:, :-1]
    bd_dx_ref = anchored_ref[:, 1:] - anchored_ref[:, :-1]
    bd_dx_mask = anchored_mask[:, 1:] & anchored_mask[:, :-1]
    # Index 0 is prefix[-2] -> prefix[-1]; boundary supervision starts at
    # index 1, which is prefix[-1] -> future[0].
    bd_dx_mask[:, 0] = False
    dx_keep = torch.arange(bd_dx_mask.shape[1], device=mask.device).unsqueeze(0)
    bd_dx_mask &= (dx_keep >= 1) & (dx_keep < boundary_frames + 1)

    bd_ddx_hat = anchored_hat[:, 2:] - 2 * anchored_hat[:, 1:-1] + anchored_hat[:, :-2]
    bd_ddx_ref = anchored_ref[:, 2:] - 2 * anchored_ref[:, 1:-1] + anchored_ref[:, :-2]
    bd_ddx_mask = anchored_mask[:, 2:] & anchored_mask[:, 1:-1] & anchored_mask[:, :-2]
    ddx_keep = torch.arange(bd_ddx_mask.shape[1], device=mask.device).unsqueeze(0)
    bd_ddx_mask &= ddx_keep < boundary_frames

    dx_weight = None
    ddx_weight = None
    if q0_target is not None:
        if q0_target.shape != mask.shape:
            raise ValueError("q0_target must have shape [batch, future_frames]")
        token_change = q0_target[:, 1:].ne(q0_target[:, :-1])
        future_dx_weight = torch.where(
            token_change,
            torch.full_like(token_change, q0_change_weight, dtype=x_hat.dtype),
            torch.ones_like(token_change, dtype=x_hat.dtype),
        )
        # The prefix-to-first-future transition has no aligned q0 pair and
        # keeps unit weight. Subsequent entries correspond to future changes.
        dx_weight = torch.ones_like(bd_dx_mask, dtype=x_hat.dtype)
        dx_weight[:, 2 : 2 + future_dx_weight.shape[1]] = future_dx_weight

        ddx_change = torch.zeros_like(bd_ddx_mask)
        if token_change.shape[1] > 0:
            ddx_change[:, 1 : 1 + token_change.shape[1]] = token_change
        if token_change.shape[1] > 1:
            ddx_change[:, 2 : 1 + token_change.shape[1]] |= token_change[:, :-1]
        ddx_weight = torch.where(
            ddx_change,
            torch.full_like(ddx_change, q0_change_weight, dtype=x_hat.dtype),
            torch.ones_like(ddx_change, dtype=x_hat.dtype),
        )

    boundary_motion = _weighted_valid_mean(
        (bd_dx_hat - bd_dx_ref).abs().sum(dim=-1), bd_dx_mask, dx_weight
    )
    boundary_curvature = _weighted_valid_mean(
        (bd_ddx_hat - bd_ddx_ref).abs().sum(dim=-1), bd_ddx_mask, ddx_weight
    )
    transition = global_motion + curvature_weight * global_curvature + direction_weight * global_direction
    boundary = boundary_motion + curvature_weight * boundary_curvature
    return {
        "transition": transition,
        "boundary": boundary,
        "motion": global_motion,
        "curvature": global_curvature,
        "direction": global_direction,
        "boundary_motion": boundary_motion,
        "boundary_curvature": boundary_curvature,
    }
