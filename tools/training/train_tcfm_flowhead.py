import argparse
import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import munch
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import MimiModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from endpoint_losses import prefix_anchored_trajectory_loss
from tools.decoded_bridge.decoder_feature_loss import (
    decoder_feature_trajectory_loss,
    decoder_transformer_features,
    repeat_frame_mask,
)
from tools.disttcfm.descriptors import (
    deterministic_directions,
    deterministic_projection,
    local_window_descriptor,
    pooled_trajectory_descriptor,
)
from tools.disttcfm.losses import (
    energy_distance,
    moment_matching_loss,
    sliced_wasserstein_distance,
)
from tools.icassp.events import fixed_event_weights, token_change_mask
from tools.icassp.flow_time import consistency_loss, flow_state, transition_consistency_loss
from tools.icassp.mimi_rvq import split_rvq_objective
from tools.icassp.objectives import (
    chunk_boundary_trajectory_loss,
    weighted_endpoint_trajectory_loss,
)
from tools.pctcfm.descriptors import (
    code_change_probabilities,
    hard_change_targets,
    projected_descriptors,
    transition_descriptor,
)
from tools.pctcfm.objectives import distribution_match
from tools.pctcfm.rvq import MimiRVQAdapter, annealed_temperature
from tools.pctcfm.spc import selective_projection_and_losses
from tcfm_utils import (
    TCFMDumpDataset,
    MatchedBatchStream,
    flow_endpoint_from_velocity,
    inject_lora,
    load_flowhead_adaptation,
    lora_state_dict,
    configure_flowhead_trainable,
    masked_mse,
    sample_flow_path,
    save_json,
    set_seed,
    tcfm_collate,
    tensor_fingerprint,
    trainable_state_dict,
)
from trainer import LanguageModeling


def load_flowhead(checkpoint, config, device):
    with open(config) as handle:
        conf = munch.munchify(yaml.safe_load(handle))
    model_args = type("Args", (), {})()
    model = LanguageModeling(model_args, conf)
    state = torch.load(checkpoint, map_location="cpu")
    if "epoch" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    return model.loss_fn.net.to(device).float(), conf


def to_device(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def normalize_distribution_descriptors(generated, target, args, center=None, scale=None):
    generated = generated.float()
    target = target.detach().float()
    if not args.dist_normalize:
        return generated, target
    if center is None or scale is None:
        center = target.mean(0)
        scale = target.std(0, unbiased=False).clamp_min(1e-4)
    else:
        center = center.to(generated).float()
        scale = scale.to(generated).float().clamp_min(1e-4)
    return (generated - center) / scale, (target - center) / scale


def distribution_loss(generated, target, args, swd_projection, center=None, scale=None):
    generated, target = normalize_distribution_descriptors(
        generated, target, args, center=center, scale=scale
    )
    if args.dist_loss == "meanvar":
        return moment_matching_loss(
            generated, target, covariance="diagonal", normalized=False
        )
    if args.dist_loss == "covariance":
        return moment_matching_loss(
            generated,
            target,
            covariance="full",
            shrinkage=args.dist_shrinkage,
            normalized=False,
        )
    if args.dist_loss == "energy":
        return energy_distance(generated, target, normalized=False)
    if args.dist_loss == "swd":
        return sliced_wasserstein_distance(
            generated,
            target,
            projections=swd_projection,
            p=args.dist_swd_p,
            normalized=False,
        )
    raise ValueError(f"unsupported distribution loss: {args.dist_loss}")


def common_distribution_metrics(generated, target, args, projections, center=None, scale=None):
    generated, target = normalize_distribution_descriptors(
        generated, target, args, center=center, scale=scale
    )
    generated_centered = generated - generated.mean(0)
    target_centered = target - target.mean(0)
    generated_covariance = generated_centered.T @ generated_centered / (generated.shape[0] - 1)
    target_covariance = target_centered.T @ target_centered / (target.shape[0] - 1)
    quantiles = generated.new_tensor([0.1, 0.25, 0.5, 0.75, 0.9])
    if generated.shape[1] < 26:
        raise ValueError("pooled descriptor is missing prefix-boundary fields")
    return {
        "common_mean": (generated.mean(0) - target.mean(0)).square().mean().sqrt(),
        "common_variance": (
            generated.std(0, unbiased=False) - target.std(0, unbiased=False)
        ).square().mean().sqrt(),
        "common_covariance": (generated_covariance - target_covariance).square().mean().sqrt(),
        "common_energy": energy_distance(generated, target, normalized=False),
        "common_global": energy_distance(generated, target, normalized=False),
        "common_swd": sliced_wasserstein_distance(
            generated, target, projections=projections, p=1, normalized=False
        ),
        "common_quantile": (
            torch.quantile(generated, quantiles, dim=0)
            - torch.quantile(target, quantiles, dim=0)
        ).abs().mean(),
        "common_boundary": energy_distance(
            generated[:, 23:26], target[:, 23:26], normalized=False
        ),
    }


def compute_losses(
    flowhead,
    base_flowhead,
    batch,
    args,
    sigma_min,
    resample_path=False,
    flow_generator=None,
    decoder_bridge=None,
    decoder_fraction=None,
    dist_projection=None,
    swd_projection=None,
    common_swd_projection=None,
    dist_center=None,
    dist_scale=None,
    local_center=None,
    local_scale=None,
    include_common_metrics=False,
    pc_adapter=None,
    pc_teacher_flowhead=None,
):
    if resample_path:
        if flow_generator is None:
            raise ValueError("resampled training paths require an explicit flow generator")
        x0, tau, x_tau, target_velocity = sample_flow_path(
            batch["x1"], sigma_min, args.t_dist, flow_generator
        )
    else:
        x0 = batch["x0"]
        tau = batch["tau"]
        x_tau = batch["x_tau"]
        target_velocity = batch["u_gt"]
    velocity = flowhead(x_tau, tau, batch["z_t"])
    with torch.no_grad():
        base_velocity = base_flowhead(x_tau, tau, batch["z_t"])
    cfm = masked_mse(velocity, target_velocity, batch["mask"])
    drift = masked_mse(velocity, base_velocity, batch["mask"])
    endpoint = flow_endpoint_from_velocity(x_tau, tau, velocity, x0, sigma_min)
    trajectory = prefix_anchored_trajectory_loss(
        endpoint,
        batch["x1"],
        batch["mask"],
        batch["prefix_last_two"],
        boundary_frames=args.boundary_frames,
        curvature_weight=args.curvature_weight,
        direction_weight=args.direction_weight,
        q0_target=batch.get("q0_target") if args.method == "q0_tcfm" else None,
        q0_change_weight=args.q0_change_weight,
    )
    transition_weight = args.lambda_transition * args.trajectory_scale if args.method in {"tcfm", "disttcfm", "pctcfm", "spctcfm"} else 0.0
    boundary_weight = args.lambda_boundary if args.method in {"tcfm", "q0_tcfm", "disttcfm", "pctcfm", "spctcfm"} else 0.0
    boundary_weight = boundary_weight * args.trajectory_scale
    drift_weight = (
        args.lambda_drift
        if args.method in {"cfm_drift", "tcfm", "q0_tcfm", "decoder_tcfm", "disttcfm", "pctcfm", "spctcfm"}
        else 0.0
    )
    total = cfm + drift_weight * drift
    total = total + transition_weight * trajectory["transition"] + boundary_weight * trajectory["boundary"]
    decoder_losses = {
        "decoder_feature_motion": total.new_tensor(0.0),
        "decoder_feature_curvature": total.new_tensor(0.0),
        "decoder_feature_total": total.new_tensor(0.0),
    }
    if args.method == "decoder_tcfm":
        if decoder_bridge is None:
            raise ValueError("decoder_tcfm requires a frozen Mimi decoder bridge")
        fraction = args.decoder_batch_fraction if decoder_fraction is None else decoder_fraction
        selected = max(1, min(endpoint.shape[0], int(round(endpoint.shape[0] * fraction))))
        future_frames = min(args.decoder_future_frames, endpoint.shape[1])
        chosen = slice(0, selected)
        mean = decoder_bridge["mean"].to(device=endpoint.device, dtype=endpoint.dtype)
        std = decoder_bridge["std"].to(device=endpoint.device, dtype=endpoint.dtype)
        predicted_raw = endpoint[chosen, :future_frames] * std + mean
        target_raw = batch["x1"][chosen, :future_frames] * std + mean
        prefix_raw = batch["prefix_last_two"][chosen] * std + mean
        predicted_input = torch.cat([prefix_raw, predicted_raw], dim=1)
        target_input = torch.cat([prefix_raw, target_raw], dim=1)
        input_mask = torch.cat(
            [
                torch.ones(selected, 2, dtype=torch.bool, device=endpoint.device),
                batch["mask"][chosen, :future_frames],
            ],
            dim=1,
        )
        predicted_features, _ = decoder_transformer_features(
            decoder_bridge["mimi"],
            predicted_input,
            num_quantizers=args.decoder_num_quantizers,
            straight_through=True,
        )
        with torch.no_grad():
            target_features, _ = decoder_transformer_features(
                decoder_bridge["mimi"],
                target_input,
                num_quantizers=args.decoder_num_quantizers,
                straight_through=False,
            )
        feature_mask = repeat_frame_mask(input_mask, predicted_features.shape[1])
        decoder_losses = decoder_feature_trajectory_loss(
            predicted_features,
            target_features,
            feature_mask,
            curvature_weight=args.decoder_curvature_weight,
        )
        total = total + args.lambda_decoder_feature * decoder_losses["decoder_feature_total"]
    icassp_losses = {
        "qefm_qce": total.new_tensor(0.0),
        "qefm_margin": total.new_tensor(0.0),
        "qefm_transition": total.new_tensor(0.0),
        "btcfm_endpoint": total.new_tensor(0.0),
        "btcfm_transition": total.new_tensor(0.0),
        "btcfm_second_cfm": total.new_tensor(0.0),
        "eafm_weighted": total.new_tensor(0.0),
        "ccfm_boundary": total.new_tensor(0.0),
        "disttcfm_distribution": total.new_tensor(0.0),
        "disttcfm_flow_distribution": total.new_tensor(0.0),
        "common_mean": total.new_tensor(0.0),
        "common_variance": total.new_tensor(0.0),
        "common_covariance": total.new_tensor(0.0),
        "common_energy": total.new_tensor(0.0),
        "common_global": total.new_tensor(0.0),
        "common_local": total.new_tensor(0.0),
        "common_swd": total.new_tensor(0.0),
        "common_quantile": total.new_tensor(0.0),
        "common_boundary": total.new_tensor(0.0),
        "pctcfm_projected": total.new_tensor(0.0),
        "pctcfm_transition_distribution": total.new_tensor(0.0),
        "pctcfm_continuous_distribution": total.new_tensor(0.0),
        "pctcfm_margin": total.new_tensor(0.0),
        "pctcfm_soft_hard_rmse": total.new_tensor(0.0),
        "pctcfm_hard_disagreement": total.new_tensor(0.0),
        "pctcfm_hard_transition_mismatch": total.new_tensor(0.0),
        "pctcfm_desired_flip_rate": total.new_tensor(0.0),
        "pctcfm_undesired_flip_rate": total.new_tensor(0.0),
        "spctcfm_projected": total.new_tensor(0.0),
        "spctcfm_fix": total.new_tensor(0.0),
        "spctcfm_retention": total.new_tensor(0.0),
        "spctcfm_minimal": total.new_tensor(0.0),
        "spctcfm_pair": total.new_tensor(0.0),
        "spctcfm_corrected": total.new_tensor(0.0),
        "spctcfm_corrupted": total.new_tensor(0.0),
        "spctcfm_net_useful_flip": total.new_tensor(0.0),
        "spctcfm_flip_precision": total.new_tensor(0.0),
        "spctcfm_flip_recall": total.new_tensor(0.0),
        "spctcfm_transition_corrected": total.new_tensor(0.0),
        "spctcfm_transition_corrupted": total.new_tensor(0.0),
        "spctcfm_net_useful_transition": total.new_tensor(0.0),
    }
    if args.method == "qefm":
        if decoder_bridge is None:
            raise ValueError("qefm requires a frozen Mimi RVQ bridge")
        mean = decoder_bridge["mean"].to(device=endpoint.device, dtype=endpoint.dtype)
        std = decoder_bridge["std"].to(device=endpoint.device, dtype=endpoint.dtype)
        qefm = split_rvq_objective(
            decoder_bridge["mimi"],
            endpoint * std + mean,
            batch["x1"] * std + mean,
            batch["mask"],
            num_quantizers=args.qefm_num_quantizers,
            temperature=args.qefm_temperature,
            margin=args.qefm_margin,
            weighting=args.qefm_codebook_weighting,
        )
        icassp_losses.update(
            {
                "qefm_qce": qefm["qce"],
                "qefm_margin": qefm["margin"],
                "qefm_transition": qefm["transition"],
            }
        )
        total = total + args.lambda_qce * qefm["qce"]
        total = total + args.lambda_margin * qefm["margin"]
        total = total + args.lambda_code_transition * qefm["transition"]
    elif args.method == "btcfm":
        tau_b = (1.0 - tau).clamp(0.05, 0.95)
        x_tau_b = flow_state(x0, batch["x1"], tau_b, sigma_min)
        velocity_b = flowhead(x_tau_b, tau_b, batch["z_t"])
        endpoint_b = flow_endpoint_from_velocity(x_tau_b, tau_b, velocity_b, x0, sigma_min)
        endpoint_cons = consistency_loss(
            endpoint,
            endpoint_b,
            batch["mask"],
            teacher_side=args.btcfm_teacher_side,
            symmetric=args.btcfm_symmetric,
        )
        transition_cons = transition_consistency_loss(endpoint, endpoint_b, batch["mask"], order=1)
        second_cfm = masked_mse(velocity_b, target_velocity, batch["mask"])
        icassp_losses.update(
            {
                "btcfm_endpoint": endpoint_cons,
                "btcfm_transition": transition_cons,
                "btcfm_second_cfm": second_cfm,
            }
        )
        total = total + args.lambda_bt_endpoint * endpoint_cons
        total = total + args.lambda_bt_transition * transition_cons
        total = total + args.lambda_bt_second_cfm * second_cfm
    elif args.method == "eafm":
        if "q0_target" not in batch:
            raise ValueError("eafm q0-event screening requires q0_target")
        events = token_change_mask(batch["q0_target"])
        weights = fixed_event_weights(events, args.event_alpha, args.event_radius_frames)
        event_loss = weighted_endpoint_trajectory_loss(
            endpoint,
            batch["x1"],
            batch["mask"],
            weights,
            curvature_weight=args.curvature_weight,
        )
        icassp_losses["eafm_weighted"] = event_loss
        total = total + args.lambda_event * event_loss
    elif args.method == "ccfm":
        chunk_loss = chunk_boundary_trajectory_loss(
            endpoint,
            batch["x1"],
            batch["mask"],
            chunk_frames=args.chunk_frames,
            radius=args.chunk_boundary_radius,
        )
        icassp_losses["ccfm_boundary"] = chunk_loss
        total = total + args.lambda_chunk * chunk_loss
    elif args.method == "disttcfm":
        if (
            dist_projection is None
            or swd_projection is None
            or (include_common_metrics and common_swd_projection is None)
        ):
            raise ValueError("disttcfm requires fixed descriptor and SWD projections")
        generated_descriptor = pooled_trajectory_descriptor(
            endpoint,
            batch["mask"],
            prefix_last_two=batch["prefix_last_two"],
            vector_projection=dist_projection,
        )
        with torch.no_grad():
            target_descriptor = pooled_trajectory_descriptor(
                batch["x1"],
                batch["mask"],
                prefix_last_two=batch["prefix_last_two"],
                vector_projection=dist_projection,
            )
        dist = distribution_loss(
            generated_descriptor,
            target_descriptor,
            args,
            swd_projection,
            center=dist_center,
            scale=dist_scale,
        )
        if include_common_metrics:
            icassp_losses.update(
                common_distribution_metrics(
                    generated_descriptor,
                    target_descriptor,
                    args,
                    common_swd_projection,
                    center=dist_center,
                    scale=dist_scale,
                )
            )
        flow_dist = total.new_tensor(0.0)
        if args.lambda_dist_flow > 0:
            tau_b = (1.0 - tau).clamp(0.05, 0.95)
            x_tau_b = flow_state(x0, batch["x1"], tau_b, sigma_min)
            velocity_b = flowhead(x_tau_b, tau_b, batch["z_t"])
            endpoint_b = flow_endpoint_from_velocity(x_tau_b, tau_b, velocity_b, x0, sigma_min)
            descriptor_b = pooled_trajectory_descriptor(
                endpoint_b,
                batch["mask"],
                prefix_last_two=batch["prefix_last_two"],
                vector_projection=dist_projection,
            )
            flow_dist = 0.5 * distribution_loss(
                descriptor_b,
                target_descriptor,
                args,
                swd_projection,
                center=dist_center,
                scale=dist_scale,
            )
            flow_dist = flow_dist + 0.5 * distribution_loss(
                generated_descriptor,
                descriptor_b.detach(),
                args,
                swd_projection,
                center=dist_center,
                scale=dist_scale,
            )
        icassp_losses["disttcfm_distribution"] = dist
        icassp_losses["disttcfm_flow_distribution"] = flow_dist
        total = total + args.lambda_dist * dist + args.lambda_dist_flow * flow_dist
    elif args.method == "pctcfm":
        if pc_adapter is None or dist_projection is None:
            raise ValueError("pctcfm requires the frozen Mimi RVQ adapter and descriptor projection")
        temperature = getattr(args, "pc_current_temperature", args.pc_temperature)
        need_probabilities = args.pc_transition_loss != "none"
        projected_result = pc_adapter(
            endpoint,
            temperature=temperature,
            mode=args.pc_projection_mode,
            minimum_temperature=args.pc_min_temperature,
            chunk_size=args.pc_distance_chunk_size,
            return_probabilities=need_probabilities,
        )
        with torch.no_grad():
            target_result = pc_adapter.hard(batch["x1"])
            prefix_result = pc_adapter.hard(batch["prefix_last_two"])
        projected = pc_adapter.normalize(projected_result.projected_btc)
        projected_target = pc_adapter.normalize(target_result.projected_btc)
        projected_prefix = pc_adapter.normalize(prefix_result.projected_btc)
        generated_pooled, generated_local = projected_descriptors(
            projected,
            batch["mask"],
            prefix_last_two=projected_prefix,
            vector_projection=dist_projection,
            local_window_frames=args.dist_local_window_frames,
            local_max_frames=args.dist_local_max_frames,
        )
        with torch.no_grad():
            target_pooled, target_local = projected_descriptors(
                projected_target,
                batch["mask"],
                prefix_last_two=projected_prefix,
                vector_projection=dist_projection,
                local_window_frames=args.dist_local_window_frames,
                local_max_frames=args.dist_local_max_frames,
            )
        projected_loss = total.new_tensor(0.0)
        if args.pc_projected_loss != "none":
            projected_loss = distribution_match(
                torch.cat([generated_pooled, generated_local], dim=-1),
                torch.cat([target_pooled, target_local], dim=-1),
                args.pc_projected_loss,
                center=pc_adapter.descriptor_stats.get("projected_center") if hasattr(pc_adapter, "descriptor_stats") else None,
                scale=pc_adapter.descriptor_stats.get("projected_scale") if hasattr(pc_adapter, "descriptor_stats") else None,
            )
        transition_loss = total.new_tensor(0.0)
        if args.pc_transition_loss != "none":
            soft_changes = code_change_probabilities(projected_result.probabilities)
            target_changes = hard_change_targets(target_result.codes_btk)
            pair_mask = batch["mask"][:, 1:] & batch["mask"][:, :-1]
            soft_descriptor = transition_descriptor(soft_changes, pair_mask)
            with torch.no_grad():
                target_descriptor = transition_descriptor(target_changes, pair_mask)
            transition_loss = distribution_match(
                soft_descriptor, target_descriptor, args.pc_transition_loss,
                center=pc_adapter.descriptor_stats.get("transition_center") if hasattr(pc_adapter, "descriptor_stats") else None,
                scale=pc_adapter.descriptor_stats.get("transition_scale") if hasattr(pc_adapter, "descriptor_stats") else None,
            )
        continuous_loss = total.new_tensor(0.0)
        if args.pc_continuous_loss != "none":
            continuous_descriptor = pooled_trajectory_descriptor(
                endpoint,
                batch["mask"],
                prefix_last_two=batch["prefix_last_two"],
                vector_projection=dist_projection,
            )
            with torch.no_grad():
                continuous_target = pooled_trajectory_descriptor(
                    batch["x1"],
                    batch["mask"],
                    prefix_last_two=batch["prefix_last_two"],
                    vector_projection=dist_projection,
                )
            continuous_loss = distribution_match(
                continuous_descriptor, continuous_target, args.pc_continuous_loss,
                center=dist_center, scale=dist_scale,
            )
        margin_loss = total.new_tensor(0.0)
        if args.lambda_pc_margin > 0 or args.target_pc_margin_grad_ratio > 0:
            margin_terms = split_rvq_objective(
                pc_adapter.mimi,
                pc_adapter.unnormalize(endpoint),
                pc_adapter.unnormalize(batch["x1"]),
                batch["mask"],
                num_quantizers=args.qefm_num_quantizers,
                temperature=float(temperature),
                margin=args.qefm_margin,
                weighting=args.qefm_codebook_weighting,
            )
            margin_loss = margin_terms["margin"]
        hard_disagreement = total.new_tensor(0.0)
        hard_transition_mismatch = total.new_tensor(0.0)
        soft_hard_rmse = total.new_tensor(0.0)
        if include_common_metrics:
            predicted_hard = pc_adapter.hard(endpoint)
            valid_codes = batch["mask"].unsqueeze(-1).expand_as(predicted_hard.codes_btk)
            hard_disagreement = (
                predicted_hard.codes_btk.ne(target_result.codes_btk).float() * valid_codes
            ).sum() / valid_codes.sum().clamp_min(1)
            pair_mask = batch["mask"][:, 1:] & batch["mask"][:, :-1]
            predicted_changes = hard_change_targets(predicted_hard.codes_btk)
            target_changes = hard_change_targets(target_result.codes_btk)
            hard_transition_mismatch = (
                (predicted_changes - target_changes).abs() * pair_mask.unsqueeze(-1)
            ).sum() / (pair_mask.sum() * predicted_changes.shape[-1]).clamp_min(1)
            soft_hard_rmse = (
                projected_result.projected_btc - predicted_hard.projected_btc
            ).float().square().mean().sqrt()
            if pc_teacher_flowhead is not None:
                teacher_velocity = pc_teacher_flowhead(x_tau, tau, batch["z_t"])
                teacher_endpoint = flow_endpoint_from_velocity(
                    x_tau, tau, teacher_velocity, x0, sigma_min
                )
                teacher_hard = pc_adapter.hard(teacher_endpoint)
                teacher_correct = teacher_hard.codes_btk.eq(target_result.codes_btk)
                candidate_correct = predicted_hard.codes_btk.eq(target_result.codes_btk)
                corrected = valid_codes & ~teacher_correct & candidate_correct
                corrupted = valid_codes & teacher_correct & ~candidate_correct
                changed = valid_codes & predicted_hard.codes_btk.ne(teacher_hard.codes_btk)
                denominator = valid_codes.sum().clamp_min(1)
                pair_valid = (batch["mask"][:, 1:] & batch["mask"][:, :-1]).unsqueeze(-1)
                teacher_pair_correct = (
                    teacher_hard.codes_btk[:, :-1].eq(target_result.codes_btk[:, :-1])
                    & teacher_hard.codes_btk[:, 1:].eq(target_result.codes_btk[:, 1:])
                )
                candidate_pair_correct = (
                    predicted_hard.codes_btk[:, :-1].eq(target_result.codes_btk[:, :-1])
                    & predicted_hard.codes_btk[:, 1:].eq(target_result.codes_btk[:, 1:])
                )
                transition_corrected = pair_valid & ~teacher_pair_correct & candidate_pair_correct
                transition_corrupted = pair_valid & teacher_pair_correct & ~candidate_pair_correct
                pair_denominator = pair_valid.expand_as(teacher_pair_correct).sum().clamp_min(1)
                icassp_losses.update({
                    "spctcfm_corrected": corrected.sum() / denominator,
                    "spctcfm_corrupted": corrupted.sum() / denominator,
                    "spctcfm_net_useful_flip": (corrected.sum() - corrupted.sum()) / denominator,
                    "spctcfm_flip_precision": corrected.sum() / changed.sum().clamp_min(1),
                    "spctcfm_flip_recall": corrected.sum() / (valid_codes & ~teacher_correct).sum().clamp_min(1),
                    "spctcfm_transition_corrected": transition_corrected.sum() / pair_denominator,
                    "spctcfm_transition_corrupted": transition_corrupted.sum() / pair_denominator,
                    "spctcfm_net_useful_transition": (
                        transition_corrected.sum() - transition_corrupted.sum()
                    ) / pair_denominator,
                })
        icassp_losses.update({
            "pctcfm_projected": projected_loss,
            "pctcfm_transition_distribution": transition_loss,
            "pctcfm_continuous_distribution": continuous_loss,
            "pctcfm_margin": margin_loss,
            "pctcfm_soft_hard_rmse": soft_hard_rmse,
            "pctcfm_hard_disagreement": hard_disagreement,
            "pctcfm_hard_transition_mismatch": hard_transition_mismatch,
        })
        total = total + args.lambda_pc_projected * projected_loss
        total = total + args.lambda_pc_transition * transition_loss
        total = total + args.lambda_pc_continuous * continuous_loss
        total = total + args.lambda_pc_margin * margin_loss
    elif args.method == "spctcfm":
        if pc_adapter is None or pc_teacher_flowhead is None or dist_projection is None:
            raise ValueError("spctcfm requires frozen Mimi, matched C1 teacher, and descriptors")
        temperature = getattr(args, "pc_current_temperature", args.pc_temperature)
        with torch.no_grad():
            teacher_velocity = pc_teacher_flowhead(x_tau, tau, batch["z_t"])
            teacher_endpoint = flow_endpoint_from_velocity(
                x_tau, tau, teacher_velocity, x0, sigma_min
            )
        selective = selective_projection_and_losses(
            pc_adapter,
            endpoint,
            teacher_endpoint,
            batch["x1"],
            batch["mask"],
            selection_mode=args.spc_selection_mode,
            temperature=temperature,
            projection_mode=args.pc_projection_mode,
            uncertainty_gamma=args.spc_uncertainty_gamma,
            uncertainty_scale=args.spc_uncertainty_scale,
            fix_margin=args.spc_fix_margin,
            keep_margin=args.spc_keep_margin,
            chunk_size=args.pc_distance_chunk_size,
            boundary_shield=args.spc_boundary_shield,
            boundary_frames=args.spc_boundary_frames,
            boundary_keep_margin=args.spc_boundary_keep_margin,
        )
        with torch.no_grad():
            target_result = pc_adapter.hard(batch["x1"])
            teacher_result = pc_adapter.hard(teacher_endpoint)
            prefix_result = pc_adapter.hard(batch["prefix_last_two"])
        projected = pc_adapter.normalize(selective.projection.projected_btc)
        projected_target = pc_adapter.normalize(target_result.projected_btc)
        projected_prefix = pc_adapter.normalize(prefix_result.projected_btc)
        generated_pooled, generated_local = projected_descriptors(
            projected,
            batch["mask"],
            prefix_last_two=projected_prefix,
            vector_projection=dist_projection,
            local_window_frames=args.dist_local_window_frames,
            local_max_frames=args.dist_local_max_frames,
        )
        with torch.no_grad():
            target_pooled, target_local = projected_descriptors(
                projected_target,
                batch["mask"],
                prefix_last_two=projected_prefix,
                vector_projection=dist_projection,
                local_window_frames=args.dist_local_window_frames,
                local_max_frames=args.dist_local_max_frames,
            )
        projected_loss = total.new_tensor(0.0)
        if args.pc_projected_loss != "none":
            projected_loss = distribution_match(
                torch.cat([generated_pooled, generated_local], -1),
                torch.cat([target_pooled, target_local], -1),
                args.pc_projected_loss,
                center=pc_adapter.descriptor_stats.get("projected_center")
                if hasattr(pc_adapter, "descriptor_stats") else None,
                scale=pc_adapter.descriptor_stats.get("projected_scale")
                if hasattr(pc_adapter, "descriptor_stats") else None,
            )
        hard_metrics = {}
        if include_common_metrics:
            candidate_result = pc_adapter.hard(endpoint)
            valid = batch["mask"].unsqueeze(-1).expand_as(candidate_result.codes_btk)
            teacher_correct = teacher_result.codes_btk.eq(target_result.codes_btk)
            candidate_correct = candidate_result.codes_btk.eq(target_result.codes_btk)
            corrected = valid & ~teacher_correct & candidate_correct
            corrupted = valid & teacher_correct & ~candidate_correct
            changed = valid & candidate_result.codes_btk.ne(teacher_result.codes_btk)
            teacher_wrong = valid & ~teacher_correct
            denominator = valid.sum().clamp_min(1)
            pair_valid = (batch["mask"][:, 1:] & batch["mask"][:, :-1]).unsqueeze(-1)
            teacher_pair_correct = (
                teacher_result.codes_btk[:, :-1].eq(target_result.codes_btk[:, :-1])
                & teacher_result.codes_btk[:, 1:].eq(target_result.codes_btk[:, 1:])
            )
            candidate_pair_correct = (
                candidate_result.codes_btk[:, :-1].eq(target_result.codes_btk[:, :-1])
                & candidate_result.codes_btk[:, 1:].eq(target_result.codes_btk[:, 1:])
            )
            transition_corrected = pair_valid & ~teacher_pair_correct & candidate_pair_correct
            transition_corrupted = pair_valid & teacher_pair_correct & ~candidate_pair_correct
            pair_denominator = pair_valid.expand_as(teacher_pair_correct).sum().clamp_min(1)
            hard_metrics = {
                "spctcfm_corrected": corrected.sum() / denominator,
                "spctcfm_corrupted": corrupted.sum() / denominator,
                "spctcfm_net_useful_flip": (corrected.sum() - corrupted.sum()) / denominator,
                "spctcfm_flip_precision": corrected.sum() / changed.sum().clamp_min(1),
                "spctcfm_flip_recall": corrected.sum() / teacher_wrong.sum().clamp_min(1),
                "spctcfm_transition_corrected": transition_corrected.sum() / pair_denominator,
                "spctcfm_transition_corrupted": transition_corrupted.sum() / pair_denominator,
                "spctcfm_net_useful_transition": (
                    transition_corrected.sum() - transition_corrupted.sum()
                ) / pair_denominator,
            }
        icassp_losses.update({
            "spctcfm_projected": projected_loss,
            "spctcfm_fix": selective.fix_loss,
            "spctcfm_retention": selective.retention_loss,
            "spctcfm_minimal": selective.minimal_loss,
            "spctcfm_pair": selective.pair_loss,
            "spctcfm_boundary_retention": selective.boundary_retention_loss,
            **hard_metrics,
        })
        total = total + args.lambda_spc_projected * projected_loss
        total = total + args.lambda_spc_fix * selective.fix_loss
        total = total + args.lambda_spc_retention * selective.retention_loss
        total = total + args.lambda_spc_minimal * selective.minimal_loss
        total = total + args.lambda_spc_pair * selective.pair_loss
        total = total + args.lambda_spc_boundary_retention * selective.boundary_retention_loss
    if (
        include_common_metrics
        and args.method != "disttcfm"
        and dist_projection is not None
        and common_swd_projection is not None
    ):
        generated_descriptor = pooled_trajectory_descriptor(
            endpoint,
            batch["mask"],
            prefix_last_two=batch["prefix_last_two"],
            vector_projection=dist_projection,
        )
        with torch.no_grad():
            target_descriptor = pooled_trajectory_descriptor(
                batch["x1"],
                batch["mask"],
                prefix_last_two=batch["prefix_last_two"],
                vector_projection=dist_projection,
            )
        icassp_losses.update(
            common_distribution_metrics(
                generated_descriptor,
                target_descriptor,
                args,
                common_swd_projection,
                center=dist_center,
                scale=dist_scale,
            )
        )
    if include_common_metrics and dist_projection is not None:
        if local_center is None or local_scale is None:
            raise ValueError("common local-window evaluation requires fixed training statistics")
        generated_local = local_window_descriptor(
            endpoint,
            batch["mask"],
            window_frames=args.dist_local_window_frames,
            max_frames=args.dist_local_max_frames,
        )
        with torch.no_grad():
            target_local = local_window_descriptor(
                batch["x1"],
                batch["mask"],
                window_frames=args.dist_local_window_frames,
                max_frames=args.dist_local_max_frames,
            )
        generated_local = (generated_local.float() - local_center.to(generated_local)) / local_scale.to(
            generated_local
        ).clamp_min(1e-4)
        target_local = (target_local.float() - local_center.to(target_local)) / local_scale.to(
            target_local
        ).clamp_min(1e-4)
        icassp_losses["common_local"] = energy_distance(
            generated_local, target_local, normalized=False
        )
    return total, {
        "total": total,
        "cfm": cfm,
        "drift": drift,
        "endpoint_mse": masked_mse(endpoint, batch["x1"], batch["mask"]),
        **trajectory,
        **decoder_losses,
        **icassp_losses,
    }


@torch.no_grad()
def evaluate(
    flowhead,
    base_flowhead,
    loader,
    args,
    sigma_min,
    device,
    decoder_bridge=None,
    dist_projection=None,
    swd_projection=None,
    common_swd_projection=None,
    dist_center=None,
    dist_scale=None,
    local_center=None,
    local_scale=None,
    pc_adapter=None,
    pc_teacher_flowhead=None,
):
    flowhead.eval()
    totals = {}
    count = 0
    for batch in loader:
        batch = to_device(batch, device)
        _, losses = compute_losses(
            flowhead,
            base_flowhead,
            batch,
            args,
            sigma_min,
            decoder_bridge=decoder_bridge,
            decoder_fraction=1.0,
            dist_projection=dist_projection,
            swd_projection=swd_projection,
            common_swd_projection=common_swd_projection,
            dist_center=dist_center,
            dist_scale=dist_scale,
            local_center=local_center,
            local_scale=local_scale,
            include_common_metrics=True,
            pc_adapter=pc_adapter,
            pc_teacher_flowhead=pc_teacher_flowhead,
        )
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value.item())
        count += 1
    return {name: value / max(count, 1) for name, value in totals.items()}


def calibrate_distribution_weight(
    flowhead,
    base_flowhead,
    dataset,
    args,
    sigma_min,
    device,
    *,
    dist_projection,
    swd_projection,
    dist_center,
    dist_scale,
):
    """Calibrate lambda from the median unweighted auxiliary/CFM gradient ratio."""
    if args.target_dist_grad_ratio <= 0:
        return None
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)
    generator = torch.Generator(device=device).manual_seed(args.flow_seed + 99173)
    rng_state = capture_rng_state()
    ratios = []
    flow_enabled = args.lambda_dist_flow > 0
    trainable = [parameter for parameter in flowhead.parameters() if parameter.requires_grad]
    flowhead.train()
    try:
        for index, batch in enumerate(loader):
            if index >= args.dist_calibration_batches:
                break
            batch = to_device(batch, device)
            _, losses = compute_losses(
                flowhead,
                base_flowhead,
                batch,
                args,
                sigma_min,
                resample_path=True,
                flow_generator=generator,
                dist_projection=dist_projection,
                swd_projection=swd_projection,
                dist_center=dist_center,
                dist_scale=dist_scale,
            )
            auxiliary = losses["disttcfm_distribution"]
            if flow_enabled:
                auxiliary = auxiliary + losses["disttcfm_flow_distribution"]
            auxiliary_gradients = torch.autograd.grad(
                auxiliary, trainable, retain_graph=True, allow_unused=True
            )
            cfm_gradients = torch.autograd.grad(
                losses["cfm"], trainable, allow_unused=True
            )
            auxiliary_norm_sq = losses["cfm"].new_tensor(0.0)
            cfm_norm_sq = losses["cfm"].new_tensor(0.0)
            for auxiliary_gradient, cfm_gradient in zip(auxiliary_gradients, cfm_gradients):
                if auxiliary_gradient is not None:
                    auxiliary_norm_sq += auxiliary_gradient.float().square().sum()
                if cfm_gradient is not None:
                    cfm_norm_sq += cfm_gradient.float().square().sum()
            ratio = auxiliary_norm_sq.sqrt() / cfm_norm_sq.sqrt().clamp_min(1e-12)
            if not torch.isfinite(ratio) or ratio <= 0:
                raise RuntimeError(f"invalid distribution gradient ratio in calibration batch {index}: {ratio}")
            ratios.append(float(ratio.item()))
    finally:
        restore_rng_state(rng_state)
    if len(ratios) < min(args.dist_calibration_batches, len(loader)):
        raise RuntimeError("insufficient gradient calibration batches")
    median_ratio = float(np.median(ratios))
    calibrated_weight = float(args.target_dist_grad_ratio / median_ratio)
    args.lambda_dist = calibrated_weight
    args.lambda_dist_flow = calibrated_weight if flow_enabled else 0.0
    return {
        "batches": len(ratios),
        "raw_gradient_ratios": ratios,
        "median_unweighted_gradient_ratio": median_ratio,
        "target_gradient_ratio": args.target_dist_grad_ratio,
        "calibrated_lambda_dist": args.lambda_dist,
        "calibrated_lambda_dist_flow": args.lambda_dist_flow,
        "flow_conditioned": flow_enabled,
    }


def calibrate_pctcfm_weights(
    flowhead,
    base_flowhead,
    dataset,
    args,
    sigma_min,
    device,
    *,
    dist_projection,
    swd_projection,
    pc_adapter,
    pc_teacher_flowhead=None,
):
    """Calibrate every codec auxiliary independently under one total budget."""
    if args.method == "spctcfm":
        specifications = {
            "projected": ("spctcfm_projected", "target_spc_projected_grad_ratio", "lambda_spc_projected"),
            "fix": ("spctcfm_fix", "target_spc_fix_grad_ratio", "lambda_spc_fix"),
            "retention": ("spctcfm_retention", "target_spc_retention_grad_ratio", "lambda_spc_retention"),
            "minimal": ("spctcfm_minimal", "target_spc_minimal_grad_ratio", "lambda_spc_minimal"),
            "pair": ("spctcfm_pair", "target_spc_pair_grad_ratio", "lambda_spc_pair"),
        }
    else:
        specifications = {
            "projected": ("pctcfm_projected", "target_pc_projected_grad_ratio", "lambda_pc_projected"),
            "transition": ("pctcfm_transition_distribution", "target_pc_transition_grad_ratio", "lambda_pc_transition"),
            "continuous": ("pctcfm_continuous_distribution", "target_pc_continuous_grad_ratio", "lambda_pc_continuous"),
            "margin": ("pctcfm_margin", "target_pc_margin_grad_ratio", "lambda_pc_margin"),
        }
    active = {
        name: values for name, values in specifications.items()
        if float(getattr(args, values[1])) > 0
    }
    if not active:
        return None
    target_total = sum(float(getattr(args, values[1])) for values in active.values())
    limit = 0.08 if args.method == "spctcfm" else 0.10
    if target_total > limit + 1e-7:
        raise ValueError(f"combined {args.method} auxiliary gradient target {target_total:.3f} exceeds {limit:.0%}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)
    generator = torch.Generator(device=device).manual_seed(args.flow_seed + 99173)
    rng_state = capture_rng_state()
    trainable = [parameter for parameter in flowhead.parameters() if parameter.requires_grad]
    diagnostics = {name: {"ratios": [], "cfm_cosines": [], "pointwise_cosines": []} for name in active}

    def norm_and_dot(first, second, reference):
        first_sq = reference.new_tensor(0.0)
        second_sq = reference.new_tensor(0.0)
        dot = reference.new_tensor(0.0)
        for left, right in zip(first, second):
            if left is not None:
                first_sq += left.float().square().sum()
            if right is not None:
                second_sq += right.float().square().sum()
            if left is not None and right is not None:
                dot += (left.float() * right.float()).sum()
        first_norm, second_norm = first_sq.sqrt(), second_sq.sqrt()
        cosine = dot / (first_norm * second_norm).clamp_min(1e-12)
        return first_norm, second_norm, cosine

    flowhead.train()
    try:
        for index, batch in enumerate(loader):
            if index >= args.dist_calibration_batches:
                break
            batch = to_device(batch, device)
            args.pc_current_temperature = args.pc_temperature
            _, losses = compute_losses(
                flowhead, base_flowhead, batch, args, sigma_min,
                resample_path=True, flow_generator=generator,
                dist_projection=dist_projection, swd_projection=swd_projection,
                pc_adapter=pc_adapter,
                pc_teacher_flowhead=pc_teacher_flowhead,
            )
            cfm_gradients = torch.autograd.grad(
                losses["cfm"], trainable, retain_graph=True, allow_unused=True
            )
            pointwise = (
                args.lambda_transition * args.trajectory_scale * losses["transition"]
                + args.lambda_boundary * args.trajectory_scale * losses["boundary"]
            )
            pointwise_gradients = torch.autograd.grad(
                pointwise, trainable, retain_graph=True, allow_unused=True
            )
            for auxiliary_index, (name, (loss_key, _, _)) in enumerate(active.items()):
                gradients = torch.autograd.grad(
                    losses[loss_key], trainable,
                    retain_graph=auxiliary_index < len(active) - 1,
                    allow_unused=True,
                )
                auxiliary_norm, cfm_norm, cfm_cosine = norm_and_dot(
                    gradients, cfm_gradients, losses["cfm"]
                )
                _, pointwise_norm, pointwise_cosine = norm_and_dot(
                    gradients, pointwise_gradients, losses["cfm"]
                )
                ratio = auxiliary_norm / cfm_norm.clamp_min(1e-12)
                if not torch.isfinite(ratio) or ratio <= 0:
                    raise RuntimeError(f"invalid {name} gradient ratio in calibration batch {index}: {ratio}")
                diagnostics[name]["ratios"].append(float(ratio))
                diagnostics[name]["cfm_cosines"].append(float(cfm_cosine))
                diagnostics[name]["pointwise_cosines"].append(
                    float(pointwise_cosine) if pointwise_norm > 0 else 0.0
                )
    finally:
        restore_rng_state(rng_state)
    expected = min(args.dist_calibration_batches, len(loader))
    result = {"batches": expected, "target_total_auxiliary_ratio": target_total, "components": {}}
    for name, (_, target_arg, lambda_arg) in active.items():
        values = diagnostics[name]
        if len(values["ratios"]) != expected:
            raise RuntimeError(f"insufficient {name} calibration batches")
        median_ratio = float(np.median(values["ratios"]))
        target = float(getattr(args, target_arg))
        calibrated = target / median_ratio
        setattr(args, lambda_arg, calibrated)
        result["components"][name] = {
            "raw_gradient_ratios": values["ratios"],
            "median_unweighted_gradient_ratio": median_ratio,
            "target_gradient_ratio": target,
            "calibrated_weight": calibrated,
            "cfm_gradient_cosines": values["cfm_cosines"],
            "pointwise_gradient_cosines": values["pointwise_cosines"],
        }
    return result


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(
    path,
    flowhead,
    optimizer,
    scheduler,
    batch_stream,
    flow_generator,
    args,
    metrics,
    history,
    sampling_trace,
    step,
    inference_only=False,
):
    trainable_state = trainable_state_dict(flowhead)
    flowhead_state = (
        {key: value.detach().cpu() for key, value in flowhead.state_dict().items()}
        if args.parameterization == "full"
        else None
    )
    payload = {
            "step": step,
            "variant": args.method,
            "parameterization": args.parameterization,
            "args": vars(args),
            "trainable_state": trainable_state,
            "lora_state": lora_state_dict(flowhead) if args.parameterization == "adapter" else {},
            "flowhead_state": flowhead_state,
            "metrics": metrics,
            "history": history,
            "sampling_trace": sampling_trace,
            "inference_only": inference_only,
        }
    if not inference_only:
        payload.update(
            {
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "batch_stream_state": batch_stream.state_dict(),
                "flow_generator_state": flow_generator.get_state(),
                "rng_state": capture_rng_state(),
            }
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump_train", required=True)
    parser.add_argument("--dump_valid", required=True)
    parser.add_argument("--ckpt_path", default="checkpoints/flow_slm_1b_extended.bin")
    parser.add_argument("--conf_path", default="conf/1b_extended.yaml")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--method",
        choices=["cfm", "cfm_drift", "tcfm", "q0_tcfm", "decoder_tcfm", "qefm", "btcfm", "eafm", "ccfm", "disttcfm", "pctcfm", "spctcfm"],
        required=True,
    )
    parser.add_argument("--parameterization", choices=["adapter", "full"], default="adapter")
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lambda_transition", type=float, default=0.05)
    parser.add_argument("--lambda_boundary", type=float, default=0.05)
    parser.add_argument("--lambda_drift", type=float, default=0.05)
    parser.add_argument("--trajectory_scale", type=float, default=1.0)
    parser.add_argument("--curvature_weight", type=float, default=0.5)
    parser.add_argument("--direction_weight", type=float, default=0.1)
    parser.add_argument("--boundary_frames", type=int, default=16)
    parser.add_argument("--q0_change_weight", type=float, default=0.25)
    parser.add_argument("--lambda_decoder_feature", type=float, default=0.75)
    parser.add_argument("--decoder_curvature_weight", type=float, default=0.5)
    parser.add_argument("--decoder_batch_fraction", type=float, default=0.25)
    parser.add_argument("--decoder_future_frames", type=int, default=13)
    parser.add_argument("--decoder_num_quantizers", type=int, default=16)
    parser.add_argument("--qefm_num_quantizers", type=int, default=16)
    parser.add_argument("--qefm_temperature", type=float, default=0.1)
    parser.add_argument("--qefm_margin", type=float, default=0.1)
    parser.add_argument(
        "--qefm_codebook_weighting",
        choices=["uniform", "early_heavy", "late_heavy"],
        default="uniform",
    )
    parser.add_argument("--lambda_qce", type=float, default=0.0)
    parser.add_argument("--lambda_margin", type=float, default=0.03)
    parser.add_argument("--lambda_code_transition", type=float, default=0.03)
    parser.add_argument(
        "--btcfm_teacher_side", choices=["lower", "higher", "random"], default="higher"
    )
    parser.add_argument("--btcfm_symmetric", action="store_true")
    parser.add_argument("--lambda_bt_endpoint", type=float, default=0.03)
    parser.add_argument("--lambda_bt_transition", type=float, default=0.01)
    parser.add_argument("--lambda_bt_second_cfm", type=float, default=1.0)
    parser.add_argument("--event_alpha", type=float, default=2.0)
    parser.add_argument("--event_radius_frames", type=int, default=1)
    parser.add_argument("--lambda_event", type=float, default=0.03)
    parser.add_argument("--chunk_frames", type=int, default=13)
    parser.add_argument("--chunk_boundary_radius", type=int, default=1)
    parser.add_argument("--lambda_chunk", type=float, default=0.03)
    parser.add_argument(
        "--dist_loss",
        choices=["meanvar", "covariance", "energy", "swd"],
        default="energy",
    )
    parser.add_argument("--dist_descriptor_dim", type=int, default=16)
    parser.add_argument("--dist_projection_seed", type=int, default=1729)
    parser.add_argument("--dist_swd_projections", type=int, default=32)
    parser.add_argument("--dist_eval_projection_seed", type=int, default=11729)
    parser.add_argument("--dist_eval_swd_projections", type=int, default=256)
    parser.add_argument("--dist_local_window_frames", type=int, default=6)
    parser.add_argument("--dist_local_max_frames", type=int, default=62)
    parser.add_argument("--dist_swd_p", type=int, choices=[1, 2], default=1)
    parser.add_argument("--dist_normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dist_shrinkage", type=float, default=1e-4)
    parser.add_argument("--lambda_dist", type=float, default=0.01)
    parser.add_argument("--lambda_dist_flow", type=float, default=0.0)
    parser.add_argument("--dist_stats_path", default=None)
    parser.add_argument("--target_dist_grad_ratio", type=float, default=0.0)
    parser.add_argument("--dist_calibration_batches", type=int, default=12)
    parser.add_argument("--enable_common_dist_eval", action="store_true")
    parser.add_argument("--pc_projection_mode", choices=["soft", "straight_through"], default="straight_through")
    parser.add_argument("--pc_temperature", type=float, default=0.1)
    parser.add_argument("--pc_temperature_end", type=float, default=None)
    parser.add_argument("--pc_temperature_anneal", choices=["linear", "cosine", "exponential"], default="cosine")
    parser.add_argument("--pc_min_temperature", type=float, default=0.03)
    parser.add_argument("--pc_distance_chunk_size", type=int, default=2048)
    parser.add_argument("--pc_stats_path", default=None)
    parser.add_argument("--pc_projected_loss", choices=["none", "meanvar", "energy"], default="meanvar")
    parser.add_argument("--pc_transition_loss", choices=["none", "meanvar", "energy"], default="none")
    parser.add_argument("--pc_continuous_loss", choices=["none", "meanvar", "energy"], default="none")
    parser.add_argument("--lambda_pc_projected", type=float, default=0.0)
    parser.add_argument("--lambda_pc_transition", type=float, default=0.0)
    parser.add_argument("--lambda_pc_continuous", type=float, default=0.0)
    parser.add_argument("--lambda_pc_margin", type=float, default=0.0)
    parser.add_argument("--target_pc_projected_grad_ratio", type=float, default=0.0)
    parser.add_argument("--target_pc_transition_grad_ratio", type=float, default=0.0)
    parser.add_argument("--target_pc_continuous_grad_ratio", type=float, default=0.0)
    parser.add_argument("--target_pc_margin_grad_ratio", type=float, default=0.0)
    parser.add_argument("--pc_teacher_checkpoint", default=None)
    parser.add_argument(
        "--spc_selection_mode", choices=["incorrect", "low_margin", "combined"],
        default="combined",
    )
    parser.add_argument("--spc_uncertainty_gamma", type=float, default=0.05)
    parser.add_argument("--spc_uncertainty_scale", type=float, default=0.02)
    parser.add_argument("--spc_fix_margin", type=float, default=0.05)
    parser.add_argument("--spc_keep_margin", type=float, default=0.05)
    parser.add_argument("--spc_boundary_shield", action="store_true")
    parser.add_argument("--spc_boundary_frames", type=int, default=1)
    parser.add_argument("--spc_boundary_keep_margin", type=float, default=0.05)
    parser.add_argument("--lambda_spc_projected", type=float, default=0.0)
    parser.add_argument("--lambda_spc_fix", type=float, default=0.0)
    parser.add_argument("--lambda_spc_retention", type=float, default=0.0)
    parser.add_argument("--lambda_spc_minimal", type=float, default=0.0)
    parser.add_argument("--lambda_spc_pair", type=float, default=0.0)
    parser.add_argument("--lambda_spc_boundary_retention", type=float, default=0.0)
    parser.add_argument("--target_spc_projected_grad_ratio", type=float, default=0.0)
    parser.add_argument("--target_spc_fix_grad_ratio", type=float, default=0.0)
    parser.add_argument("--target_spc_retention_grad_ratio", type=float, default=0.0)
    parser.add_argument("--target_spc_minimal_grad_ratio", type=float, default=0.0)
    parser.add_argument("--target_spc_pair_grad_ratio", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--overfit-eval", action="store_true")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=None)
    parser.add_argument("--flow_seed", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--keep-step-checkpoints", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    pc_target_args = (
        args.target_pc_projected_grad_ratio,
        args.target_pc_transition_grad_ratio,
        args.target_pc_continuous_grad_ratio,
        args.target_pc_margin_grad_ratio,
    )
    spc_target_args = (
        args.target_spc_projected_grad_ratio,
        args.target_spc_fix_grad_ratio,
        args.target_spc_retention_grad_ratio,
        args.target_spc_minimal_grad_ratio,
        args.target_spc_pair_grad_ratio,
    )
    if args.method == "pctcfm":
        if args.pc_projected_loss == args.pc_transition_loss == args.pc_continuous_loss == "none" and args.lambda_pc_margin <= 0 and args.target_pc_margin_grad_ratio <= 0:
            raise ValueError("pctcfm requires at least one projected, transition, continuous, or margin objective")
        if args.target_pc_projected_grad_ratio > 0 and args.pc_projected_loss == "none":
            raise ValueError("projected gradient calibration requires --pc_projected_loss")
        if args.target_pc_transition_grad_ratio > 0 and args.pc_transition_loss == "none":
            raise ValueError("transition gradient calibration requires --pc_transition_loss")
        if args.target_pc_continuous_grad_ratio > 0 and args.pc_continuous_loss == "none":
            raise ValueError("continuous gradient calibration requires --pc_continuous_loss")
        if sum(pc_target_args) > 0.1000001:
            raise ValueError("combined PC-TCFM target auxiliary gradient ratio may not exceed 0.10")
    elif any(value > 0 for value in pc_target_args):
        raise ValueError("PC-TCFM gradient targets require --method pctcfm")
    if args.method == "spctcfm":
        if not args.pc_teacher_checkpoint:
            raise ValueError("spctcfm requires --pc_teacher_checkpoint from matched C1")
        if not any(value > 0 for value in (*spc_target_args, args.lambda_spc_projected,
                                           args.lambda_spc_fix, args.lambda_spc_retention,
                                           args.lambda_spc_minimal, args.lambda_spc_pair,
                                           args.lambda_spc_boundary_retention)):
            raise ValueError("spctcfm requires at least one selective auxiliary")
        if args.target_spc_projected_grad_ratio > 0 and args.pc_projected_loss == "none":
            raise ValueError("SPC projected calibration requires --pc_projected_loss")
        if sum(spc_target_args) > 0.0800001:
            raise ValueError("combined SPC-TCFM target auxiliary gradient ratio may not exceed 0.08")
    elif any(value > 0 for value in spc_target_args):
        raise ValueError("SPC-TCFM gradient targets require --method spctcfm")

    args.data_seed = args.seed + 100 if args.data_seed is None else args.data_seed
    args.flow_seed = args.seed + 200 if args.flow_seed is None else args.flow_seed

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_flowhead, conf = load_flowhead(args.ckpt_path, args.conf_path, device)
    base_flowhead.eval()
    for parameter in base_flowhead.parameters():
        parameter.requires_grad = False
    flowhead = copy.deepcopy(base_flowhead)
    replaced = configure_flowhead_trainable(
        flowhead,
        args.parameterization,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    print(
        f"parameterization={args.parameterization} LoRA layers={len(replaced)} "
        f"trainable={sum(parameter.numel() for parameter in flowhead.parameters() if parameter.requires_grad):,}",
        flush=True,
    )

    decoder_bridge = None
    if args.method in {"decoder_tcfm", "qefm", "pctcfm", "spctcfm"}:
        requested_quantizers = (
            args.decoder_num_quantizers if args.method == "decoder_tcfm" else args.qefm_num_quantizers
        )
        if requested_quantizers != 16:
            raise ValueError("matched decoded-aware training must use 16 Mimi codebooks")
        mimi = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
        for parameter in mimi.parameters():
            parameter.requires_grad = False
        decoder_bridge = {
            "mimi": mimi,
            "mean": torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_mean.npy")).float().view(1, 1, -1),
            "std": torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_std.npy")).float().view(1, 1, -1),
        }
    pc_adapter = None
    if args.method in {"pctcfm", "spctcfm"}:
        pc_adapter = MimiRVQAdapter(
            decoder_bridge["mimi"], decoder_bridge["mean"], decoder_bridge["std"],
            num_quantizers=args.qefm_num_quantizers,
        ).to(device)
        if args.pc_stats_path:
            pc_stats = torch.load(args.pc_stats_path, map_location="cpu", weights_only=False)
            if int(pc_stats.get("num_quantizers", -1)) != args.qefm_num_quantizers:
                raise ValueError("PC descriptor statistics use a different quantizer count")
            if int(pc_stats.get("projection_seed", -1)) != args.dist_projection_seed:
                raise ValueError("PC descriptor statistics use a different projection seed")
            pc_adapter.descriptor_stats = {
                key: pc_stats[key].to(device)
                for key in ("projected_center", "projected_scale", "transition_center", "transition_scale")
            }
    pc_teacher_flowhead = None
    if args.pc_teacher_checkpoint and args.method in {"pctcfm", "spctcfm"}:
        teacher_payload = torch.load(
            args.pc_teacher_checkpoint, map_location="cpu", weights_only=False
        )
        pc_teacher_flowhead = copy.deepcopy(base_flowhead)
        load_flowhead_adaptation(pc_teacher_flowhead, teacher_payload)
        pc_teacher_flowhead.to(device).float().eval()
        for parameter in pc_teacher_flowhead.parameters():
            parameter.requires_grad = False

    train_data = TCFMDumpDataset(args.dump_train)
    valid_data = TCFMDumpDataset(args.dump_valid)
    if args.method in {"q0_tcfm", "eafm"} and not train_data.meta.get("has_q0_tokens", False):
        raise ValueError(f"{args.method} requires a token-aware dump")
    dist_projection = None
    swd_projection = None
    common_swd_projection = None
    dist_center = None
    dist_scale = None
    local_center = None
    local_scale = None
    if args.method in {"disttcfm", "pctcfm", "spctcfm"} or args.enable_common_dist_eval:
        if args.batch_size < 2 or len(train_data) % args.batch_size == 1 or len(valid_data) % args.batch_size == 1:
            raise ValueError("distribution evaluation requires every train and validation minibatch to contain at least two examples")
        dist_projection = deterministic_projection(
            512,
            args.dist_descriptor_dim,
            args.dist_projection_seed,
            device=device,
        )
        descriptor_dim = 26 + 4 * args.dist_descriptor_dim
        swd_projection = deterministic_directions(
            descriptor_dim,
            args.dist_swd_projections,
            args.dist_projection_seed + 1,
            device=device,
        )
        common_swd_projection = deterministic_directions(
            descriptor_dim,
            args.dist_eval_swd_projections,
            args.dist_eval_projection_seed,
            device=device,
        )
        if args.dist_stats_path:
            stats = torch.load(args.dist_stats_path, map_location="cpu", weights_only=False)
            if int(stats["descriptor_dim"]) != args.dist_descriptor_dim:
                raise ValueError("descriptor statistics dimension does not match training configuration")
            if int(stats["projection_seed"]) != args.dist_projection_seed:
                raise ValueError("descriptor statistics projection seed does not match training configuration")
            if int(stats["descriptor_width"]) != descriptor_dim:
                raise ValueError("descriptor statistics width does not match descriptor contract")
            dist_center = stats["center"].to(device)
            dist_scale = stats["scale"].to(device)
            if int(stats.get("local_window_frames", -1)) != args.dist_local_window_frames:
                raise ValueError("local-window statistics do not match evaluation configuration")
            if int(stats.get("local_max_frames", -1)) != args.dist_local_max_frames:
                raise ValueError("local-window maximum length does not match evaluation configuration")
            expected_local_width = 6 * (
                (args.dist_local_max_frames - 2) // args.dist_local_window_frames + 1
            )
            if int(stats.get("local_descriptor_width", -1)) != expected_local_width:
                raise ValueError("local-window statistics width does not match descriptor contract")
            local_center = stats["local_center"].to(device)
            local_scale = stats["local_scale"].to(device)
    if args.method == "pctcfm" and args.steps >= 1000 and not args.pc_stats_path:
        raise ValueError("Stage-3 PC-TCFM requires fixed training-derived --pc_stats_path")
    if args.method == "pctcfm" and args.pc_continuous_loss != "none" and not args.dist_stats_path:
        raise ValueError("joint continuous PC-TCFM requires fixed --dist_stats_path")
    if args.method == "spctcfm" and not args.pc_stats_path:
        raise ValueError("SPC-TCFM requires fixed training-derived --pc_stats_path")
    if args.target_dist_grad_ratio > 0:
        if args.method != "disttcfm":
            raise ValueError("gradient-ratio calibration is only valid for disttcfm")
        if not args.dist_stats_path:
            raise ValueError("calibrated DistTCFM requires fixed --dist_stats_path")
    batch_stream = MatchedBatchStream(train_data, args.batch_size, args.data_seed)
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)
    train_eval_loader = (
        DataLoader(train_data, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)
        if args.overfit_eval
        else None
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in flowhead.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    sigma_min = float(conf.optimizer.sigma_min)
    args.t_dist = str(conf.optimizer.t_dist)
    history = []
    sampling_trace = []
    best_total = float("inf")
    best_cfm = float("inf")
    best_pointwise = float("inf")
    best_distribution = float("inf")
    best_continuous = float("inf")
    best_projected = float("inf")
    best_hard_rvq = float("inf")
    best_common_score = float("inf")
    step = 0
    flow_generator = torch.Generator(device=device)
    flow_generator.manual_seed(args.flow_seed)
    calibration = None
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        if payload.get("inference_only", False):
            raise ValueError("resume requires last.pt; best_valid_total.pt is inference-only")
        resume_parameterization = payload.get(
            "parameterization", payload.get("args", {}).get("parameterization", "adapter")
        )
        if resume_parameterization != args.parameterization:
            raise ValueError(
                f"resume checkpoint parameterization={resume_parameterization} does not match "
                f"requested {args.parameterization}"
            )
        resume_state = payload.get("flowhead_state") or payload.get("trainable_state")
        if resume_state is None:
            resume_state = payload["lora_state"]
        flowhead.load_state_dict(resume_state, strict=False)
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        batch_stream.load_state_dict(payload["batch_stream_state"])
        flow_generator.set_state(payload["flow_generator_state"])
        restore_rng_state(payload["rng_state"])
        step = int(payload["step"])
        history = list(payload.get("history", []))
        sampling_trace = list(payload.get("sampling_trace", []))
        if history:
            best_total = min(row["valid_total"] for row in history)
            best_cfm = min(row["valid_cfm"] for row in history)
            best_pointwise = min(row["valid_transition"] + row["valid_boundary"] for row in history)
            best_distribution = min(
                row.get("valid_common_energy", 0.0)
                + row.get("valid_common_variance", 0.0)
                + row.get("valid_common_boundary", 0.0)
                for row in history
            )
        saved_args = payload.get("args", {})
        args.lambda_dist = float(saved_args.get("lambda_dist", args.lambda_dist))
        args.lambda_dist_flow = float(saved_args.get("lambda_dist_flow", args.lambda_dist_flow))
        for name in ("lambda_pc_projected", "lambda_pc_transition", "lambda_pc_continuous", "lambda_pc_margin"):
            setattr(args, name, float(saved_args.get(name, getattr(args, name))))
        for name in ("lambda_spc_projected", "lambda_spc_fix", "lambda_spc_retention",
                     "lambda_spc_minimal", "lambda_spc_pair"):
            setattr(args, name, float(saved_args.get(name, getattr(args, name))))
        calibration_path = output_dir / "gradient_calibration.json"
        if calibration_path.is_file():
            calibration = json.loads(calibration_path.read_text())
    elif args.target_dist_grad_ratio > 0:
        calibration = calibrate_distribution_weight(
            flowhead,
            base_flowhead,
            train_data,
            args,
            sigma_min,
            device,
            dist_projection=dist_projection,
            swd_projection=swd_projection,
            dist_center=dist_center,
            dist_scale=dist_scale,
        )
        save_json(output_dir / "gradient_calibration.json", calibration)
    elif args.method == "pctcfm" and any(value > 0 for value in pc_target_args):
        calibration = calibrate_pctcfm_weights(
            flowhead, base_flowhead, train_data, args, sigma_min, device,
            dist_projection=dist_projection, swd_projection=swd_projection,
            pc_adapter=pc_adapter,
        )
        save_json(output_dir / "gradient_calibration.json", calibration)
    elif args.method == "spctcfm" and any(value > 0 for value in spc_target_args):
        calibration = calibrate_pctcfm_weights(
            flowhead, base_flowhead, train_data, args, sigma_min, device,
            dist_projection=dist_projection, swd_projection=swd_projection,
            pc_adapter=pc_adapter, pc_teacher_flowhead=pc_teacher_flowhead,
        )
        save_json(output_dir / "gradient_calibration.json", calibration)

    metadata = {
        "args": vars(args),
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "train_records": len(train_data),
        "valid_records": len(valid_data),
        "train_meta": train_data.meta,
        "valid_meta": valid_data.meta,
        "trainable_parameters": sum(parameter.numel() for parameter in flowhead.parameters() if parameter.requires_grad),
        "total_parameters": sum(parameter.numel() for parameter in flowhead.parameters()),
        "parameterization": args.parameterization,
        "lora_layers": replaced,
        "mimi_frozen": (
            all(not parameter.requires_grad for parameter in decoder_bridge["mimi"].parameters())
            if decoder_bridge is not None
            else None
        ),
        "distribution_gradient_calibration": calibration,
    }
    save_json(output_dir / "training_metadata.json", metadata)

    while step < args.steps:
        batch = batch_stream.next()
        step += 1
        flowhead.train()
        if args.method in {"pctcfm", "spctcfm"}:
            end_temperature = args.pc_temperature if args.pc_temperature_end is None else args.pc_temperature_end
            args.pc_current_temperature = annealed_temperature(
                args.pc_temperature, end_temperature, step, args.steps, args.pc_temperature_anneal
            )
        batch = to_device(batch, device)
        batch_digest = hashlib.sha256("|".join(batch["utt_id"]).encode()).hexdigest()
        flow_state_digest = tensor_fingerprint(flow_generator.get_state())
        dropout_rng_state = (
            torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
        )
        dropout_state_digest = tensor_fingerprint(dropout_rng_state)
        total, losses = compute_losses(
            flowhead,
            base_flowhead,
            batch,
            args,
            sigma_min,
            resample_path=True,
            flow_generator=flow_generator,
            decoder_bridge=decoder_bridge,
            dist_projection=dist_projection,
            swd_projection=swd_projection,
            common_swd_projection=common_swd_projection,
            dist_center=dist_center,
            dist_scale=dist_scale,
            local_center=local_center,
            local_scale=local_scale,
            pc_adapter=pc_adapter,
            pc_teacher_flowhead=pc_teacher_flowhead,
        )
        sampling_trace.append(
            {
                "step": step,
                "batch": batch_digest,
                "flow_rng_before": flow_state_digest,
                "dropout_rng_before": dropout_state_digest,
            }
        )
        optimizer.zero_grad(set_to_none=True)
        gradient_diagnostics = {}
        trainable = [parameter for parameter in flowhead.parameters() if parameter.requires_grad]
        if args.method in {"decoder_tcfm", "disttcfm", "pctcfm", "spctcfm"} and (step % args.eval_every == 0 or step == args.steps):
            if args.method == "decoder_tcfm":
                auxiliary_name = "decoder"
                auxiliary_term = args.lambda_decoder_feature * losses["decoder_feature_total"]
            elif args.method == "disttcfm":
                auxiliary_name = "distribution"
                auxiliary_term = (
                    args.lambda_dist * losses["disttcfm_distribution"]
                    + args.lambda_dist_flow * losses["disttcfm_flow_distribution"]
                )
            elif args.method == "pctcfm":
                auxiliary_name = "pctcfm"
                auxiliary_term = (
                    args.lambda_pc_projected * losses["pctcfm_projected"]
                    + args.lambda_pc_transition * losses["pctcfm_transition_distribution"]
                    + args.lambda_pc_continuous * losses["pctcfm_continuous_distribution"]
                    + args.lambda_pc_margin * losses["pctcfm_margin"]
                )
            else:
                auxiliary_name = "spctcfm"
                auxiliary_term = (
                    args.lambda_spc_projected * losses["spctcfm_projected"]
                    + args.lambda_spc_fix * losses["spctcfm_fix"]
                    + args.lambda_spc_retention * losses["spctcfm_retention"]
                    + args.lambda_spc_minimal * losses["spctcfm_minimal"]
                    + args.lambda_spc_pair * losses["spctcfm_pair"]
                )
            auxiliary_gradients = torch.autograd.grad(
                auxiliary_term,
                trainable,
                retain_graph=True,
                allow_unused=True,
            )
            cfm_gradients = torch.autograd.grad(
                losses["cfm"], trainable, retain_graph=True, allow_unused=True
            )
            auxiliary_norm_sq = total.new_tensor(0.0)
            cfm_norm_sq = total.new_tensor(0.0)
            gradient_dot = total.new_tensor(0.0)
            for auxiliary_gradient, cfm_gradient in zip(auxiliary_gradients, cfm_gradients):
                if auxiliary_gradient is not None:
                    auxiliary_norm_sq = auxiliary_norm_sq + auxiliary_gradient.float().square().sum()
                if cfm_gradient is not None:
                    cfm_norm_sq = cfm_norm_sq + cfm_gradient.float().square().sum()
                if auxiliary_gradient is not None and cfm_gradient is not None:
                    gradient_dot = gradient_dot + (auxiliary_gradient.float() * cfm_gradient.float()).sum()
            auxiliary_norm = auxiliary_norm_sq.sqrt()
            cfm_norm = cfm_norm_sq.sqrt()
            gradient_diagnostics = {
                f"train_{auxiliary_name}_grad_norm": float(auxiliary_norm.item()),
                "train_cfm_grad_norm": float(cfm_norm.item()),
                f"train_{auxiliary_name}_to_cfm_grad_ratio": float(
                    (auxiliary_norm / cfm_norm.clamp_min(1e-12)).item()
                ),
                f"train_{auxiliary_name}_cfm_grad_cosine": float(
                    (gradient_dot / (auxiliary_norm * cfm_norm).clamp_min(1e-12)).item()
                ),
            }
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in flowhead.parameters() if parameter.requires_grad], 1.0
        )
        optimizer.step()
        scheduler.step()
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(
                flowhead,
                base_flowhead,
                valid_loader,
                args,
                sigma_min,
                device,
                decoder_bridge=decoder_bridge,
                dist_projection=dist_projection,
                swd_projection=swd_projection,
                common_swd_projection=common_swd_projection,
                dist_center=dist_center,
                dist_scale=dist_scale,
                local_center=local_center,
                local_scale=local_scale,
                pc_adapter=pc_adapter,
                pc_teacher_flowhead=pc_teacher_flowhead,
            )
            overfit_metrics = (
                evaluate(
                    flowhead,
                    base_flowhead,
                    train_eval_loader,
                    args,
                    sigma_min,
                    device,
                    decoder_bridge=decoder_bridge,
                    dist_projection=dist_projection,
                    swd_projection=swd_projection,
                    common_swd_projection=common_swd_projection,
                    dist_center=dist_center,
                    dist_scale=dist_scale,
                    local_center=local_center,
                    local_scale=local_scale,
                    pc_adapter=pc_adapter,
                    pc_teacher_flowhead=pc_teacher_flowhead,
                )
                if train_eval_loader is not None
                else {}
            )
            row = {
                "step": step,
                "train_total": float(total.item()),
                "lr": scheduler.get_last_lr()[0],
                **{f"valid_{key}": value for key, value in metrics.items()},
                **{f"overfit_{key}": value for key, value in overfit_metrics.items()},
                **gradient_diagnostics,
            }
            history.append(row)
            print(row, flush=True)
            save_json(
                output_dir / "summary.json",
                {"method": args.method, "args": vars(args), "history": history, "sampling_trace": sampling_trace},
            )
            checkpoint_args = (
                flowhead,
                optimizer,
                scheduler,
                batch_stream,
                flow_generator,
                args,
                metrics,
                history,
                sampling_trace,
                step,
            )
            if args.keep_step_checkpoints:
                save_checkpoint(output_dir / f"step_{step:06d}.pt", *checkpoint_args)
            save_checkpoint(output_dir / "last.pt", *checkpoint_args)
            if metrics["total"] < best_total:
                best_total = metrics["total"]
                save_checkpoint(
                    output_dir / "best_valid_total.pt", *checkpoint_args, inference_only=True
                )
            if metrics["cfm"] < best_cfm:
                best_cfm = metrics["cfm"]
                save_checkpoint(
                    output_dir / "best_valid_cfm.pt", *checkpoint_args, inference_only=True
                )
            pointwise_score = metrics["transition"] + metrics["boundary"]
            if pointwise_score < best_pointwise:
                best_pointwise = pointwise_score
                save_checkpoint(
                    output_dir / "best_valid_pointwise.pt", *checkpoint_args, inference_only=True
                )
            distribution_score = (
                metrics.get("common_energy", 0.0)
                + metrics.get("common_variance", 0.0)
                + metrics.get("common_boundary", 0.0)
            )
            if distribution_score < best_distribution:
                best_distribution = distribution_score
                save_checkpoint(
                    output_dir / "best_valid_distribution.pt", *checkpoint_args, inference_only=True
                )
            if args.method in {"pctcfm", "spctcfm"}:
                continuous_score = (
                    metrics["endpoint_mse"] + metrics["transition"] + metrics["curvature"]
                    + metrics["boundary"]
                )
                projected_score = metrics[
                    "pctcfm_projected" if args.method == "pctcfm" else "spctcfm_projected"
                ]
                hard_score = (
                    metrics["pctcfm_hard_disagreement"]
                    + metrics["pctcfm_hard_transition_mismatch"]
                    if args.method == "pctcfm" and not args.pc_teacher_checkpoint
                    else -metrics["spctcfm_net_useful_flip"]
                    - metrics["spctcfm_net_useful_transition"]
                )
                common_score = hard_score + projected_score
                if continuous_score < best_continuous:
                    best_continuous = continuous_score
                    save_checkpoint(output_dir / "best_valid_continuous.pt", *checkpoint_args, inference_only=True)
                if projected_score < best_projected:
                    best_projected = projected_score
                    save_checkpoint(output_dir / "best_valid_projected.pt", *checkpoint_args, inference_only=True)
                if hard_score < best_hard_rvq:
                    best_hard_rvq = hard_score
                    save_checkpoint(output_dir / "best_valid_hard_rvq.pt", *checkpoint_args, inference_only=True)
                if common_score < best_common_score:
                    best_common_score = common_score
                    save_checkpoint(output_dir / "best_valid_common_score.pt", *checkpoint_args, inference_only=True)


if __name__ == "__main__":
    main()
