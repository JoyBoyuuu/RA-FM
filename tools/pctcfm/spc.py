"""Selective and minimal target-consistent codec correction for SPC-TCFM."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tools.pctcfm.rvq import (
    MimiRVQAdapter,
    ProjectionResult,
    _HardForwardSoftBackward,
    _soft_code,
    resolve_temperatures,
)


@dataclass
class Selection:
    fix_btk: torch.Tensor
    uncertain_btk: torch.Tensor
    correction_btk: torch.Tensor
    keep_btk: torch.Tensor
    teacher_codes_btk: torch.Tensor
    target_codes_btk: torch.Tensor
    teacher_margin_btk: torch.Tensor


@dataclass
class SelectiveResult:
    projection: ProjectionResult
    selection: Selection
    fix_loss: torch.Tensor
    retention_loss: torch.Tensor
    minimal_loss: torch.Tensor
    pair_loss: torch.Tensor
    boundary_retention_loss: torch.Tensor


def squared_distances(frames: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    return (
        frames.float().square().sum(-1, keepdim=True)
        + codebook.float().square().sum(-1).unsqueeze(0)
        - 2.0 * frames.float() @ codebook.float().T
    ).clamp_min(0.0)


def target_margin(distance_sq: torch.Tensor, target_codes: torch.Tensor) -> torch.Tensor:
    # Exact codebook hits legitimately have squared distance zero.  A raw
    # sqrt has an infinite derivative there and poisoned long S2/S2BS runs
    # even though its forward value was finite.  The 1e-12 floor changes a
    # zero distance by only 1e-6 while keeping the backward path finite.
    target = distance_sq.gather(1, target_codes[:, None]).squeeze(1).clamp_min(1e-12).sqrt()
    wrong = distance_sq.clone()
    wrong.scatter_(1, target_codes[:, None], torch.inf)
    wrong_distance = wrong.min(1).values.clamp_min(1e-12).sqrt()
    return wrong_distance - target


def _branches(adapter: MimiRVQAdapter):
    quantizer = adapter.mimi.quantizer
    yield quantizer.semantic_residual_vector_quantizer, adapter.semantic_quantizers, 0
    acoustic = adapter.num_quantizers - adapter.semantic_quantizers
    if acoustic:
        yield quantizer.acoustic_residual_vector_quantizer, acoustic, adapter.semantic_quantizers


@torch.no_grad()
def build_selection(
    adapter: MimiRVQAdapter,
    teacher_btc: torch.Tensor,
    target_btc: torch.Tensor,
    *,
    mode: str,
    uncertainty_gamma: float,
    uncertainty_scale: float,
) -> Selection:
    if mode not in {"incorrect", "low_margin", "combined"}:
        raise ValueError(f"unsupported selective mode: {mode}")
    if uncertainty_scale <= 0:
        raise ValueError("uncertainty_scale must be positive")
    teacher_raw = adapter.unnormalize(teacher_btc).transpose(1, 2)
    target_raw = adapter.unnormalize(target_btc).transpose(1, 2)
    teacher_codes, target_codes, margins = [], [], []
    for rvq, count, _ in _branches(adapter):
        teacher = rvq.input_proj(teacher_raw) if rvq.input_proj is not None else teacher_raw
        target = rvq.input_proj(target_raw) if rvq.input_proj is not None else target_raw
        teacher, target = teacher.float(), target.float()
        for layer in rvq.layers[:count]:
            teacher_code = layer.encode(teacher)
            target_code = layer.encode(target)
            frames = teacher.transpose(1, 2).reshape(-1, teacher.shape[1])
            # Confidence belongs to the frozen C1 decision itself.  A target-code
            # margin would be negative by construction on every C1 error and would
            # collapse ``low_margin`` into another incorrect-only mask.
            teacher_flat = teacher_code.reshape(-1)
            margin = target_margin(squared_distances(frames, layer.codebook.embed), teacher_flat)
            margin = margin.view_as(target_code)
            teacher_codes.append(teacher_code)
            target_codes.append(target_code)
            margins.append(margin)
            teacher = teacher - layer.decode(teacher_code)
            target = target - layer.decode(target_code)
    teacher_btk = torch.stack(teacher_codes, -1)
    target_btk = torch.stack(target_codes, -1)
    margin_btk = torch.stack(margins, -1)
    fix = teacher_btk.ne(target_btk).float()
    uncertain = torch.sigmoid((float(uncertainty_gamma) - margin_btk) / float(uncertainty_scale))
    correction = fix if mode == "incorrect" else uncertain if mode == "low_margin" else torch.maximum(fix, uncertain)
    return Selection(
        fix_btk=fix,
        uncertain_btk=uncertain,
        correction_btk=correction,
        keep_btk=teacher_btk.eq(target_btk).float(),
        teacher_codes_btk=teacher_btk,
        target_codes_btk=target_btk,
        teacher_margin_btk=margin_btk,
    )


def _masked_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    weight = weight.to(value)
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def selective_projection_and_losses(
    adapter: MimiRVQAdapter,
    predicted_btc: torch.Tensor,
    teacher_btc: torch.Tensor,
    target_btc: torch.Tensor,
    mask_bt: torch.Tensor,
    *,
    selection_mode: str,
    temperature: float | list[float] | torch.Tensor,
    projection_mode: str = "straight_through",
    uncertainty_gamma: float = 0.05,
    uncertainty_scale: float = 0.02,
    fix_margin: float = 0.05,
    keep_margin: float = 0.05,
    chunk_size: int = 2048,
    boundary_shield: bool = False,
    boundary_frames: int = 1,
    boundary_keep_margin: float = 0.05,
) -> SelectiveResult:
    if boundary_frames < 1:
        raise ValueError("boundary_frames must be positive")
    selection = build_selection(
        adapter, teacher_btc, target_btc, mode=selection_mode,
        uncertainty_gamma=uncertainty_gamma, uncertainty_scale=uncertainty_scale,
    )
    if boundary_shield:
        correction = selection.correction_btk.clone()
        stop = min(boundary_frames, correction.shape[1])
        correction[:, :stop] = selection.fix_btk[:, :stop]
        selection.correction_btk = correction
    temperatures = resolve_temperatures(
        temperature, adapter.num_quantizers, device=predicted_btc.device,
        minimum=1e-4,
    )
    predicted_raw = adapter.unnormalize(predicted_btc).transpose(1, 2)
    teacher_raw = adapter.unnormalize(teacher_btc).transpose(1, 2)
    branch_outputs = []
    probabilities = []
    fix_terms, retain_terms, minimal_terms, boundary_retain_terms = [], [], [], []
    for rvq, count, offset in _branches(adapter):
        predicted = rvq.input_proj(predicted_raw) if rvq.input_proj is not None else predicted_raw
        teacher = rvq.input_proj(teacher_raw) if rvq.input_proj is not None else teacher_raw
        predicted, teacher = predicted.float(), teacher.float()
        selected_sum = torch.zeros_like(predicted)
        for local_index, layer in enumerate(rvq.layers[:count]):
            global_index = offset + local_index
            soft_code, probability = _soft_code(
                predicted, layer.codebook.embed, temperatures[global_index],
                chunk_size=chunk_size, return_probabilities=True,
            )
            teacher_code = selection.teacher_codes_btk[..., global_index]
            target_code = selection.target_codes_btk[..., global_index]
            teacher_quantized = layer.decode(teacher_code)
            # BoundaryShield rewrites this mask above: a correct C1 boundary
            # code is never changed merely because its margin is low.
            correction_mask = selection.correction_btk[..., global_index]
            correction_weight = correction_mask.unsqueeze(1)
            selected_code = teacher_quantized + correction_weight * (soft_code - teacher_quantized)
            selected_sum = selected_sum + selected_code

            frames = predicted.transpose(1, 2).reshape(-1, predicted.shape[1])
            margin = target_margin(
                squared_distances(frames, layer.codebook.embed), target_code.reshape(-1)
            ).view_as(target_code)
            valid = mask_bt.float()
            fix_weight = correction_mask * valid
            keep_weight = selection.keep_btk[..., global_index] * valid
            fix_terms.append(_masked_mean(torch.relu(float(fix_margin) - margin), fix_weight))
            retain_terms.append(_masked_mean(torch.relu(float(keep_margin) - margin), keep_weight))
            boundary_keep = torch.zeros_like(keep_weight)
            if boundary_shield:
                stop = min(boundary_frames, boundary_keep.shape[1])
                boundary_keep[:, :stop] = keep_weight[:, :stop]
            boundary_retain_terms.append(
                _masked_mean(
                    torch.relu(float(boundary_keep_margin) - margin), boundary_keep
                )
            )
            delta = (predicted - teacher).transpose(1, 2).square().mean(-1)
            minimal_terms.append(_masked_mean(delta, fix_weight))
            probabilities.append(probability)

            predicted = predicted - soft_code
            teacher = teacher - teacher_quantized
        if rvq.output_proj is not None:
            selected_sum = rvq.output_proj(selected_sum)
        branch_outputs.append(selected_sum)

    selective_soft_btc = torch.stack(branch_outputs).sum(0).transpose(1, 2)
    hard = adapter.hard(predicted_btc)
    if projection_mode == "straight_through":
        projected = _HardForwardSoftBackward.apply(hard.projected_btc, selective_soft_btc)
    elif projection_mode == "soft":
        projected = selective_soft_btc
    else:
        raise ValueError(f"unsupported projection mode: {projection_mode}")

    target_codes = selection.target_codes_btk
    teacher_codes = selection.teacher_codes_btk
    pair_losses, pair_weights = [], []
    pair_mask = mask_bt[:, 1:] & mask_bt[:, :-1]
    for codebook, probability in enumerate(probabilities):
        target = target_codes[..., codebook]
        target_probability = probability.gather(-1, target[..., None]).squeeze(-1).clamp_min(1e-8)
        negative_log_pair = -target_probability[:, :-1].log() - target_probability[:, 1:].log()
        teacher_wrong = (
            teacher_codes[:, :-1, codebook].ne(target[:, :-1])
            | teacher_codes[:, 1:, codebook].ne(target[:, 1:])
        ).float()
        uncertain = torch.maximum(
            selection.uncertain_btk[:, :-1, codebook],
            selection.uncertain_btk[:, 1:, codebook],
        )
        weight = torch.maximum(teacher_wrong, uncertain) * pair_mask
        pair_losses.append((negative_log_pair * weight).sum())
        pair_weights.append(weight.sum())
    pair_loss = torch.stack(pair_losses).sum() / torch.stack(pair_weights).sum().clamp_min(1.0)
    return SelectiveResult(
        projection=ProjectionResult(projected, hard.codes_btk, tuple(probabilities)),
        selection=selection,
        fix_loss=torch.stack(fix_terms).mean(),
        retention_loss=torch.stack(retain_terms).mean(),
        minimal_loss=torch.stack(minimal_terms).mean(),
        pair_loss=pair_loss,
        boundary_retention_loss=torch.stack(boundary_retain_terms).mean(),
    )
