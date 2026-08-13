"""Differentiable hard-RVQ bridge for decoder-feature trajectory losses."""

from __future__ import annotations

import torch


def hard_quantize_ste(mimi, embeddings_bct: torch.Tensor, num_quantizers: int = 16):
    """Run Mimi's hard split-RVQ forward and use identity STE backward.

    The returned value is exactly the hard quantized representation in the
    forward pass. Gradients with respect to ``embeddings_bct`` use the identity
    estimator; Mimi parameters remain frozen by the caller.
    """
    if embeddings_bct.ndim != 3:
        raise ValueError("embeddings_bct must have shape [B, C, T]")
    with torch.no_grad():
        codes_kbt = mimi.quantizer.encode(embeddings_bct, num_quantizers)
        codes_bkt = codes_kbt.permute(1, 0, 2).contiguous()
        hard_bct = mimi.quantizer.decode(codes_bkt)
    quantized_bct = embeddings_bct + (hard_bct - embeddings_bct).detach()
    return quantized_bct, codes_bkt


def decoder_transformer_features(
    mimi,
    embeddings_btc: torch.Tensor,
    *,
    num_quantizers: int = 16,
    straight_through: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map raw pre-RVQ Mimi latents to frozen decoder-transformer features."""
    embeddings_bct = embeddings_btc.transpose(1, 2)
    if straight_through:
        quantized_bct, codes_bkt = hard_quantize_ste(
            mimi, embeddings_bct, num_quantizers=num_quantizers
        )
    else:
        with torch.no_grad():
            codes_kbt = mimi.quantizer.encode(embeddings_bct, num_quantizers)
            codes_bkt = codes_kbt.permute(1, 0, 2).contiguous()
            quantized_bct = mimi.quantizer.decode(codes_bkt)
    upsampled = mimi.upsample(quantized_bct)
    outputs = mimi.decoder_transformer(
        upsampled.transpose(1, 2), past_key_values=None, return_dict=False
    )
    return outputs[0], codes_bkt


def _masked_feature_l1(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if value.ndim != 3 or value.shape[:2] != mask.shape:
        raise ValueError("feature values and mask have incompatible shapes")
    # The method objective is an L1 norm over the decoder feature dimension,
    # followed by a valid-frame mean. Keeping the norm (instead of a feature
    # mean) also preserves the scale stated in the mathematical definition.
    frame_error = value.abs().sum(dim=-1)
    weight = mask.to(dtype=frame_error.dtype, device=frame_error.device)
    return (frame_error * weight).sum() / weight.sum().clamp_min(1.0)


def decoder_feature_trajectory_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    curvature_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Match first- and second-order differences in decoder feature time."""
    if predicted.shape != target.shape or predicted.shape[:2] != mask.shape:
        raise ValueError("predicted, target, and mask shapes are inconsistent")
    zero = predicted.new_tensor(0.0)
    if predicted.shape[1] < 2:
        motion = zero
    else:
        delta_error = (predicted[:, 1:] - predicted[:, :-1]) - (
            target[:, 1:] - target[:, :-1]
        )
        delta_mask = mask[:, 1:] & mask[:, :-1]
        motion = _masked_feature_l1(delta_error, delta_mask)
    if predicted.shape[1] < 3:
        curvature = zero
    else:
        curvature_error = (
            predicted[:, 2:] - 2.0 * predicted[:, 1:-1] + predicted[:, :-2]
        ) - (target[:, 2:] - 2.0 * target[:, 1:-1] + target[:, :-2])
        curvature_mask = mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
        curvature = _masked_feature_l1(curvature_error, curvature_mask)
    return {
        "decoder_feature_motion": motion,
        "decoder_feature_curvature": curvature,
        "decoder_feature_total": motion + curvature_weight * curvature,
    }


def repeat_frame_mask(mask: torch.Tensor, output_frames: int) -> torch.Tensor:
    """Map 12.5-Hz validity to Mimi's 25-Hz decoder-transformer sequence."""
    repeated = mask.repeat_interleave(2, dim=1)
    if repeated.shape[1] < output_frames:
        raise ValueError("decoder feature sequence is longer than the expected 2x frame rate")
    return repeated[:, :output_frames]
