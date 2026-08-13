"""Trainable Mimi module groups for controlled CA-TCFM codec adaptation."""

from __future__ import annotations

import torch


def _parameters(module):
    return list(module.parameters()) if module is not None else []


def promote_acoustic_codebooks(student_mimi, count=15):
    acoustic = student_mimi.quantizer.acoustic_residual_vector_quantizer
    promoted = []
    for layer in acoustic.layers[:count]:
        codebook = layer.codebook
        if "embed_sum" in codebook._buffers:
            value = codebook._buffers.pop("embed_sum")
            codebook.register_parameter("embed_sum", torch.nn.Parameter(value.clone()))
        elif not isinstance(codebook.embed_sum, torch.nn.Parameter):
            raise TypeError("Mimi acoustic codebook embed_sum is neither buffer nor Parameter")
        codebook._embed = None
        promoted.append(codebook.embed_sum)
    return promoted


def clear_codebook_cache(mimi):
    quantizer = mimi.quantizer
    branches = (
        quantizer.semantic_residual_vector_quantizer,
        quantizer.acoustic_residual_vector_quantizer,
    )
    for branch in branches:
        for layer in branch.layers:
            layer.codebook._embed = None


def configure_codec_groups(student_mimi, mode, acoustic_quantizers=15):
    if mode not in {"decoder", "rvq", "rvq_decoder"}:
        raise ValueError(f"unsupported codec adaptation mode: {mode}")
    for parameter in student_mimi.parameters():
        parameter.requires_grad = False

    quantizer = student_mimi.quantizer
    semantic = quantizer.semantic_residual_vector_quantizer
    acoustic = quantizer.acoustic_residual_vector_quantizer
    groups = {}
    if mode in {"decoder", "rvq_decoder"}:
        groups["semantic_post_rvq"] = _parameters(semantic.output_proj)
    if mode in {"decoder", "rvq", "rvq_decoder"}:
        groups["acoustic_post_rvq"] = _parameters(acoustic.output_proj)
    if mode in {"rvq", "rvq_decoder"}:
        groups["acoustic_pre_rvq"] = _parameters(acoustic.input_proj)
        groups["acoustic_codebooks"] = promote_acoustic_codebooks(
            student_mimi, acoustic_quantizers
        )
    if mode in {"decoder", "rvq_decoder"}:
        groups["decoder_upsample_transformer"] = (
            _parameters(student_mimi.upsample)
            + _parameters(student_mimi.decoder_transformer)
        )
        groups["decoder_conv"] = _parameters(student_mimi.decoder)

    for parameters in groups.values():
        for parameter in parameters:
            parameter.requires_grad = True
    identifiers = [id(parameter) for values in groups.values() for parameter in values]
    if len(identifiers) != len(set(identifiers)):
        raise AssertionError("codec optimizer groups overlap")
    grouped = set(identifiers)
    ungrouped = [
        name for name, parameter in student_mimi.named_parameters()
        if parameter.requires_grad and id(parameter) not in grouped
    ]
    if ungrouped:
        raise AssertionError(f"unclassified trainable codec parameters: {ungrouped[:8]}")
    # Semantic Q0 vectors are buffers in the HF Mimi implementation and must
    # remain frozen teacher-defined targets.
    if any(parameter.requires_grad for parameter in student_mimi.encoder.parameters()):
        raise AssertionError("student waveform encoder must remain frozen")
    return groups


def codebook_embedding(codebook):
    return codebook.embed_sum / codebook.cluster_usage.clamp_min(codebook.epsilon)[:, None]


def acoustic_vq_losses(student_mimi, teacher_latent, acoustic_codes, count=15):
    acoustic = student_mimi.quantizer.acoustic_residual_vector_quantizer
    projected = acoustic.input_proj(teacher_latent)
    residual = projected
    commitment = projected.new_tensor(0.0)
    codebook_loss = projected.new_tensor(0.0)
    for index, layer in enumerate(acoustic.layers[:count]):
        embedding = codebook_embedding(layer.codebook)
        quantized = torch.nn.functional.embedding(
            acoustic_codes[:, index], embedding
        ).transpose(1, 2)
        commitment = commitment + torch.nn.functional.mse_loss(residual, quantized.detach())
        codebook_loss = codebook_loss + torch.nn.functional.mse_loss(quantized, residual.detach())
        residual = residual - quantized.detach()
    return commitment / count, codebook_loss / count
