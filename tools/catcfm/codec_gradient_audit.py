#!/usr/bin/env python3
"""One-batch gradient audit for controlled acoustic RVQ/decoder adaptation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import MimiModel

from tools.catcfm.codec_modules import (
    acoustic_vq_losses,
    clear_codebook_cache,
    configure_codec_groups,
)
from tools.training.train_catcfm_family_a import ManifestAudioDataset, grad_norm


def encode_latent(model, waveform):
    embeddings = model.encoder(waveform.unsqueeze(1))
    outputs = model.encoder_transformer(
        embeddings.transpose(1, 2), past_key_values=None, return_dict=False
    )
    return model.downsample(outputs[0].transpose(1, 2))


def decode_latent(model, quantized):
    embeddings = model.upsample(quantized)
    outputs = model.decoder_transformer(
        embeddings.transpose(1, 2), past_key_values=None, return_dict=False
    )
    return model.decoder(outputs[0].transpose(1, 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("codec gradient audit requires Slurm GPU")
    device = torch.device("cuda")
    teacher = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    student = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).train()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    groups = configure_codec_groups(student, "rvq_decoder", 15)
    dataset = ManifestAudioDataset(args.manifest, args.audio_root, 24000, 8.0, 1)
    waveform = dataset[0][1].unsqueeze(0).to(device)
    with torch.no_grad():
        teacher_latent = encode_latent(teacher, waveform)
        teacher_codes = teacher.quantizer.encode(teacher_latent, 16).transpose(0, 1)
        teacher_quantized = teacher.quantizer.decode(teacher_codes)
        target_audio = decode_latent(teacher, teacher_quantized)

    clear_codebook_cache(student)
    student_quantized = student.quantizer.decode(teacher_codes)
    student_audio = decode_latent(student, student_quantized)
    commitment, codebook_loss = acoustic_vq_losses(
        student, teacher_latent, teacher_codes[:, 1:16], 15
    )
    length = min(student_audio.shape[-1], waveform.shape[-1])
    reconstruction = torch.nn.functional.l1_loss(
        student_audio[..., :length], waveform.unsqueeze(1)[..., :length]
    )
    teacher_length = min(student_audio.shape[-1], target_audio.shape[-1])
    teacher_consistency = torch.nn.functional.l1_loss(
        student_audio[..., :teacher_length], target_audio[..., :teacher_length]
    )
    quantized_consistency = torch.nn.functional.l1_loss(
        student_quantized, teacher_quantized
    )
    total = reconstruction + 0.1 * quantized_consistency + 0.1 * commitment + 0.1 * codebook_loss
    total.backward()
    norms = {name: grad_norm(parameters) for name, parameters in groups.items()}
    invalid = {name: value for name, value in norms.items() if not value > 0}
    if invalid or not all(torch.isfinite(torch.tensor(value)) for value in norms.values()):
        raise RuntimeError(f"missing/non-finite codec gradients: {invalid or norms}")
    semantic = student.quantizer.semantic_residual_vector_quantizer
    if any(parameter.grad is not None for parameter in student.encoder.parameters()):
        raise RuntimeError("frozen waveform encoder received gradients")
    if any(parameter.grad is not None for parameter in semantic.layers.parameters()):
        raise RuntimeError("semantic Q0 received gradients")
    report = {
        "status": "passed",
        "losses": {
            "total": float(total), "reconstruction": float(reconstruction),
            "teacher_consistency": float(teacher_consistency),
            "quantized_consistency": float(quantized_consistency),
            "commitment": float(commitment), "codebook": float(codebook_loss),
        },
        "gradient_norms": norms,
        "parameter_counts": {
            name: sum(parameter.numel() for parameter in parameters)
            for name, parameters in groups.items()
        },
        "teacher_q0_frozen": True,
        "student_encoder_frozen": True,
        "num_quantizers": 16,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
