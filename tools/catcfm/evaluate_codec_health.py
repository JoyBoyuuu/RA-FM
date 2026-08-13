#!/usr/bin/env python3
"""Teacher-relative code usage and drift gate for codec reconstruction checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import MimiModel

from tools.catcfm.codec_gradient_audit import encode_latent
from tools.catcfm.codec_modules import (
    clear_codebook_cache,
    codebook_embedding,
    configure_codec_groups,
)
from tools.training.train_catcfm_family_a import ManifestAudioDataset


def normalized_entropy(counts):
    probability = counts.float() / counts.sum().clamp_min(1)
    nonzero = probability > 0
    entropy = -(probability[nonzero] * probability[nonzero].log()).sum()
    return float(entropy / torch.log(torch.tensor(float(counts.numel()))))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["decoder", "rvq", "rvq_decoder"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("codec health evaluation requires Slurm GPU")
    device = torch.device("cuda")
    teacher = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    student = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    configure_codec_groups(student, args.mode, 15)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if int(payload.get("step", -1)) != 1000:
        raise ValueError("codec health gate requires fixed step-1000 checkpoint")
    raw_state = payload["model_trainable_state"]
    prefix = "gslm_pipeline.ssl_model.model."
    joint_state = {
        name.removeprefix(prefix): value
        for name, value in raw_state.items()
        if name.startswith(prefix)
    }
    codec_state = joint_state or raw_state
    missing, unexpected = student.load_state_dict(codec_state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected checkpoint keys: {unexpected[:8]}")
    student.eval()
    clear_codebook_cache(student)
    dataset = ManifestAudioDataset(args.manifest, args.audio_root, 24000, 8.0, args.limit)
    teacher_counts = [torch.zeros(2048, dtype=torch.long, device=device) for _ in range(16)]
    student_counts = [torch.zeros(2048, dtype=torch.long, device=device) for _ in range(16)]
    agreements = torch.zeros(16, dtype=torch.long, device=device)
    total = torch.zeros(16, dtype=torch.long, device=device)
    for index in range(len(dataset)):
        waveform = dataset[index][1].unsqueeze(0).to(device)
        latent = encode_latent(teacher, waveform)
        teacher_codes = teacher.quantizer.encode(latent, 16)
        clear_codebook_cache(student)
        student_codes = student.quantizer.encode(latent, 16)
        for codebook in range(16):
            left = teacher_codes[codebook].reshape(-1)
            right = student_codes[codebook].reshape(-1)
            teacher_counts[codebook] += torch.bincount(left, minlength=2048)
            student_counts[codebook] += torch.bincount(right, minlength=2048)
            agreements[codebook] += left.eq(right).sum()
            total[codebook] += left.numel()

    per_codebook = []
    for codebook in range(16):
        teacher_active = int(teacher_counts[codebook].gt(0).sum())
        student_active = int(student_counts[codebook].gt(0).sum())
        per_codebook.append({
            "codebook": codebook,
            "agreement": float(agreements[codebook] / total[codebook].clamp_min(1)),
            "teacher_active": teacher_active,
            "student_active": student_active,
            "active_ratio": student_active / max(teacher_active, 1),
            "teacher_entropy": normalized_entropy(teacher_counts[codebook]),
            "student_entropy": normalized_entropy(student_counts[codebook]),
        })
    acoustic_teacher = teacher.quantizer.acoustic_residual_vector_quantizer
    acoustic_student = student.quantizer.acoustic_residual_vector_quantizer
    drift = [
        float((codebook_embedding(right.codebook) - codebook_embedding(left.codebook)).square().mean().sqrt())
        for left, right in zip(acoustic_teacher.layers[:15], acoustic_student.layers[:15])
    ]
    acoustic_rows = per_codebook[1:]
    gate = {
        "q0_exact": per_codebook[0]["agreement"] == 1.0,
        "no_active_collapse": min(row["active_ratio"] for row in acoustic_rows) >= 0.9,
        "no_entropy_collapse": min(
            row["student_entropy"] - row["teacher_entropy"] for row in acoustic_rows
        ) >= -0.05,
        "finite_drift": all(torch.isfinite(torch.tensor(value)) for value in drift),
    }
    report = {
        "status": "passed" if all(gate.values()) else "failed",
        "mode": args.mode,
        "checkpoint": str(args.checkpoint.resolve()),
        "step": int(payload["step"]),
        "examples": len(dataset),
        "gate": gate,
        "per_codebook": per_codebook,
        "acoustic_codebook_rms_drift": drift,
        "max_acoustic_codebook_rms_drift": max(drift),
        "missing_base_keys": len(missing),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    print(json.dumps(report, sort_keys=True))
    if report["status"] != "passed" and not args.report_only:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
