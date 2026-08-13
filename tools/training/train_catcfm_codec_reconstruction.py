#!/usr/bin/env python3
"""Controlled Mimi reconstruction warm-up for CA-TCFM Families B/C/D."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
from transformers import MimiModel

from tcfm_utils import save_json, set_seed
from tools.catcfm.codec_modules import (
    codebook_embedding,
    configure_codec_groups,
)
from tools.catcfm.codec_objectives import codec_reconstruction_losses
from tools.training.train_catcfm_family_a import (
    ManifestAudioDataset,
    MatchedAudioBatchStream,
    capture_rng_state,
    grad_norm,
)


def trainable_state(model):
    names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name in names
    }


def save_checkpoint(path, student, optimizer, scheduler, stream, args, step, history):
    payload = {
        "checkpoint_format": "catcfm_codec_reconstruction_v1",
        "step": step,
        "args": vars(args),
        "model_trainable_state": trainable_state(student),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "batch_stream_state": stream.state_dict(),
        "rng_state": capture_rng_state(),
        "history": history,
        "inference_only": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@torch.inference_mode()
def evaluate(student, teacher, dataset, args, initial_codebooks):
    student.eval()
    totals = {}
    for index in range(min(args.valid_examples, len(dataset))):
        waveform = dataset[index][1].unsqueeze(0).cuda()
        losses = codec_reconstruction_losses(
            student, teacher, waveform, args.mode, initial_codebooks
        )
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value)
    student.train()
    return {name: value / min(args.valid_examples, len(dataset)) for name, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["decoder", "rvq", "rvq_decoder"], required=True)
    parser.add_argument("--system-name", required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--valid-manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--valid-examples", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--interface-lr", type=float, default=3e-6)
    parser.add_argument("--codebook-lr", type=float, default=3e-6)
    parser.add_argument("--decoder-lr", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("codec reconstruction requires Slurm GPU")
    set_seed(args.seed)
    device = torch.device("cuda")
    teacher = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    student = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).train()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    groups = configure_codec_groups(student, args.mode, 15)
    acoustic = student.quantizer.acoustic_residual_vector_quantizer
    initial_codebooks = [
        codebook_embedding(layer.codebook).detach().clone()
        for layer in acoustic.layers[:15]
    ]
    optimizer_groups = []
    for name, parameters in groups.items():
        lr = args.codebook_lr if name == "acoustic_codebooks" else (
            args.decoder_lr if name.startswith("decoder_") else args.interface_lr
        )
        optimizer_groups.append({"params": parameters, "lr": lr, "name": name})
    optimizer = torch.optim.AdamW(optimizer_groups, betas=(0.9, 0.95), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / max(args.warmup_steps, 1), 1.0)
        * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(step-args.warmup_steps, 0) / max(args.steps-args.warmup_steps, 1)))),
    )
    train_data = ManifestAudioDataset(args.train_manifest, args.audio_root, 24000, 8.0)
    valid_data = ManifestAudioDataset(args.valid_manifest, args.audio_root, 24000, 8.0)
    stream = MatchedAudioBatchStream(train_data, args.batch_size, args.seed + 300)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        args.output_dir / "config.json",
        {
            name: str(value) if isinstance(value, Path) else value
            for name, value in vars(args).items()
        },
    )
    history = []
    for step in range(1, args.steps + 1):
        _, waveform = stream.next()
        waveform = waveform.to(device)
        losses = codec_reconstruction_losses(
            student, teacher, waveform, args.mode, initial_codebooks
        )
        if not all(bool(torch.isfinite(value)) for value in losses.values()):
            raise FloatingPointError(f"non-finite reconstruction losses at step {step}")
        losses["total"].backward()
        norms = {name: grad_norm(parameters) for name, parameters in groups.items()}
        if not all(math.isfinite(value) for value in norms.values()):
            raise FloatingPointError(f"non-finite codec gradients at step {step}: {norms}")
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in student.parameters() if parameter.requires_grad],
            args.grad_clip, error_if_nonfinite=True,
        )
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        if step % args.eval_every == 0 or step == args.steps:
            valid = evaluate(student, teacher, valid_data, args, initial_codebooks)
            row = {
                "step": step,
                **{f"train_{name}": float(value.detach()) for name, value in losses.items()},
                **{f"valid_{name}": value for name, value in valid.items()},
                **{f"grad_norm_{name}": value for name, value in norms.items()},
            }
            history.append(row); save_json(args.output_dir / "history.json", history)
            print(json.dumps(row, sort_keys=True), flush=True)
            save_checkpoint(
                args.output_dir / "checkpoints" / "last.pt", student, optimizer,
                scheduler, stream, args, step, history,
            )
            save_checkpoint(
                args.output_dir / "checkpoints" / f"step_{step:06d}.pt", student,
                optimizer, scheduler, stream, args, step, history,
            )
    save_json(args.output_dir / "completed.json", {
        "status": "completed", "system": args.system_name,
        "seed": args.seed, "steps": args.steps,
    })


if __name__ == "__main__":
    main()
