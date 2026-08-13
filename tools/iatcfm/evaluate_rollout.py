#!/usr/bin/env python3
"""Matched actual-Euler-rollout evaluation for IA-TCFM checkpoints."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from tools.catcfm.evaluate_full_hard_outcomes import load_adapted_model
from tools.iatcfm.rollout import euler_rollout, rollout_temporal_losses
from tools.pctcfm.hard_outcomes import add_metrics, counts, sum_rows
from tools.pctcfm.rvq import MimiRVQAdapter
from tools.training.train_catcfm_family_a import ManifestAudioDataset, semantic_losses


def inference_rollout(flow_loss, condition, initial, solver, steps, temperature, cfg_scale):
    """Run a repository-native solver from the same matched initial state."""
    if solver == "euler":
        generated, _ = euler_rollout(
            flow_loss,
            condition,
            steps=steps,
            initial_noise=initial,
            temperature=temperature,
            cfg_scale=cfg_scale,
        )
        return generated
    return flow_loss.sample(
        condition,
        x=initial,
        steps=steps,
        temperature=temperature,
        solver=solver,
        cfg_scale=cfg_scale,
    )


def require_finite(mapping, label):
    invalid = {
        name: float(value)
        for name, value in mapping.items()
        if not bool(torch.isfinite(torch.as_tensor(value)).all())
    }
    if invalid:
        raise FloatingPointError(f"non-finite {label}: {invalid}")


def extract_context(model, waveforms, prefix_sec=3.0, future_sec=5.0):
    lengths = torch.ones(waveforms.shape[0], device=waveforms.device)
    outputs = model.gslm_pipeline(waveforms, lengths)
    z, clean, padding_mask, token_logits, tokens, token_mask = outputs
    total_frames = clean.shape[1]
    prefix_frames = int(round(total_frames * prefix_sec / (prefix_sec + future_sec)))
    prefix_frames = max(2, min(prefix_frames, total_frames - 1))
    end_frame = min(
        total_frames,
        prefix_frames + int(round(total_frames * future_sec / (prefix_sec + future_sec))),
    )
    return {
        "condition": z[:, prefix_frames:end_frame],
        "target": clean[:, prefix_frames:end_frame],
        "mask": padding_mask[:, prefix_frames:end_frame, 0].bool(),
        "prefix": clean[:, prefix_frames - 2 : prefix_frames],
        "token_logits": token_logits,
        "tokens": tokens,
        "token_mask": token_mask,
    }


def distribution_metrics(generated, target, mask):
    valid = mask.unsqueeze(-1).to(generated)
    denominator = valid.sum(dim=1).clamp_min(1.0)
    generated_mean = (generated * valid).sum(dim=1) / denominator
    target_mean = (target * valid).sum(dim=1) / denominator
    generated_var = ((generated - generated_mean[:, None]) ** 2 * valid).sum(dim=1) / denominator
    target_var = ((target - target_mean[:, None]) ** 2 * valid).sum(dim=1) / denominator
    return {
        "mean_mismatch": (generated_mean - target_mean).abs().mean(),
        "variance_mismatch": (generated_var - target_var).abs().mean(),
    }


def quantized_metrics(adapter, generated, target, prefix, mask, args):
    generated_hard = adapter.hard(generated)
    target_hard = adapter.hard(target)
    prefix_hard = adapter.hard(prefix)
    generated_q = adapter.normalize(generated_hard.projected_btc)
    target_q = adapter.normalize(target_hard.projected_btc)
    prefix_q = adapter.normalize(prefix_hard.projected_btc)
    temporal = rollout_temporal_losses(
        generated_q,
        target_q,
        mask,
        prefix_q,
        boundary_frames=args.boundary_frames,
    )
    return temporal, generated_hard.codes_btk, target_hard.codes_btk, prefix_hard.codes_btk


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, default=Path("checkpoints/flow_slm_1b_extended.bin"))
    parser.add_argument("--config", type=Path, default=Path("conf/1b_extended.yaml"))
    parser.add_argument("--control-checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument(
        "--solver",
        choices=("euler", "midpoint", "heun", "adaptive_heun"),
        default="euler",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--cfg-scale", type=float, default=0.3)
    parser.add_argument("--boundary-frames", type=int, default=16)
    parser.add_argument("--prefix-sec", type=float, default=3.0)
    parser.add_argument("--future-sec", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("rollout evaluation requires a Slurm GPU")
    device = torch.device("cuda")
    control, conf, control_step, _ = load_adapted_model(
        args.base_checkpoint, args.config, args.control_checkpoint, device
    )
    candidate, _, candidate_step, _ = load_adapted_model(
        args.base_checkpoint, args.config, args.candidate_checkpoint, device
    )
    if control_step != candidate_step:
        raise ValueError(
            f"matched-step violation: control={control_step}, candidate={candidate_step}"
        )
    dataset = ManifestAudioDataset(
        args.manifest,
        args.audio_root,
        24000,
        args.prefix_sec + args.future_sec,
        args.limit or None,
    )
    adapter = MimiRVQAdapter(
        candidate.gslm_pipeline.ssl_model.model,
        torch.from_numpy(np.load("statistics/mimi_mean.npy")).float(),
        torch.from_numpy(np.load("statistics/mimi_std.npy")).float(),
        num_quantizers=16,
    ).to(device)
    generator = torch.Generator(device=device).manual_seed(args.seed + 700000)
    totals = {"candidate": {}, "control": {}, "candidate_quantized": {}, "control_quantized": {}}
    code_rows = {"candidate": [], "control": []}
    batches = 0
    for start in range(0, len(dataset), args.batch_size):
        records = [dataset[index] for index in range(start, min(start + args.batch_size, len(dataset)))]
        waveforms = torch.stack([record[1] for record in records]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            control_context = extract_context(
                control, waveforms, args.prefix_sec, args.future_sec
            )
            candidate_context = extract_context(
                candidate, waveforms, args.prefix_sec, args.future_sec
            )
            target = candidate_context["target"]
            mask = candidate_context["mask"]
            prefix = candidate_context["prefix"]
            initial = torch.randn(
                (waveforms.shape[0], target.shape[1], target.shape[2]),
                device=device,
                dtype=target.dtype,
                generator=generator,
            ) * args.temperature
            control_generated = inference_rollout(
                control.loss_fn, control_context["condition"], initial,
                args.solver, args.ode_steps, args.temperature, args.cfg_scale,
            )
            candidate_generated = inference_rollout(
                candidate.loss_fn, candidate_context["condition"], initial,
                args.solver, args.ode_steps, args.temperature, args.cfg_scale,
            )
        for name, generated in (("candidate", candidate_generated), ("control", control_generated)):
            metrics = rollout_temporal_losses(
                generated, target, mask, prefix, boundary_frames=args.boundary_frames
            )
            metrics.update(distribution_metrics(generated, target, mask))
            if name == "candidate":
                semantic_ce, _ = semantic_losses(
                    candidate_context["token_logits"], None,
                    candidate_context["tokens"], candidate_context["token_mask"],
                    int(conf.model.extra_future_tokens),
                )
                metrics["semantic_ce"] = semantic_ce
            require_finite(metrics, name)
            for key, value in metrics.items():
                totals[name][key] = totals[name].get(key, 0.0) + float(value)

            quantized, generated_codes, target_codes, prefix_codes = quantized_metrics(
                adapter, generated, target, prefix, mask, args
            )
            require_finite(quantized, f"{name}_quantized")
            for key, value in quantized.items():
                totals[f"{name}_quantized"][key] = (
                    totals[f"{name}_quantized"].get(key, 0.0) + float(value)
                )
            for item in range(waveforms.shape[0]):
                length = int(mask[item].sum())
                for codebook in range(16):
                    valid = torch.ones(length, dtype=torch.bool, device=device)
                    row = counts(
                        valid,
                        target_codes[item, :length, codebook],
                        generated_codes[item, :length, codebook],
                        target_codes[item, :length, codebook],
                        transition=False,
                    )
                    code_rows[name].append(add_metrics(row))
                    generated_sequence = torch.cat([
                        prefix_codes[item, -1:, codebook],
                        generated_codes[item, :length, codebook],
                    ])
                    target_sequence = torch.cat([
                        prefix_codes[item, -1:, codebook],
                        target_codes[item, :length, codebook],
                    ])
                    generated_pairs = torch.stack(
                        [generated_sequence[:-1], generated_sequence[1:]], -1
                    )
                    target_pairs = torch.stack(
                        [target_sequence[:-1], target_sequence[1:]], -1
                    )
                    row = counts(
                        valid, target_pairs, generated_pairs, target_pairs,
                        transition=True,
                    )
                    row["kind"] = "transition"
                    code_rows[name].append(add_metrics(row))
        batches += 1

    averaged = {
        section: {key: value / max(batches, 1) for key, value in values.items()}
        for section, values in totals.items()
    }
    deltas = {}
    for section in ("candidate", "candidate_quantized"):
        control_section = section.replace("candidate", "control")
        deltas[section] = {
            key: 100.0 * (value / averaged[control_section][key] - 1.0)
            for key, value in averaged[section].items()
            if key in averaged[control_section] and averaged[control_section][key] != 0
        }
    hard = {}
    for name in ("candidate", "control"):
        hard[name] = {
            "code": sum_rows(
                [row for row in code_rows[name] if row.get("kind") != "transition"],
                "code",
            ),
            "transition": sum_rows(
                [row for row in code_rows[name] if row.get("kind") == "transition"],
                "transition",
            ),
        }
        for kind in ("code", "transition"):
            values = hard[name][kind]
            values["target_agreement"] = 1.0 - (
                values["correct_corrupted"] / max(values["total"], 1)
            )
    summary = {
        "status": "completed",
        "system": args.system,
        "seed": args.seed,
        "step": candidate_step,
        "examples": len(dataset),
        "protocol": {
            "solver": args.solver, "ode_steps": args.ode_steps,
            "temperature": args.temperature, "cfg_scale": args.cfg_scale,
            "prefix_sec": args.prefix_sec, "future_sec": args.future_sec,
            "conditioning": "oracle-semantic teacher-forced causal context",
            "matched_initial_noise": True,
        },
        **averaged,
        "relative_delta_percent": deltas,
        "hard_target_mediator": hard,
        "control_checkpoint": str(args.control_checkpoint.resolve()),
        "candidate_checkpoint": str(args.candidate_checkpoint.resolve()),
    }
    require_finite(
        {f"{section}.{key}": value for section, values in averaged.items() for key, value in values.items()},
        "summary",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "summary.json"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    os.replace(temporary, path)
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
