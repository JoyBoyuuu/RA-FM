#!/usr/bin/env python3
"""Matched hard-RVQ and continuous evaluation for end-to-end Family-A checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from endpoint_losses import prefix_anchored_trajectory_loss
from tcfm_utils import flow_endpoint_from_velocity, masked_mse, sample_flow_path
from tools.pctcfm.hard_outcomes import add_metrics, counts, sum_rows
from tools.pctcfm.rvq import MimiRVQAdapter
from tools.catcfm.codec_modules import clear_codebook_cache
from tools.training.train_catcfm_family_a import (
    ManifestAudioDataset,
    load_model,
    semantic_losses,
)


def load_adapted_model(base_checkpoint, config, adaptation, device):
    model, conf = load_model(base_checkpoint, config)
    payload = torch.load(adaptation, map_location="cpu", weights_only=False)
    state = payload.get("model_trainable_state")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"checkpoint has no end-to-end trainable state: {adaptation}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected adapted keys: {unexpected[:8]}")
    model.gslm_pipeline.decoder.gradient_checkpointing = False
    model = model.to(device).eval()
    clear_codebook_cache(model.gslm_pipeline.ssl_model.model)
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, conf, int(payload["step"]), len(missing)


def require_finite(name, value):
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"non-finite {name}")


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
    parser.add_argument("--boundary-frames", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("full hard-RVQ evaluation requires a Slurm GPU allocation")
    device = torch.device("cuda")
    control, conf, control_step, control_missing = load_adapted_model(
        args.base_checkpoint, args.config, args.control_checkpoint, device
    )
    candidate, _, candidate_step, candidate_missing = load_adapted_model(
        args.base_checkpoint, args.config, args.candidate_checkpoint, device
    )
    if control_step != candidate_step:
        raise ValueError(
            f"matched-step contract violated: control={control_step} candidate={candidate_step}"
        )

    dataset = ManifestAudioDataset(
        args.manifest, args.audio_root, 24000, 8.0, args.limit or None
    )
    adapter = MimiRVQAdapter(
        candidate.gslm_pipeline.ssl_model.model,
        torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_mean.npy")).float(),
        torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_std.npy")).float(),
        num_quantizers=16,
    ).to(device)
    sigma_min = float(conf.optimizer.sigma_min)
    future_tokens = int(conf.model.extra_future_tokens)
    flow_generator = torch.Generator(device=device).manual_seed(args.seed + 100000)
    rows = []
    continuous_totals = {}
    batches = 0

    for start in range(0, len(dataset), args.batch_size):
        records = [dataset[index] for index in range(start, min(start + args.batch_size, len(dataset)))]
        utt_ids = [record[0] for record in records]
        waveforms = torch.stack([record[1] for record in records]).to(device)
        lengths = torch.ones(waveforms.shape[0], device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            control_outputs = control.gslm_pipeline(waveforms, lengths)
            candidate_outputs = candidate.gslm_pipeline(waveforms, lengths)
            control_z = control_outputs[0]
            candidate_z, clean, padding_mask, token_logits, tokens, token_mask = candidate_outputs
            total_frames = clean.shape[1]
            prefix_frames = int(round(total_frames * 3.0 / 8.0))
            prefix_frames = max(2, min(prefix_frames, total_frames - 1))
            end_frame = min(total_frames, prefix_frames + int(round(total_frames * 5.0 / 8.0)))
            target = clean[:, prefix_frames:end_frame]
            mask = padding_mask[:, prefix_frames:end_frame, 0].bool()
            prefix = clean[:, prefix_frames - 2 : prefix_frames]
            x0, tau, x_tau, target_velocity = sample_flow_path(
                target, sigma_min, str(conf.optimizer.t_dist), flow_generator
            )
            control_velocity = control.loss_fn.net(
                x_tau, tau, control_z[:, prefix_frames:end_frame]
            )
            candidate_velocity = candidate.loss_fn.net(
                x_tau, tau, candidate_z[:, prefix_frames:end_frame]
            )
            control_endpoint = flow_endpoint_from_velocity(
                x_tau, tau, control_velocity, x0, sigma_min
            )
            candidate_endpoint = flow_endpoint_from_velocity(
                x_tau, tau, candidate_velocity, x0, sigma_min
            )

        trajectory = prefix_anchored_trajectory_loss(
            candidate_endpoint, target, mask, prefix,
            boundary_frames=args.boundary_frames,
        )
        candidate_ce, _ = semantic_losses(
            token_logits, None, tokens, token_mask, future_tokens
        )
        metrics = {
            "candidate_cfm": masked_mse(candidate_velocity, target_velocity, mask),
            "control_cfm": masked_mse(control_velocity, target_velocity, mask),
            "candidate_endpoint_mse": masked_mse(candidate_endpoint, target, mask),
            "control_endpoint_mse": masked_mse(control_endpoint, target, mask),
            "candidate_semantic_ce": candidate_ce,
            "candidate_trajectory": trajectory["transition"],
            "candidate_boundary": trajectory["boundary"],
        }
        for name, value in metrics.items():
            require_finite(name, value)
            continuous_totals[name] = continuous_totals.get(name, 0.0) + float(value)
        batches += 1

        control_codes = adapter.hard(control_endpoint).codes_btk
        candidate_codes = adapter.hard(candidate_endpoint).codes_btk
        target_codes = adapter.hard(target).codes_btk
        prefix_codes = adapter.hard(prefix).codes_btk[:, -1:]
        for item, utt_id in enumerate(utt_ids):
            length = int(mask[item].sum())
            for codebook in range(16):
                for region, region_start, stop in (
                    ("boundary", 0, min(length, args.boundary_frames)),
                    ("interior", min(length, args.boundary_frames), length),
                    ("all", 0, length),
                ):
                    valid = torch.ones(max(stop - region_start, 0), dtype=torch.bool, device=device)
                    row = counts(
                        valid,
                        control_codes[item, region_start:stop, codebook],
                        candidate_codes[item, region_start:stop, codebook],
                        target_codes[item, region_start:stop, codebook],
                        transition=False,
                    )
                    row.update({
                        "kind": "code", "utt_id": utt_id, "codebook": codebook,
                        "region": region, "system": args.system, "seed": args.seed,
                        "step": candidate_step,
                    })
                    rows.append(add_metrics(row))

                control_sequence = torch.cat([
                    prefix_codes[item, :, codebook], control_codes[item, :length, codebook]
                ])
                candidate_sequence = torch.cat([
                    prefix_codes[item, :, codebook], candidate_codes[item, :length, codebook]
                ])
                target_sequence = torch.cat([
                    prefix_codes[item, :, codebook], target_codes[item, :length, codebook]
                ])
                control_pairs = torch.stack([control_sequence[:-1], control_sequence[1:]], -1)
                candidate_pairs = torch.stack([candidate_sequence[:-1], candidate_sequence[1:]], -1)
                target_pairs = torch.stack([target_sequence[:-1], target_sequence[1:]], -1)
                positions = torch.arange(length, device=device)
                for region, valid in (
                    ("prefix_boundary", positions.eq(0)),
                    ("early", (positions > 0) & (positions < args.boundary_frames)),
                    ("interior", positions >= args.boundary_frames),
                    ("all", torch.ones(length, dtype=torch.bool, device=device)),
                ):
                    row = counts(
                        valid, control_pairs, candidate_pairs, target_pairs, transition=True
                    )
                    row.update({
                        "kind": "transition", "utt_id": utt_id, "codebook": codebook,
                        "region": region, "system": args.system, "seed": args.seed,
                        "step": candidate_step,
                    })
                    rows.append(add_metrics(row))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "hard_outcomes.csv"
    temporary_csv = csv_path.with_suffix(f".{os.getpid()}.tmp")
    fieldnames = sorted({key for row in rows for key in row})
    with temporary_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_csv, csv_path)

    summary = {
        "status": "completed",
        "system": args.system,
        "seed": args.seed,
        "step": candidate_step,
        "manifest": str(args.manifest.resolve()),
        "examples": len(dataset),
        "control_checkpoint": str(args.control_checkpoint.resolve()),
        "candidate_checkpoint": str(args.candidate_checkpoint.resolve()),
        "control_missing_base_keys": control_missing,
        "candidate_missing_base_keys": candidate_missing,
        "continuous": {name: value / max(batches, 1) for name, value in continuous_totals.items()},
        "code": sum_rows(
            [row for row in rows if row["kind"] == "code" and row["region"] == "all"], "code"
        ),
        "code_boundary": sum_rows(
            [row for row in rows if row["kind"] == "code" and row["region"] == "boundary"], "code"
        ),
        "transition": sum_rows(
            [row for row in rows if row["kind"] == "transition" and row["region"] == "all"], "transition"
        ),
        "transition_prefix_boundary": sum_rows(
            [row for row in rows if row["kind"] == "transition" and row["region"] == "prefix_boundary"], "transition"
        ),
        "rows": len(rows),
    }
    summary_path = args.output_dir / "summary.json"
    temporary_json = summary_path.with_suffix(f".{os.getpid()}.tmp")
    temporary_json.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    os.replace(temporary_json, summary_path)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
