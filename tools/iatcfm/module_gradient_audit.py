#!/usr/bin/env python3
"""Audit IA-TCFM CFM/rollout gradient ratios for every trainable module group.

The audit deliberately recreates the pre-training rollout calibration rather
than inspecting a trained checkpoint.  It uses the frozen run metadata, the
same first training batches, and the same seed-derived flow/rollout RNGs.  The
reported 0.1 target remains FlowHead-referenced; all other groups are measured
outcomes, not normalization targets.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tcfm_utils import set_seed
from tools.training.train_catcfm_family_a import (
    ManifestAudioDataset,
    configure_trainable_modules,
    forward_losses,
    load_model,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gradient_statistics(cfm_gradients, rollout_gradients, rollout_weight):
    """Return global norms, cosine, and raw/scaled ratios for one group."""
    cfm_sq = 0.0
    rollout_sq = 0.0
    dot = 0.0
    cfm_tensors = 0
    rollout_tensors = 0
    for cfm_gradient, rollout_gradient in zip(cfm_gradients, rollout_gradients):
        if cfm_gradient is not None:
            value = cfm_gradient.detach().float()
            cfm_sq += float(value.square().sum().item())
            cfm_tensors += 1
        if rollout_gradient is not None:
            value = rollout_gradient.detach().float()
            rollout_sq += float(value.square().sum().item())
            rollout_tensors += 1
        if cfm_gradient is not None and rollout_gradient is not None:
            dot += float(
                (cfm_gradient.detach().float() * rollout_gradient.detach().float())
                .sum()
                .item()
            )
    cfm_norm = cfm_sq**0.5
    rollout_norm = rollout_sq**0.5
    raw_ratio = rollout_norm / cfm_norm if cfm_norm > 0 else None
    cosine = dot / (cfm_norm * rollout_norm) if cfm_norm > 0 and rollout_norm > 0 else None
    return {
        "cfm_gradient_norm": cfm_norm,
        "rollout_gradient_norm_unweighted": rollout_norm,
        "rollout_gradient_norm_weighted": rollout_norm * rollout_weight,
        "raw_rollout_to_cfm_ratio": raw_ratio,
        "weighted_rollout_to_cfm_ratio": (
            raw_ratio * rollout_weight if raw_ratio is not None else None
        ),
        "gradient_cosine": cosine,
        "cfm_gradient_tensors": cfm_tensors,
        "rollout_gradient_tensors": rollout_tensors,
    }


def summarize_batches(batch_rows, group_names):
    summary = {}
    for name in group_names:
        rows = [row["groups"][name] for row in batch_rows]
        entry = {}
        for key in (
            "cfm_gradient_norm",
            "rollout_gradient_norm_unweighted",
            "rollout_gradient_norm_weighted",
            "raw_rollout_to_cfm_ratio",
            "weighted_rollout_to_cfm_ratio",
            "gradient_cosine",
        ):
            values = [row[key] for row in rows if row[key] is not None]
            entry[f"median_{key}"] = float(np.median(values)) if values else None
            entry[f"values_{key}"] = values
        entry["cfm_has_gradient_all_batches"] = all(
            row["cfm_gradient_tensors"] > 0 for row in rows
        )
        entry["rollout_has_gradient_all_batches"] = all(
            row["rollout_gradient_tensors"] > 0 for row in rows
        )
        summary[name] = entry
    return summary


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-metadata", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=0)
    parser.add_argument("--flowhead-match-rtol", type=float, default=0.02)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("module-wise gradient audit requires a CUDA GPU")
    metadata = json.loads(args.training_metadata.read_text())
    calibration = json.loads(args.calibration.read_text())
    run_args = SimpleNamespace(**metadata["args"])
    if int(run_args.rollout_steps) <= 0:
        raise ValueError("audit metadata must describe an enabled fixed rollout")
    run_args.rollout_step_choices_parsed = list(
        getattr(run_args, "rollout_step_choices_parsed", [])
    )
    batches = args.batches or int(run_args.rollout_calibration_batches)
    if batches != int(calibration["batches"]):
        raise ValueError("audit must use the same number of batches as calibration")

    set_seed(int(run_args.seed))
    device = torch.device("cuda")
    student, _ = load_model(run_args.ckpt_path, run_args.conf_path)
    groups = configure_trainable_modules(
        student,
        int(run_args.transformer_blocks),
        bool(run_args.train_semantic_predictor),
        str(run_args.trainable_scope),
    )
    student.gslm_pipeline.decoder.gradient_checkpointing = bool(
        run_args.gradient_checkpointing
    )
    student.loss_fn.net.grad_checkpointing = bool(
        run_args.rollout_flowhead_checkpointing
    )
    student = student.to(device).train()
    student.gslm_pipeline.ssl_model.eval()

    duration = float(run_args.prefix_sec) + float(run_args.future_sec)
    dataset = ManifestAudioDataset(
        run_args.train_manifest,
        run_args.audio_root,
        int(run_args.sample_rate),
        duration,
        None,
    )
    if len(dataset) < batches * int(run_args.batch_size):
        raise ValueError("not enough training examples for the requested audit")

    ordered_groups = [
        "flowhead",
        "transformer",
        "continuous_input_projection",
        "semantic_embeddings",
        "cfg_embedding",
        "semantic_predictor",
    ]
    ordered_groups = [name for name in ordered_groups if groups.get(name)]
    parameters = []
    group_slices = {}
    for name in ordered_groups:
        start = len(parameters)
        parameters.extend(groups[name])
        group_slices[name] = slice(start, len(parameters))

    flow_generator = torch.Generator(device=device).manual_seed(int(run_args.seed) + 81101)
    rollout_generator = torch.Generator(device=device).manual_seed(int(run_args.seed) + 81102)
    batch_rows = []
    for batch_index in range(batches):
        start = batch_index * int(run_args.batch_size)
        records = [dataset[index] for index in range(start, start + int(run_args.batch_size))]
        utterance_ids = [record[0] for record in records]
        waveforms = torch.stack([record[1] for record in records]).to(device)
        student.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = forward_losses(
                student,
                None,
                waveforms,
                run_args,
                flow_generator,
                rollout_generator=rollout_generator,
            )
        cfm_gradients = torch.autograd.grad(
            losses["cfm"], parameters, retain_graph=True, allow_unused=True
        )
        rollout_gradients = torch.autograd.grad(
            losses["rollout_total"], parameters, allow_unused=True
        )
        row = {
            "batch_index": batch_index,
            "utterance_ids": utterance_ids,
            "cfm_loss": float(losses["cfm"].detach().float().item()),
            "rollout_loss": float(losses["rollout_total"].detach().float().item()),
            "groups": {},
        }
        for name, group_slice in group_slices.items():
            row["groups"][name] = gradient_statistics(
                cfm_gradients[group_slice],
                rollout_gradients[group_slice],
                float(run_args.lambda_rollout),
            )
        batch_rows.append(row)
        del losses, cfm_gradients, rollout_gradients, waveforms
        gc.collect()
        torch.cuda.empty_cache()

    group_summary = summarize_batches(batch_rows, ordered_groups)
    audited_flowhead = group_summary["flowhead"]["median_raw_rollout_to_cfm_ratio"]
    expected_flowhead = float(calibration["median_unweighted_ratio"])
    relative_error = abs(audited_flowhead / expected_flowhead - 1.0)
    flowhead_match = relative_error <= args.flowhead_match_rtol
    payload = {
        "status": "completed" if flowhead_match else "flowhead_reproduction_failed",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "purpose": "pre-training module-wise CFM/rollout gradient audit",
        "system": run_args.system_name,
        "seed": int(run_args.seed),
        "rollout_steps": int(run_args.rollout_steps),
        "rollout_weight": float(run_args.lambda_rollout),
        "target_flowhead_weighted_ratio": float(run_args.target_rollout_grad_ratio),
        "normalization_scope": "FlowHead only",
        "gradient_path": (
            "full-model through FlowHead and upstream conditioning; Mimi/RVQ/decoder frozen"
        ),
        "calibration_reproduction": {
            "expected_median_raw_flowhead_ratio": expected_flowhead,
            "audited_median_raw_flowhead_ratio": audited_flowhead,
            "relative_error": relative_error,
            "relative_tolerance": args.flowhead_match_rtol,
            "pass": flowhead_match,
        },
        "inputs": {
            "training_metadata": str(args.training_metadata.resolve()),
            "training_metadata_sha256": file_sha256(args.training_metadata),
            "calibration": str(args.calibration.resolve()),
            "calibration_sha256": file_sha256(args.calibration),
            "training_manifest": str(Path(run_args.train_manifest).resolve()),
            "training_manifest_sha256": file_sha256(Path(run_args.train_manifest)),
            "base_checkpoint": str(Path(run_args.ckpt_path).resolve()),
            "base_checkpoint_sha256": metadata["base_checkpoint_sha256"],
            "batches": batches,
        },
        "module_summary": group_summary,
        "per_batch": batch_rows,
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
    }
    atomic_json(args.output, payload)
    if not flowhead_match:
        raise RuntimeError(
            f"FlowHead calibration reproduction failed: expected={expected_flowhead} "
            f"audited={audited_flowhead} relative_error={relative_error}"
        )
    print(json.dumps({
        "status": payload["status"],
        "system": payload["system"],
        "seed": payload["seed"],
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
