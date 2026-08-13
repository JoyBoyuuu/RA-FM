#!/usr/bin/env python3
"""Apply the preregistered Scale-M paired decoded gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = (
    "future_mel_motion_error",
    "future_mel_curvature_error",
    "future_energy_movement_error",
    "boundary_mel_motion_error",
    "boundary_mfcc_transition_error",
    "wavlm_cosine_similarity",
    "wavlm_embedding_distance",
    "oracle_semantic_wer",
    "oracle_semantic_cer",
)
TEMPORAL = (
    "future_mel_motion_error",
    "future_mel_curvature_error",
    "future_energy_movement_error",
)


def load_groups(root: Path):
    groups = defaultdict(list)
    for path in sorted(root.rglob("per_sample_metrics.csv")):
        comparison, role, seed_dir = path.relative_to(root).parts[:3]
        with path.open(newline="") as handle:
            groups[(comparison, role, int(seed_dir.removeprefix("seed_")))].extend(
                csv.DictReader(handle)
            )
    return groups


def paired_result(candidate, control, metric, rng, draws):
    left = {row["prompt_id"]: row for row in candidate}
    right = {row["prompt_id"]: row for row in control}
    if left.keys() != right.keys() or len(left) != 128:
        raise ValueError(f"{metric}: decoded prompts are not a matched 128-item set")
    candidate_values = np.asarray([float(left[key][metric]) for key in left])
    control_values = np.asarray([float(right[key][metric]) for key in left])
    difference = candidate_values - control_values
    if not np.isfinite(candidate_values).all() or not np.isfinite(control_values).all():
        raise ValueError(f"{metric}: non-finite decoded metric")
    bootstrap = difference[
        rng.integers(0, len(difference), size=(draws, len(difference)))
    ].mean(axis=1)
    return {
        "candidate_mean": float(candidate_values.mean()),
        "control_mean": float(control_values.mean()),
        "candidate_minus_control_mean": float(difference.mean()),
        "relative_delta_percent": float(100.0 * (candidate_values.mean() / control_values.mean() - 1.0)),
        "paired_ci95": [float(value) for value in np.quantile(bootstrap, [0.025, 0.975])],
        "pairs": len(difference),
    }


def scale_s_boundary_reference(root: Path, systems):
    groups = load_groups(root)
    output = {}
    for system in systems:
        values = []
        for seed in (42, 1234, 2026):
            result = paired_result(
                groups[(system, "candidate", seed)],
                groups[(system, "control", seed)],
                "boundary_mfcc_transition_error",
                np.random.default_rng(0),
                10,
            )
            values.append(result["relative_delta_percent"])
        output[system] = float(np.mean(values))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--jobs-metadata", type=Path, required=True)
    parser.add_argument("--scale-s-root", type=Path, required=True)
    parser.add_argument("--training-guardrails", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--speaker-cosine-tolerance", type=float, default=-0.005)
    parser.add_argument("--wer-tolerance", type=float, default=0.02)
    parser.add_argument("--cer-tolerance", type=float, default=0.01)
    args = parser.parse_args()
    jobs = json.loads(args.jobs_metadata.read_text())
    candidates = list(jobs["decoded_candidates"])
    training = json.loads(args.training_guardrails.read_text())
    if not candidates:
        payload = {
            "status": "stopped_at_rollout_gate",
            "decoded_candidates": [],
            "scale_m_passing_systems": [],
        }
    else:
        groups = load_groups(args.input_root)
        scale_s = scale_s_boundary_reference(args.scale_s_root, candidates)
        systems = {}
        for system_index, system in enumerate(candidates):
            seeds = {}
            for seed_index, seed in enumerate((42, 1234, 2026)):
                candidate = groups[(system, "candidate", seed)]
                control = groups[(system, "control", seed)]
                if len(candidate) != 128 or len(control) != 128:
                    raise ValueError(
                        f"{system} seed={seed}: expected 128+128 decoded rows, "
                        f"found {len(candidate)}+{len(control)}"
                    )
                seeds[str(seed)] = {
                    metric: paired_result(
                        candidate,
                        control,
                        metric,
                        np.random.default_rng(20260803 + system_index * 100 + seed_index * 10 + metric_index),
                        args.bootstrap_draws,
                    )
                    for metric_index, metric in enumerate(METRICS)
                }
            temporal_ci = {
                metric: all(
                    seeds[str(seed)][metric]["candidate_minus_control_mean"] < 0
                    and seeds[str(seed)][metric]["paired_ci95"][1] < 0
                    for seed in (42, 1234, 2026)
                )
                for metric in TEMPORAL
            }
            speaker_pass = all(
                seeds[str(seed)]["wavlm_cosine_similarity"]["candidate_minus_control_mean"]
                >= args.speaker_cosine_tolerance
                for seed in (42, 1234, 2026)
            )
            semantic_pass = all(
                seeds[str(seed)][metric]["candidate_minus_control_mean"] <= tolerance
                and seeds[str(seed)][metric]["paired_ci95"][0] <= 0
                for seed in (42, 1234, 2026)
                for metric, tolerance in (
                    ("oracle_semantic_wer", args.wer_tolerance),
                    ("oracle_semantic_cer", args.cer_tolerance),
                )
            )
            boundary_scale_m = float(np.mean([
                seeds[str(seed)]["boundary_mfcc_transition_error"]["relative_delta_percent"]
                for seed in (42, 1234, 2026)
            ]))
            boundary_pass = boundary_scale_m <= scale_s[system]
            training_pass = training["systems"][system]["training_guardrail_pass"]
            systems[system] = {
                "seeds": seeds,
                "temporal_ci_excludes_zero_all_seeds": temporal_ci,
                "temporal_gate_pass": sum(temporal_ci.values()) >= 2,
                "speaker_guardrail_pass": speaker_pass,
                "semantic_guardrail_pass": semantic_pass,
                "boundary_mfcc_relative_delta_percent_mean": boundary_scale_m,
                "scale_s_boundary_mfcc_relative_delta_percent_mean": scale_s[system],
                "boundary_guardrail_pass": boundary_pass,
                "training_guardrail_pass": training_pass,
                "scale_m_gate_pass": (
                    sum(temporal_ci.values()) >= 2
                    and speaker_pass and semantic_pass and boundary_pass and training_pass
                ),
            }
        payload = {
            "status": "completed",
            "protocol": "oracle semantic paired dev-audit; Euler-32; matched prompts/noise",
            "bootstrap_draws": args.bootstrap_draws,
            "gate": {
                "temporal": "at least two of three metrics improve with paired CI<0 in every seed",
                "speaker_cosine_absolute_tolerance": args.speaker_cosine_tolerance,
                "wer_absolute_tolerance": args.wer_tolerance,
                "cer_absolute_tolerance": args.cer_tolerance,
                "boundary": "mean relative MFCC transition degradation no worse than Scale S",
                "training": "finite; CFM <=10% and semantic CE <=0.05 degradation",
            },
            "decoded_candidates": candidates,
            "systems": systems,
            "scale_m_passing_systems": [
                system for system, result in systems.items() if result["scale_m_gate_pass"]
            ],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(args.output)
    print(json.dumps({"status": payload["status"], "passing": payload.get("scale_m_passing_systems", [])}))


if __name__ == "__main__":
    main()
