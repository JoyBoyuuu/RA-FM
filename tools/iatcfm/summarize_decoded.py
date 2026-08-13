#!/usr/bin/env python3
"""Aggregate paired IA-TCFM decoded dev-audit outcomes across three seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


LOWER = (
    "boundary_mel_motion_error",
    "future_mel_motion_error",
    "boundary_mfcc_transition_error",
    "boundary_mel_curvature_error",
    "future_mel_curvature_error",
    "future_energy_movement_error",
    "oracle_semantic_wer",
    "wavlm_embedding_distance",
)
HIGHER = ("wavlm_cosine_similarity",)
PRIMARY = ("boundary_mel_motion_error", "future_mel_motion_error")
INDEPENDENT = (
    "boundary_mfcc_transition_error",
    "boundary_mel_curvature_error",
    "future_mel_curvature_error",
    "future_energy_movement_error",
)


def load_rows(root: Path):
    output = defaultdict(list)
    for path in sorted(root.rglob("per_sample_metrics.csv")):
        parts = path.relative_to(root).parts
        comparison, role, seed_dir = parts[:3]
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                output[(comparison, role, int(seed_dir.removeprefix("seed_")))].append(row)
    return output


def number(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--jobs-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.jobs_metadata.read_text())
    candidates = metadata["decoded_candidates"]
    if not candidates:
        payload = {
            "status": "stopped_at_rollout_gate",
            "decoded_candidates": [],
            "conclusion": "No IA-TCFM system passed the independent three-seed rollout gate.",
        }
    else:
        groups = load_rows(args.input_root)
        systems = {}
        for comparison in candidates:
            seed_results = {}
            for seed in (42, 1234, 2026):
                candidate = groups[(comparison, "candidate", seed)]
                control = groups[(comparison, "control", seed)]
                if len(candidate) != 128 or len(control) != 128:
                    raise ValueError(
                        f"{comparison} seed={seed}: expected 128+128 rows, "
                        f"found {len(candidate)}+{len(control)}"
                    )
                candidate_by_id = {row["prompt_id"]: row for row in candidate}
                control_by_id = {row["prompt_id"]: row for row in control}
                if candidate_by_id.keys() != control_by_id.keys():
                    raise ValueError(f"unmatched prompts for {comparison} seed={seed}")
                deltas = {}
                for metric in (*LOWER, *HIGHER):
                    paired = []
                    for prompt_id in candidate_by_id:
                        left = number(candidate_by_id[prompt_id], metric)
                        right = number(control_by_id[prompt_id], metric)
                        if left is not None and right is not None:
                            paired.append(left - right)
                    if not paired or not all(math.isfinite(value) for value in paired):
                        raise ValueError(f"missing/nonfinite {metric} for {comparison} seed={seed}")
                    deltas[metric] = {
                        "candidate_minus_control_mean": statistics.mean(paired),
                        "candidate_minus_control_median": statistics.median(paired),
                        "pairs": len(paired),
                    }
                seed_results[str(seed)] = deltas
            improves_all_seeds = {
                metric: all(
                    seed_results[str(seed)][metric]["candidate_minus_control_mean"] < 0
                    for seed in (42, 1234, 2026)
                )
                for metric in LOWER
            }
            improves_all_seeds.update({
                metric: all(
                    seed_results[str(seed)][metric]["candidate_minus_control_mean"] > 0
                    for seed in (42, 1234, 2026)
                )
                for metric in HIGHER
            })
            semantic_guardrail = all(
                seed_results[str(seed)]["oracle_semantic_wer"]["candidate_minus_control_mean"] <= 0.02
                for seed in (42, 1234, 2026)
            )
            speaker_guardrail = all(
                seed_results[str(seed)]["wavlm_cosine_similarity"]["candidate_minus_control_mean"] >= -0.005
                for seed in (42, 1234, 2026)
            )
            systems[comparison] = {
                "per_seed_paired_deltas": seed_results,
                "improves_all_seeds": improves_all_seeds,
                "primary_support": any(improves_all_seeds[key] for key in PRIMARY),
                "independent_support": any(improves_all_seeds[key] for key in INDEPENDENT),
                "semantic_guardrail": semantic_guardrail,
                "speaker_guardrail": speaker_guardrail,
                "decoded_gate_pass": (
                    any(improves_all_seeds[key] for key in PRIMARY)
                    and any(improves_all_seeds[key] for key in INDEPENDENT)
                    and semantic_guardrail and speaker_guardrail
                ),
            }
        payload = {
            "status": "completed",
            "protocol": "oracle semantic paired dev-audit, Euler-32, one matched inference draw",
            "primary_rule": "one temporal primary improves in all seeds",
            "support_rule": "one independent decoded temporal metric improves in all seeds",
            "guardrails": {"semantic_wer_tolerance": 0.02, "speaker_cosine_tolerance": -0.005},
            "decoded_candidates": candidates,
            "systems": systems,
            "passing_systems": [name for name, result in systems.items() if result["decoded_gate_pass"]],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(args.output)
    print(json.dumps({"status": payload["status"]}, sort_keys=True))


if __name__ == "__main__":
    main()
