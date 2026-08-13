#!/usr/bin/env python3
"""Formal Scale-L hierarchical paired inference with Holm correction."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


COMMON_METRICS = (
    "future_mel_motion_error",
    "future_mel_curvature_error",
    "future_energy_movement_error",
    "boundary_mel_motion_error",
    "wavlm_cosine_similarity",
)
COMPARISONS = (
    ("C1_FULL_TCFM", "C0_FULL_CFM"),
    ("R1_IA2", "C1_FULL_TCFM"),
    ("R3_IA8", "C1_FULL_TCFM"),
)
HIGHER_BETTER = {"wavlm_cosine_similarity"}


def load_groups(root: Path):
    groups = defaultdict(list)
    for path in sorted(root.rglob("per_sample_metrics.csv")):
        protocol, system, seed_dir, split = path.relative_to(root).parts[:4]
        with path.open(newline="") as handle:
            groups[(protocol, system, int(seed_dir.removeprefix("seed_")), split)].extend(
                csv.DictReader(handle)
            )
    return groups


def holm_adjust(rows):
    ordered = sorted(range(len(rows)), key=lambda index: rows[index]["p_value_two_sided"])
    running = 0.0
    total = len(rows)
    for rank, index in enumerate(ordered):
        adjusted = min(1.0, (total - rank) * rows[index]["p_value_two_sided"])
        running = max(running, adjusted)
        rows[index]["holm_adjusted_p"] = running
        rows[index]["holm_significant_0.05"] = running < 0.05


def hierarchical_result(seed_differences, candidate_seed_means, control_seed_means, draws, rng):
    prompt_bootstrap = np.column_stack([
        values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
        for values in seed_differences
    ])
    selected = rng.integers(0, len(seed_differences), size=(draws, len(seed_differences)))
    bootstrap = np.take_along_axis(prompt_bootstrap, selected, axis=1).mean(axis=1)
    effect = float(np.mean([values.mean() for values in seed_differences]))
    p_value = min(1.0, 2.0 * min(float(np.mean(bootstrap <= 0)), float(np.mean(bootstrap >= 0))))
    control_mean = float(np.mean(control_seed_means))
    return {
        "candidate_mean_over_seeds": float(np.mean(candidate_seed_means)),
        "control_mean_over_seeds": control_mean,
        "mean_seed_effect_candidate_minus_control": effect,
        "relative_effect_percent": float(100.0 * (np.mean(candidate_seed_means) / control_mean - 1.0)),
        "per_seed_effects": [float(values.mean()) for values in seed_differences],
        "winning_seeds_candidate_higher": int(sum(values.mean() > 0 for values in seed_differences)),
        "hierarchical_ci95": [float(value) for value in np.quantile(bootstrap, [0.025, 0.975])],
        "p_value_two_sided": p_value,
        "bootstrap_draws": draws,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    args = parser.parse_args()
    groups = load_groups(args.input_root)
    expected = {"test_clean": 859, "test_other": 784}
    protocols = ("oracle_semantic", "open_ended")
    systems = ("C0_FULL_CFM", "C1_FULL_TCFM", "R1_IA2", "R3_IA8")
    for protocol in protocols:
        for system in systems:
            for seed in (42, 1234, 2026):
                for split, count in expected.items():
                    rows = groups[(protocol, system, seed, split)]
                    if len(rows) != count or len({row["prompt_id"] for row in rows}) != count:
                        raise ValueError(
                            f"{protocol}/{system}/seed={seed}/{split}: expected {count} unique rows, found {len(rows)}"
                        )
    results = {}
    family_rows = defaultdict(list)
    rng = np.random.default_rng(20260804)
    for protocol in protocols:
        semantic_metric = "oracle_semantic_wer" if protocol == "oracle_semantic" else "suffix_reference_wer"
        metrics = (*COMMON_METRICS, semantic_metric)
        for split in expected:
            result_rows = []
            for candidate_system, control_system in COMPARISONS:
                for metric in metrics:
                    differences = []
                    candidate_means = []
                    control_means = []
                    for seed in (42, 1234, 2026):
                        candidate = {row["prompt_id"]: row for row in groups[(protocol, candidate_system, seed, split)]}
                        control = {row["prompt_id"]: row for row in groups[(protocol, control_system, seed, split)]}
                        if candidate.keys() != control.keys():
                            raise ValueError(f"unmatched prompts: {protocol}/{split}/{candidate_system}/seed={seed}")
                        candidate_values = np.asarray([float(candidate[key][metric]) for key in candidate])
                        control_values = np.asarray([float(control[key][metric]) for key in candidate])
                        if not np.isfinite(candidate_values).all() or not np.isfinite(control_values).all():
                            raise ValueError(f"nonfinite {metric}: {protocol}/{split}/{candidate_system}/seed={seed}")
                        differences.append(candidate_values - control_values)
                        candidate_means.append(float(candidate_values.mean()))
                        control_means.append(float(control_values.mean()))
                    row = {
                        "protocol": protocol, "split": split,
                        "candidate": candidate_system, "control": control_system,
                        "metric": metric,
                        "higher_is_better": metric in HIGHER_BETTER,
                        **hierarchical_result(
                            differences, candidate_means, control_means,
                            args.bootstrap_draws, rng,
                        ),
                    }
                    row["improvement_direction"] = (
                        row["mean_seed_effect_candidate_minus_control"] > 0
                        if row["higher_is_better"]
                        else row["mean_seed_effect_candidate_minus_control"] < 0
                    )
                    result_rows.append(row)
            holm_adjust(result_rows)
            results.setdefault(protocol, {})[split] = result_rows
    payload = {
        "status": "completed", "training_seeds": [42, 1234, 2026],
        "checkpoint_step": 20000, "matched_inference_seed_base": 1729,
        "bootstrap_draws": args.bootstrap_draws,
        "multiplicity": "Holm correction within each protocol/split over 3 comparisons x 6 main metrics",
        "open_ended_wer_interpretation": "agreement with one recorded suffix, not open-ended intelligibility",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(args.output)
    print(json.dumps({"status": "completed", "families": 4}))


if __name__ == "__main__":
    main()
