#!/usr/bin/env python3
"""Secondary paired inference, depth data and training guardrails for the final supplement."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


SYSTEMS = ("C0_FULL_CFM", "C1_FULL_TCFM", "R1_IA2", "R2_IA4", "R3_IA8", "R1_IA2_SHARED", "R3_IA8_SHARED")
COMPARISONS = (
    ("C1_FULL_TCFM", "C0_FULL_CFM"), ("R1_IA2", "C1_FULL_TCFM"),
    ("R2_IA4", "C1_FULL_TCFM"), ("R3_IA8", "C1_FULL_TCFM"),
    ("R2_IA4", "R1_IA2"), ("R2_IA4", "R3_IA8"),
    ("R1_IA2_SHARED", "C1_FULL_TCFM"), ("R3_IA8_SHARED", "C1_FULL_TCFM"),
)
FAMILIES = {
    "secondary_acoustic": (
        "future_f0_movement_error", "boundary_mel_motion_error",
        "boundary_mel_curvature_error", "boundary_energy_transition_error",
    ),
    "semantic_intelligibility": ("wer", "cer", "transcript_length_ratio", "asr_failure"),
    "speaker_boundary": (
        "wavlm_embedding_distance", "wavlm_cosine_similarity", "boundary_mfcc_jump",
        "boundary_mfcc_transition_error", "boundary_energy_jump",
    ),
    "recorded_temporal": (
        "future_mel_motion_error", "future_mel_curvature_error",
        "future_energy_movement_error", "boundary_mel_motion_error",
    ),
}
HIGHER_BETTER = {"wavlm_cosine_similarity"}


def protocol(row):
    return "oracle_semantic" if row["conditioning_protocol"] == "fixed_future_semantics" else "open_ended"


def split(row):
    value = row.get("dataset_split", "")
    return "test_clean" if "test_clean" in value else "test_other" if "test_other" in value else None


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_value_two_sided"])
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[index]["p_value_two_sided"]))
        rows[index]["holm_adjusted_p"] = running
        rows[index]["holm_significant_0.05"] = running < 0.05


def infer(differences, candidate_means, control_means, draws, rng):
    per_seed = []
    for values in differences:
        per_seed.append(values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1))
    matrix = np.column_stack(per_seed)
    chosen = rng.integers(0, len(per_seed), size=(draws, len(per_seed)))
    boot = np.take_along_axis(matrix, chosen, axis=1).mean(1)
    effect = float(np.mean([values.mean() for values in differences]))
    p = min(1.0, 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0))))
    control = float(np.mean(control_means))
    return {
        "candidate_mean_over_seeds": float(np.mean(candidate_means)),
        "control_mean_over_seeds": control,
        "mean_seed_effect_candidate_minus_control": effect,
        "relative_effect_percent": float(100 * (np.mean(candidate_means) / control - 1)) if control else None,
        "per_seed_effects": [float(values.mean()) for values in differences],
        "hierarchical_ci95": [float(value) for value in np.quantile(boot, (0.025, 0.975))],
        "p_value_two_sided": p,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, action="append", required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    args = parser.parse_args()
    groups = defaultdict(dict)
    for root in args.input_root:
        for path in root.rglob("per_sample_metrics.csv"):
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    data_split = split(row)
                    if row.get("method") not in SYSTEMS or data_split is None:
                        continue
                    key = (protocol(row), row["method"], int(row["training_seed"]), data_split)
                    groups[key][row["prompt_id"]] = row
    expected = {"test_clean": 859, "test_other": 784}
    for proto in ("oracle_semantic", "open_ended"):
        for system in SYSTEMS:
            for seed in (42, 1234, 2026):
                for data_split, count in expected.items():
                    found = len(groups[(proto, system, seed, data_split)])
                    if found != count:
                        raise ValueError(f"{proto}/{system}/{seed}/{data_split}: {found} != {count}")
    rng = np.random.default_rng(20260805)
    results = []
    for proto in ("oracle_semantic", "open_ended"):
        for data_split in expected:
            for family, metrics in FAMILIES.items():
                family_rows = []
                for candidate, control in COMPARISONS:
                    for metric in metrics:
                        differences, candidate_means, control_means = [], [], []
                        for seed in (42, 1234, 2026):
                            left = groups[(proto, candidate, seed, data_split)]
                            right = groups[(proto, control, seed, data_split)]
                            ids = sorted(left.keys() & right.keys())
                            pairs = [(float(left[i][metric]), float(right[i][metric])) for i in ids
                                     if left[i].get(metric, "") not in ("", None) and right[i].get(metric, "") not in ("", None)]
                            pairs = [(a, b) for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
                            if not pairs:
                                raise ValueError(f"no finite pairs: {proto}/{data_split}/{candidate}/{metric}/{seed}")
                            a = np.asarray([pair[0] for pair in pairs]); b = np.asarray([pair[1] for pair in pairs])
                            differences.append(a - b); candidate_means.append(float(a.mean())); control_means.append(float(b.mean()))
                        row = {"protocol": proto, "split": data_split, "family": family,
                               "candidate": candidate, "control": control, "metric": metric,
                               "higher_is_better": metric in HIGHER_BETTER,
                               **infer(differences, candidate_means, control_means, args.bootstrap_draws, rng)}
                        row["improvement_direction"] = row["mean_seed_effect_candidate_minus_control"] > 0 if row["higher_is_better"] else row["mean_seed_effect_candidate_minus_control"] < 0
                        family_rows.append(row)
                holm(family_rows); results.extend(family_rows)
    training = []
    old = {"C0_FULL_CFM", "C1_FULL_TCFM", "R1_IA2", "R3_IA8"}
    for system in SYSTEMS:
        root = args.project / "outputs/iatcfm" / ("scale_l" if system in old else "supplement_scale_l")
        for seed in (42, 1234, 2026):
            last = json.loads((root / system / f"seed_{seed}/history.json").read_text())[-1]
            training.append({"system": system, "seed": seed, "step": last["step"],
                             "valid_cfm": last["valid_cfm"], "valid_semantic_ce": last["valid_semantic_ce"],
                             "semantic_token_perplexity": math.exp(last["valid_semantic_ce"])})
    payload = {
        "status": "completed", "bootstrap_draws": args.bootstrap_draws,
        "multiplicity": "Holm correction separately within protocol/split/secondary family; primary family remains frozen",
        "results": results, "training_guardrails": training,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps({"status": "completed", "comparisons": len(results)}))


if __name__ == "__main__":
    main()
