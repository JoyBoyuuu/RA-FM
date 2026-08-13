#!/usr/bin/env python3
"""Apply the pre-declared DistTCFM oracle-semantic pilot gate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


BASE = "C1_tcfm"
CANDIDATES = ("M3_meanvar_10pct", "E3_energy_10pct")
SEEDS = (42, 1234, 2026)
SPLITS = ("test_clean", "test_other")
PRIMARY_LOWER = (
    "wavlm_future_feature_l1",
    "wavlm_future_feature_rmse",
    "wavlm_future_feature_cosine_distance",
)
INDEPENDENT_LOWER = (
    "wavlm_future_motion_l1",
    "wavlm_future_curvature_l1",
    "boundary_200ms_wavlm_transition_l1_error",
    "boundary_500ms_wavlm_transition_l1_error",
    "emotion2vec_future_cosine_distance",
    "emotion2vec_future_rmse",
)
GUARDRAILS = {
    "speaker_similarity": ("higher", 0.005),
    "speaker_1p0s_final_minus_initial": ("higher", 0.005),
    "oracle_semantic_wer": ("lower", 0.01),
    "oracle_semantic_cer": ("lower", 0.01),
    "semantic_q0_frame_agreement": ("higher", 0.005),
    "semantic_q0_dtw_agreement": ("higher", 0.005),
}


def paired_effects(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["prompt_id", "split", "inference_seed", "training_seed"]
    base = frame[frame.method == BASE]
    metrics = (*PRIMARY_LOWER, *INDEPENDENT_LOWER, *GUARDRAILS)
    rows = []
    for method in CANDIDATES:
        for seed in SEEDS:
            for split in SPLITS:
                candidate = frame[
                    (frame.method == method)
                    & (frame.training_seed == seed)
                    & (frame.split == split)
                ]
                baseline = base[(base.training_seed == seed) & (base.split == split)]
                merged = candidate.merge(baseline, on=keys, suffixes=("_candidate", "_c1"), validate="one_to_one")
                if len(merged) != 128:
                    raise ValueError(f"expected 128 pairs for {method}/{seed}/{split}, got {len(merged)}")
                for metric in metrics:
                    left = pd.to_numeric(merged[f"{metric}_candidate"], errors="coerce")
                    right = pd.to_numeric(merged[f"{metric}_c1"], errors="coerce")
                    valid = left.notna() & right.notna()
                    if not valid.any():
                        raise ValueError(f"missing paired metric {metric} for {method}/{seed}/{split}")
                    delta = (left[valid] - right[valid]).to_numpy(float)
                    rows.append(
                        {
                            "method": method,
                            "training_seed": seed,
                            "split": split,
                            "metric": metric,
                            "n_pairs": len(delta),
                            "mean_candidate_minus_c1": float(delta.mean()),
                            "median_candidate_minus_c1": float(np.median(delta)),
                            "candidate_win_rate_lower": float((delta < 0).mean()),
                        }
                    )
    return pd.DataFrame(rows)


def effects_for(effects: pd.DataFrame, method: str, metric: str) -> np.ndarray:
    selected = effects[(effects.method == method) & (effects.metric == metric)]
    if len(selected) != len(SEEDS) * len(SPLITS):
        raise ValueError(f"incomplete effects for {method}/{metric}")
    return selected.mean_candidate_minus_c1.to_numpy(float)


def rvq_gate(results_dir: Path, method: str) -> dict:
    frame = pd.read_csv(results_dir / "rvq_survival/per_sample_rvq_survival.csv")
    selected = frame[frame.method == method]
    rows = []
    for seed in SEEDS:
        for split in SPLITS:
            part = selected[(selected.training_seed == seed) & (selected.split == split)]
            if len(part) != 128:
                raise ValueError(f"expected 128 RVQ pairs for {method}/{seed}/{split}")
            rows.append(
                {
                    "training_seed": seed,
                    "split": split,
                    "reference_agreement_delta": float(part.reference_agreement_delta.mean()),
                    "changed_any_code_rate": float(part.changed_any_code_rate.mean()),
                    "target_consistent_change_rate": float(part.target_consistent_change_rate.mean()),
                    "target_inconsistent_change_rate": float(part.target_inconsistent_change_rate.mean()),
                    "incorrect_code_corrected": float(part.incorrect_code_corrected.mean()),
                    "correct_code_corrupted": float(part.correct_code_corrupted.mean()),
                }
            )
    agreement_positive = all(row["reference_agreement_delta"] > 0 for row in rows)
    net_desired_positive = all(
        row["target_consistent_change_rate"] > row["target_inconsistent_change_rate"]
        for row in rows
    )
    changes_observed = all(row["changed_any_code_rate"] > 0 for row in rows)
    return {
        "passed": changes_observed and (agreement_positive or net_desired_positive),
        "agreement_positive_all_seed_splits": agreement_positive,
        "net_desired_changes_all_seed_splits": net_desired_positive,
        "changes_observed_all_seed_splits": changes_observed,
        "seed_split_results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.results_dir / "per_sample_calibrated.csv")
    required_methods = {"C0_cfm", BASE, *CANDIDATES}
    if set(frame.method) != required_methods or len(frame) != 4 * 3 * 2 * 128:
        raise ValueError(f"unexpected oracle pilot matrix: rows={len(frame)} methods={set(frame.method)}")
    effects = paired_effects(frame)
    effects.to_csv(args.results_dir / "paired_seed_split_vs_c1.csv", index=False)

    decisions = {}
    for method in CANDIDATES:
        primary_consistent = [
            metric for metric in PRIMARY_LOWER if np.all(effects_for(effects, method, metric) < 0)
        ]
        independent_consistent = [
            metric for metric in INDEPENDENT_LOWER if np.all(effects_for(effects, method, metric) < 0)
        ]
        guardrail_results = {}
        for metric, (direction, tolerance) in GUARDRAILS.items():
            values = effects_for(effects, method, metric)
            passed = bool(
                np.all(values >= -tolerance)
                if direction == "higher"
                else np.all(values <= tolerance)
            )
            guardrail_results[metric] = {
                "passed": passed,
                "direction": direction,
                "absolute_tolerance": tolerance,
                "seed_split_deltas": values.tolist(),
            }
        rvq = rvq_gate(args.results_dir, method)
        passed = bool(
            primary_consistent
            and independent_consistent
            and all(row["passed"] for row in guardrail_results.values())
            and rvq["passed"]
        )
        decisions[method] = {
            "passed": passed,
            "primary_metrics_improved_all_seeds_both_splits": primary_consistent,
            "independent_metrics_improved_all_seeds_both_splits": independent_consistent,
            "guardrails": guardrail_results,
            "rvq_survival": rvq,
        }

    report = {
        "status": "completed",
        "base_method": BASE,
        "samples": len(frame),
        "protocol": {
            "primary": list(PRIMARY_LOWER),
            "independent": list(INDEPENDENT_LOWER),
            "guardrails": GUARDRAILS,
            "pass_rule": "at least one primary and one independent metric improve for every seed on both splits; every guardrail passes; RVQ changes occur and either reference agreement or desired-change balance improves on every seed/split",
        },
        "decisions": decisions,
        "full_scale_candidates": [method for method, value in decisions.items() if value["passed"]],
    }
    temporary = args.results_dir / f".oracle_pilot_gate.json.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True))
    os.replace(temporary, args.results_dir / "oracle_pilot_gate.json")
    lines = [
        "# DistTCFM oracle-semantic pilot gate",
        "",
        f"Rows: {len(frame)} (4 systems × 3 training seeds × 2 splits × 128 prompts).",
        "",
    ]
    for method, decision in decisions.items():
        lines.extend(
            [
                f"## {method}: {'PASS' if decision['passed'] else 'STOP/REDESIGN'}",
                "",
                "Primary consistent: " + (", ".join(decision["primary_metrics_improved_all_seeds_both_splits"]) or "none"),
                "",
                "Independent consistent: " + (", ".join(decision["independent_metrics_improved_all_seeds_both_splits"]) or "none"),
                "",
                f"RVQ survival: {'pass' if decision['rvq_survival']['passed'] else 'fail'}.",
                "",
            ]
        )
    (args.results_dir / "ORACLE_PILOT_REPORT.md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
