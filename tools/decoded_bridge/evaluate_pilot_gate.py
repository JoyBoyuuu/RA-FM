#!/usr/bin/env python3
"""Apply the predeclared decoder-feature TCFM pilot gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


LOWER_IS_BETTER = (
    "wavlm_embedding_distance",
    "boundary_mfcc_transition_error",
    "boundary_log_f0_transition_error",
    "boundary_mel_motion_error",
    "boundary_mel_curvature_error",
    "future_mel_motion_error",
    "future_mel_curvature_error",
    "wer",
    "cer",
    "generated_asr_no_speech_prob",
)
HIGHER_IS_BETTER = ("wavlm_cosine_similarity", "generated_asr_avg_logprob")
PRIMARY_ACOUSTIC = (
    "wavlm_embedding_distance",
    "wavlm_cosine_similarity",
    "boundary_mfcc_transition_error",
    "boundary_log_f0_transition_error",
    "boundary_mel_motion_error",
    "boundary_mel_curvature_error",
    "future_mel_motion_error",
    "future_mel_curvature_error",
)


def history_row(path: Path, step: int) -> tuple[dict, dict]:
    payload = json.loads(path.read_text())
    matches = [row for row in payload["history"] if int(row["step"]) == step]
    if len(matches) != 1:
        raise RuntimeError(f"expected one step-{step} row in {path}, got {len(matches)}")
    return payload, matches[0]


def paired_table(baseline_path: Path, candidate_path: Path, iterations: int, seed: int):
    baseline = pd.read_csv(baseline_path).set_index("prompt_id")
    candidate = pd.read_csv(candidate_path).set_index("prompt_id")
    ids = baseline.index.intersection(candidate.index)
    if len(ids) != 256:
        raise RuntimeError(f"pilot gate requires 256 aligned prompts, got {len(ids)}")
    rng = np.random.default_rng(seed)
    rows = []
    for metric in (*LOWER_IS_BETTER, *HIGHER_IS_BETTER):
        if metric not in baseline or metric not in candidate:
            continue
        left = pd.to_numeric(baseline.loc[ids, metric], errors="coerce").to_numpy(float)
        right = pd.to_numeric(candidate.loc[ids, metric], errors="coerce").to_numpy(float)
        valid = np.isfinite(left) & np.isfinite(right)
        gain = left[valid] - right[valid] if metric in LOWER_IS_BETTER else right[valid] - left[valid]
        draws = []
        for start in range(0, iterations, 256):
            count = min(256, iterations - start)
            index = rng.integers(0, len(gain), size=(count, len(gain)))
            draws.append(gain[index].mean(axis=1))
        draws = np.concatenate(draws)
        rows.append(
            {
                "metric": metric,
                "n": len(gain),
                "baseline_mean": float(left[valid].mean()),
                "candidate_mean": float(right[valid].mean()),
                "mean_gain": float(gain.mean()),
                "median_gain": float(np.median(gain)),
                "win_rate": float((gain > 0).mean()),
                "ci_low": float(np.quantile(draws, 0.025)),
                "ci_high": float(np.quantile(draws, 0.975)),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--candidate-metadata", type=Path, required=True)
    parser.add_argument("--baseline-decoded", type=Path, required=True)
    parser.add_argument("--candidate-decoded", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    _, baseline = history_row(args.baseline_summary, args.step)
    candidate_payload, candidate = history_row(args.candidate_summary, args.step)
    metadata = json.loads(args.candidate_metadata.read_text())
    decoded = paired_table(
        args.baseline_decoded, args.candidate_decoded, args.iterations, args.seed
    )
    decoded_map = {row["metric"]: row for row in decoded}
    cfm_degradation = (candidate["valid_cfm"] - baseline["valid_cfm"]) / baseline["valid_cfm"]
    history = candidate_payload["history"]
    auxiliary_start = float(history[0]["valid_decoder_feature_total"])
    auxiliary_end = float(candidate["valid_decoder_feature_total"])
    gradients = [float(row.get("train_decoder_grad_norm", 0.0)) for row in history]
    favorable = [metric for metric in PRIMARY_ACOUSTIC if decoded_map[metric]["mean_gain"] > 0]
    wer_change = decoded_map["wer"]["candidate_mean"] - decoded_map["wer"]["baseline_mean"]
    cer_change = decoded_map["cer"]["candidate_mean"] - decoded_map["cer"]["baseline_mean"]
    no_speech_change = (
        decoded_map["generated_asr_no_speech_prob"]["candidate_mean"]
        - decoded_map["generated_asr_no_speech_prob"]["baseline_mean"]
    )
    checks = {
        "cfm_degradation_le_0p5_percent": bool(cfm_degradation <= 0.005),
        "auxiliary_decreased": bool(auxiliary_end < auxiliary_start),
        "gradient_reaches_flowhead": bool(all(value > 0 and np.isfinite(value) for value in gradients)),
        "mimi_frozen": bool(metadata.get("mimi_frozen") is True),
        "at_least_one_favorable_controlled_acoustic_mean": bool(favorable),
        "no_catastrophic_wer_cer_or_no_speech": bool(
            wer_change <= 0.05 and cer_change <= 0.05 and no_speech_change <= 0.05
        ),
    }
    gate_passed = all(checks.values())
    output = {
        "gate_passed": gate_passed,
        "checks": checks,
        "cfm_relative_degradation": float(cfm_degradation),
        "auxiliary_start": auxiliary_start,
        "auxiliary_end": auxiliary_end,
        "gradient_norms": gradients,
        "favorable_controlled_acoustic_means": favorable,
        "wer_absolute_change": float(wer_change),
        "cer_absolute_change": float(cer_change),
        "no_speech_probability_change": float(no_speech_change),
        "thresholds": {
            "max_relative_cfm_degradation": 0.005,
            "max_absolute_wer_cer_no_speech_degradation": 0.05,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(decoded).to_csv(args.output_dir / "paired_decoded_metrics.csv", index=False)
    (args.output_dir / "pilot_gate.json").write_text(json.dumps(output, indent=2, sort_keys=True))
    with (args.output_dir / "PILOT_GATE.md").open("w") as handle:
        handle.write("# Decoder-Feature TCFM Pilot Gate\n\n")
        handle.write(f"**Decision: {'PASS' if gate_passed else 'STOP'}**\n\n")
        handle.write("| Check | Result |\n|---|---:|\n")
        for name, value in checks.items():
            handle.write(f"| {name} | {'pass' if value else 'fail'} |\n")
        handle.write("\n| Metric | Baseline | Candidate | Gain | 95% CI | Win rate |\n")
        handle.write("|---|---:|---:|---:|---:|---:|\n")
        for row in decoded:
            handle.write(
                f"| {row['metric']} | {row['baseline_mean']:.6g} | {row['candidate_mean']:.6g} | "
                f"{row['mean_gain']:.6g} | [{row['ci_low']:.6g}, {row['ci_high']:.6g}] | "
                f"{row['win_rate']:.2%} |\n"
            )


if __name__ == "__main__":
    main()
