#!/usr/bin/env python3
"""Three-seed controlled TCFM-versus-CFM+drift decoded comparison."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.latent_analysis.analysis_statistics import holm_adjust

SEEDS = (42, 1234, 2026)
SPLITS = ("clean", "other")
METRICS = {
    "wavlm_embedding_distance": "lower",
    "wavlm_cosine_similarity": "higher",
    "boundary_mfcc_transition_error": "lower",
    "boundary_log_f0_transition_error": "lower",
    "boundary_voiced_unvoiced_mismatch": "lower",
    "boundary_mel_motion_error": "lower",
    "boundary_mel_curvature_error": "lower",
    "boundary_energy_transition_error": "lower",
    "future_mel_motion_error": "lower",
    "future_mel_curvature_error": "lower",
    "future_f0_movement_error": "lower",
    "future_energy_movement_error": "lower",
    "wer": "lower",
    "cer": "lower",
    "generated_asr_avg_logprob": "higher",
    "generated_asr_no_speech_prob": "lower",
    "generated_asr_adjacent_repetition_ratio": "lower",
}
PRIMARY = {
    "wavlm_embedding_distance",
    "wavlm_cosine_similarity",
    "boundary_mfcc_transition_error",
    "boundary_log_f0_transition_error",
    "boundary_mel_motion_error",
    "boundary_mel_curvature_error",
    "future_mel_motion_error",
    "future_mel_curvature_error",
}


def read_index(path: Path) -> dict[str, dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["prompt_id"]: row for row in rows}


def number(row: dict, key: str):
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def paired(baseline: dict, candidate: dict, metric: str, direction: str) -> np.ndarray:
    values = []
    for sample_id in sorted(set(baseline) & set(candidate)):
        left = number(baseline[sample_id], metric)
        right = number(candidate[sample_id], metric)
        if left is None or right is None:
            continue
        values.append(left - right if direction == "lower" else right - left)
    return np.asarray(values, dtype=np.float64)


def hierarchical(arrays: list[np.ndarray], iterations: int, seed: int):
    rng = np.random.default_rng(seed)
    per_seed = np.asarray([values.mean() for values in arrays])
    seed_draws = []
    for values in arrays:
        chunks = []
        for start in range(0, iterations, 256):
            count = min(256, iterations - start)
            indices = rng.integers(0, len(values), size=(count, len(values)))
            chunks.append(values[indices].mean(axis=1))
        seed_draws.append(np.concatenate(chunks))
    seed_draws = np.stack(seed_draws)
    sampled_seeds = rng.integers(0, len(arrays), size=(iterations, len(arrays)))
    columns = np.arange(iterations)[:, None]
    draws = seed_draws[sampled_seeds, columns].mean(axis=1)
    p_value = min(1.0, 2.0 * min(float((draws <= 0).mean()), float((draws >= 0).mean())))
    seed_win_rates = np.asarray([(values > 0).mean() for values in arrays])
    seed_medians = np.asarray([np.median(values) for values in arrays])
    seed_stds = np.asarray([values.std(ddof=1) for values in arrays])
    seed_p90 = np.asarray([np.quantile(values, 0.9) for values in arrays])
    seed_worst10 = np.asarray(
        [np.sort(values)[: max(1, math.ceil(0.1 * len(values)))].mean() for values in arrays]
    )
    seed_dz = np.divide(
        per_seed,
        seed_stds,
        out=np.zeros_like(per_seed),
        where=seed_stds > 0,
    )
    return {
        "mean_seed_effect": float(per_seed.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "bootstrap_p": p_value,
        "winning_seeds": int((per_seed > 0).sum()),
        "mean_seed_win_rate": float(seed_win_rates.mean()),
        "mean_seed_median_gain": float(seed_medians.mean()),
        "mean_seed_standard_deviation": float(seed_stds.mean()),
        "mean_seed_p90_gain": float(seed_p90.mean()),
        "mean_seed_worst_10pct_gain": float(seed_worst10.mean()),
        "mean_seed_cohen_dz": float(seed_dz.mean()),
        "seed_42": float(per_seed[0]),
        "seed_1234": float(per_seed[1]),
        "seed_2026": float(per_seed[2]),
    }


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path)
    parser.add_argument("--candidate-method", default="tcfm")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    rows = []
    per_seed_rows = []
    for split_index, split in enumerate(SPLITS):
        for metric_index, (metric, direction) in enumerate(METRICS.items()):
            arrays = []
            for training_seed in SEEDS:
                baseline = read_index(
                    args.result_root
                    / f"controlled_evaluation/{split}/seed_{training_seed}_cfm_drift/per_sample_metrics.csv"
                )
                if args.candidate_root is None:
                    candidate_path = (
                        args.source_root
                        / f"controlled_intelligibility/{split}/seed_{training_seed}_tcfm/per_sample_metrics.csv"
                    )
                else:
                    candidate_path = (
                        args.candidate_root
                        / f"{split}/seed_{training_seed}_{args.candidate_method}/per_sample_metrics.csv"
                    )
                candidate = read_index(candidate_path)
                values = paired(baseline, candidate, metric, direction)
                if not len(values):
                    raise RuntimeError(f"no paired values: {split} seed={training_seed} metric={metric}")
                arrays.append(values)
                per_seed_rows.append(
                    {
                        "split": split,
                        "seed": training_seed,
                        "metric": metric,
                        "n": len(values),
                        "mean_gain": float(values.mean()),
                        "median_gain": float(np.median(values)),
                        "win_rate": float((values > 0).mean()),
                        "standard_deviation": float(values.std(ddof=1)),
                        "p90_gain": float(np.quantile(values, 0.9)),
                        "worst_10pct_gain": float(
                            np.sort(values)[: max(1, math.ceil(0.1 * len(values)))].mean()
                        ),
                        "cohen_dz": float(
                            values.mean() / values.std(ddof=1)
                            if values.std(ddof=1) > 0
                            else 0.0
                        ),
                    }
                )
            rows.append(
                {
                    "split": split,
                    "comparison": f"{args.candidate_method}_vs_cfm_drift",
                    "metric": metric,
                    "positive_is_better": True,
                    "n_per_seed": len(arrays[0]),
                    **hierarchical(
                        arrays,
                        args.iterations,
                        args.seed + split_index * 1000 + metric_index,
                    ),
                    "holm_adjusted_p": None,
                    "holm_significant_0p05": None,
                }
            )
    for split in SPLITS:
        family = [row for row in rows if row["split"] == split and row["metric"] in PRIMARY]
        adjusted = holm_adjust([row["bootstrap_p"] for row in family])
        for row, value in zip(family, adjusted):
            row["holm_adjusted_p"] = float(value)
            row["holm_significant_0p05"] = bool(value < 0.05)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "controlled_hierarchical.csv", rows)
    write_csv(args.output_dir / "controlled_per_seed.csv", per_seed_rows)
    (args.output_dir / "controlled_statistics.json").write_text(
        json.dumps({"hierarchical": rows, "per_seed": per_seed_rows}, indent=2, sort_keys=True)
    )
    with (args.output_dir / "CONTROLLED_SUMMARY.md").open("w") as handle:
        display_name = {
            "tcfm": "TCFM",
            "decoder_feature_tcfm": "Decoder-Feature-Aware TCFM",
        }.get(
            args.candidate_method,
            args.candidate_method.replace("_", " ").title().replace("Tcfm", "TCFM"),
        )
        handle.write(f"# Fixed-Content {display_name} vs CFM+drift\n\n")
        handle.write(
            f"Positive effects favor {display_name}. Seeds and prompts are hierarchically "
            "bootstrapped; Holm correction is applied separately to each split's registered "
            "primary family.\n\n"
        )
        handle.write("| Split | Metric | Effect | 95% CI | Seeds won | Win rate | Cohen dz | Holm p |\n")
        handle.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            holm = row["holm_adjusted_p"]
            handle.write(
                f"| test-{row['split']} | {row['metric']} | {row['mean_seed_effect']:.6g} | "
                f"[{row['ci_low']:.6g}, {row['ci_high']:.6g}] | {row['winning_seeds']}/3 | "
                f"{row['mean_seed_win_rate']:.2%} | {row['mean_seed_cohen_dz']:.4f} | "
                f"{'--' if holm is None else f'{holm:.4g}'} |\n"
            )


if __name__ == "__main__":
    main()
