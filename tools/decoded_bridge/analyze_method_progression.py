#!/usr/bin/env python3
"""Compare original and decoder-feature TCFM on matched controlled samples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.decoded_bridge.analyze_controlled_bridge import (
    METRICS,
    PRIMARY,
    SEEDS,
    SPLITS,
    hierarchical,
    holm_adjust,
    paired,
    read_index,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    comparisons = (
        ("original_tcfm_vs_cfm_drift", "cfm_drift", "original_tcfm"),
        ("decoder_feature_tcfm_vs_cfm_drift", "cfm_drift", "decoder_feature_tcfm"),
        ("decoder_feature_tcfm_vs_original_tcfm", "original_tcfm", "decoder_feature_tcfm"),
    )
    display_names = {
        "original_tcfm_vs_cfm_drift": "Original TCFM vs CFM+drift",
        "decoder_feature_tcfm_vs_cfm_drift": "Decoder-Feature-Aware TCFM vs CFM+drift",
        "decoder_feature_tcfm_vs_original_tcfm": "Decoder-Feature-Aware TCFM vs Original TCFM",
    }

    def location(method: str, split: str, seed: int) -> Path:
        if method == "cfm_drift":
            return args.result_root / f"controlled_evaluation/{split}/seed_{seed}_cfm_drift/per_sample_metrics.csv"
        if method == "original_tcfm":
            return args.source_root / f"controlled_intelligibility/{split}/seed_{seed}_tcfm/per_sample_metrics.csv"
        return args.result_root / f"full_evaluation/controlled/{split}/seed_{seed}_decoder_feature_tcfm/per_sample_metrics.csv"

    rows = []
    per_seed_rows = []
    for comparison_index, (name, baseline_name, candidate_name) in enumerate(comparisons):
        for split_index, split in enumerate(SPLITS):
            for metric_index, (metric, direction) in enumerate(METRICS.items()):
                arrays = []
                for training_seed in SEEDS:
                    baseline = read_index(location(baseline_name, split, training_seed))
                    candidate = read_index(location(candidate_name, split, training_seed))
                    values = paired(baseline, candidate, metric, direction)
                    arrays.append(values)
                    per_seed_rows.append(
                        {
                            "comparison": name,
                            "split": split,
                            "seed": training_seed,
                            "metric": metric,
                            "n": len(values),
                            "mean_gain": float(values.mean()),
                            "median_gain": float(np.median(values)),
                            "win_rate": float((values > 0).mean()),
                        }
                    )
                rows.append(
                    {
                        "comparison": name,
                        "split": split,
                        "metric": metric,
                        "positive_favors": candidate_name,
                        **hierarchical(
                            arrays,
                            args.iterations,
                            args.seed
                            + comparison_index * 10000
                            + split_index * 1000
                            + metric_index,
                        ),
                        "holm_adjusted_p": None,
                        "holm_significant_0p05": None,
                    }
                )

    for comparison, _, _ in comparisons:
        for split in SPLITS:
            family = [
                row
                for row in rows
                if row["comparison"] == comparison
                and row["split"] == split
                and row["metric"] in PRIMARY
            ]
            adjusted = holm_adjust([row["bootstrap_p"] for row in family])
            for row, adjusted_p in zip(family, adjusted):
                row["holm_adjusted_p"] = float(adjusted_p)
                row["holm_significant_0p05"] = bool(adjusted_p < 0.05)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "method_progression_hierarchical.csv", rows)
    write_csv(args.output_dir / "method_progression_per_seed.csv", per_seed_rows)
    with (args.output_dir / "METHOD_PROGRESSION.md").open("w") as handle:
        handle.write("# Fixed-Content Method Progression\n\n")
        handle.write(
            "All effects are prompt-paired within training seed. Positive values favor "
            "the method named on the right side of each comparison.\n\n"
        )
        for comparison, _, _ in comparisons:
            handle.write(f"## {display_names[comparison]}\n\n")
            handle.write("| Split | Metric | Effect | 95% CI | Seeds won | Holm p |\n")
            handle.write("|---|---|---:|---:|---:|---:|\n")
            for row in rows:
                if row["comparison"] != comparison or row["metric"] not in PRIMARY:
                    continue
                handle.write(
                    f"| test-{row['split']} | {row['metric']} | {row['mean_seed_effect']:.6g} | "
                    f"[{row['ci_low']:.6g}, {row['ci_high']:.6g}] | "
                    f"{row['winning_seeds']}/3 | {row['holm_adjusted_p']:.4g} |\n"
                )


if __name__ == "__main__":
    main()
