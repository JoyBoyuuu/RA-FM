#!/usr/bin/env python3
"""Seed-42 screening linkage for directly measured TCFM correction sensitivity."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.latent_analysis.analysis_statistics import holm_adjust

SENSITIVITIES = {
    "logmel": "tcfm_logmel_l1_sensitivity",
    "mel_motion": "tcfm_mel_motion_l1_sensitivity",
    "mel_curvature": "tcfm_mel_curvature_l1_sensitivity",
    "wavlm": "tcfm_wavlm_distance_sensitivity",
    "f0": "tcfm_f0_log_l1_sensitivity",
    "code_flip": "tcfm_any_codebook_flip_sensitivity",
}
OUTCOMES = (
    "free_wavlm_distance_gain",
    "free_wavlm_cosine_gain",
    "free_boundary_mfcc_gain",
    "free_boundary_f0_gain",
    "free_boundary_mel_motion_gain",
    "free_boundary_mel_curvature_gain",
    "free_future_mel_motion_gain",
    "free_future_mel_curvature_gain",
    "controlled_wavlm_distance_gain",
    "controlled_wavlm_cosine_gain",
    "controlled_boundary_mfcc_gain",
    "controlled_boundary_f0_gain",
    "controlled_boundary_mel_motion_gain",
    "controlled_boundary_mel_curvature_gain",
)
PRIMARY = {
    ("boundary_wavlm_weighted", "controlled_wavlm_distance_gain"),
    ("boundary_wavlm_weighted", "controlled_wavlm_cosine_gain"),
    ("boundary_mel_motion_weighted", "controlled_boundary_mel_motion_gain"),
    ("boundary_mel_curvature_weighted", "controlled_boundary_mel_curvature_gain"),
    ("mid_future_mel_motion_weighted", "free_future_mel_motion_gain"),
    ("mid_future_mel_curvature_weighted", "free_future_mel_curvature_gain"),
}


def bootstrap_spearman(x, y, iterations, seed):
    rng = np.random.default_rng(seed)
    effect = float(spearmanr(x, y).statistic)
    draws = []
    for _ in range(iterations):
        indices = rng.integers(0, len(x), size=len(x))
        value = spearmanr(x[indices], y[indices]).statistic
        if math.isfinite(value):
            draws.append(value)
    draws = np.asarray(draws)
    p_value = min(1.0, 2.0 * min(float((draws <= 0).mean()), float((draws >= 0).mean())))
    return effect, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), p_value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-dataset", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    paired = pd.read_csv(args.paired_dataset)
    paired = paired[paired.seed == 42].copy()
    sensitivity = pd.read_csv(args.sensitivity)
    wide = sensitivity.pivot(index=["sample_id", "split"], columns="position")
    wide.columns = [f"{position}_{metric}" for metric, position in wide.columns]
    wide = wide.reset_index()
    data = paired.merge(wide, on=["sample_id", "split"], how="inner", validate="one_to_one")
    for position in ("boundary", "mid_future"):
        for short, column in SENSITIVITIES.items():
            data[f"{position}_{short}_weighted"] = (
                data["correction_rms_raw"] * data[f"{position}_{column}"]
            )

    predictors = [
        f"{position}_{short}_weighted"
        for position in ("boundary", "mid_future")
        for short in SENSITIVITIES
    ]
    rows = []
    for split_index, split in enumerate(("clean", "other")):
        frame = data[data.split == split]
        for predictor_index, predictor in enumerate(predictors):
            for outcome_index, outcome in enumerate(OUTCOMES):
                valid = np.isfinite(frame[predictor]) & np.isfinite(frame[outcome])
                x = frame.loc[valid, predictor].to_numpy(float)
                y = frame.loc[valid, outcome].to_numpy(float)
                if len(x) < 16 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
                    continue
                is_primary = (predictor, outcome) in PRIMARY
                if is_primary:
                    effect, low, high, p_value = bootstrap_spearman(
                        x,
                        y,
                        args.iterations,
                        args.seed + split_index * 10000 + predictor_index * 100 + outcome_index,
                    )
                else:
                    effect = float(spearmanr(x, y).statistic)
                    low = high = p_value = math.nan
                rows.append(
                    {
                        "split": split,
                        "predictor": predictor,
                        "outcome": outcome,
                        "n": len(x),
                        "spearman": effect,
                        "ci_low": low,
                        "ci_high": high,
                        "bootstrap_p": p_value,
                        "primary_pair": is_primary,
                        "holm_adjusted_p": None,
                        "holm_significant_0p05": None,
                    }
                )
    primary = [row for row in rows if row["primary_pair"]]
    adjusted = holm_adjust([row["bootstrap_p"] for row in primary])
    for row, value in zip(primary, adjusted):
        row["holm_adjusted_p"] = float(value)
        row["holm_significant_0p05"] = bool(value < 0.05)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_dir / "sensitivity_linkage_dataset.csv", index=False)
    pd.DataFrame(rows).to_csv(args.output_dir / "sensitivity_linkage_correlations.csv", index=False)
    with (args.output_dir / "SENSITIVITY_LINKAGE_SUMMARY.md").open("w") as handle:
        handle.write("# Decoder-Sensitivity-Weighted Linkage (Screening)\n\n")
        handle.write("Seed-42, 64 stratified utterances per split. Positive Spearman values mean larger measured correction sensitivity is associated with larger decoded gain.\n\n")
        handle.write("| Split | Predictor | Outcome | Spearman | 95% CI | Holm p |\n")
        handle.write("|---|---|---|---:|---:|---:|\n")
        for row in primary:
            handle.write(
                f"| test-{row['split']} | {row['predictor']} | {row['outcome']} | {row['spearman']:.4f} | "
                f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}] | {row['holm_adjusted_p']:.4g} |\n"
            )

    selected_outcomes = [
        "free_wavlm_distance_gain",
        "free_future_mel_motion_gain",
        "controlled_wavlm_distance_gain",
        "controlled_boundary_mel_motion_gain",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, split in zip(axes, ("clean", "other")):
        lookup = {
            (row["predictor"], row["outcome"]): row["spearman"]
            for row in rows
            if row["split"] == split
        }
        matrix = np.asarray(
            [[lookup.get((predictor, outcome), np.nan) for outcome in selected_outcomes] for predictor in predictors]
        )
        image = axis.imshow(matrix, cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
        axis.set(
            yticks=np.arange(len(predictors)),
            yticklabels=[value.replace("_weighted", "").replace("_", " ") for value in predictors],
            xticks=np.arange(len(selected_outcomes)),
            xticklabels=[value.replace("_gain", "").replace("_", " ") for value in selected_outcomes],
            title=f"test-{split}",
        )
        axis.tick_params(axis="x", rotation=45, labelsize=8)
        axis.tick_params(axis="y", labelsize=8)
    fig.colorbar(image, ax=axes, label="Spearman correlation", shrink=0.75)
    fig.suptitle("Measured decoder-sensitive correction vs decoded gain (seed-42 screen)")
    fig.subplots_adjust(left=0.22, right=0.92, bottom=0.28, top=0.86, wspace=0.35)
    fig.savefig(args.output_dir / "decoder_sensitive_correction_heatmap.png", dpi=180)
    plt.close(fig)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "scope": "seed-42 screening only",
                "weighted_score": "raw correction RMS times directly measured normalized-direction sensitivity",
                "iterations": args.iterations,
                "primary_pairs": sorted([list(value) for value in PRIMARY]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
