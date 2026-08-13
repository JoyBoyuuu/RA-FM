#!/usr/bin/env python3
"""Summarize decoder-sensitivity magnitude and perturbation-pattern follow-up."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = (
    "logmel_l1",
    "mel_motion_l1",
    "mel_curvature_l1",
    "wavlm_distance",
    "wavlm_cosine_change",
    "f0_log_l1",
    "voiced_mismatch",
    "energy_l1",
    "any_codebook_flip",
    "q0_flip",
    "local_any_codebook_flip",
)
PRIMARY_FAMILIES = ("random", "motion", "curvature", "slow", "fast", "tcfm_correction")


def bootstrap_mean(values: np.ndarray, iterations: int, rng: np.random.Generator):
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    chunks = []
    for start in range(0, iterations, 256):
        count = min(256, iterations - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        chunks.append(values[indices].mean(axis=1))
    draws = np.concatenate(chunks)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def aggregate(raw: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    keys = ["split", "position", "pattern", "direction_family", "abs_alpha"]
    per_sample = (
        raw.groupby(["sample_id", *keys], as_index=False)[
            [f"{metric}_sensitivity" for metric in METRICS]
        ]
        .mean()
    )
    rows = []
    rng = np.random.default_rng(seed)
    for group, frame in per_sample.groupby(keys, sort=True):
        base = dict(zip(keys, group))
        for metric in METRICS:
            values = frame[f"{metric}_sensitivity"].to_numpy(float)
            values = values[np.isfinite(values)]
            low, high = bootstrap_mean(values, iterations, rng)
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "n_utterances": len(values),
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "median": float(np.median(values)) if len(values) else np.nan,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def errorbar_bars(axis, frame: pd.DataFrame, category: str, title: str, ylabel: str):
    frame = frame.sort_values(category)
    x = np.arange(len(frame))
    values = frame["mean"].to_numpy(float)
    low = frame["ci_low"].to_numpy(float)
    high = frame["ci_high"].to_numpy(float)
    axis.bar(x, values, color="#4C78A8")
    axis.errorbar(x, values, yerr=[values - low, high - values], fmt="none", color="#222222", capsize=2)
    axis.set(xticks=x, xticklabels=frame[category].str.replace("_", " "), title=title, ylabel=ylabel)
    axis.tick_params(axis="x", rotation=35)


def make_plots(raw: pd.DataFrame, summary: pd.DataFrame, pca_path: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    pca = np.load(pca_path)
    eigenvalues = pca["eigenvalues"].astype(float)
    explained = eigenvalues / eigenvalues.sum()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(np.arange(len(explained)), explained, color="#4C78A8")
    axes[0].set(xlabel="PC index", ylabel="Explained variance", title="Dev-clean Mimi PCA spectrum")
    axes[1].plot(np.arange(len(explained)), np.cumsum(explained), color="#F58518")
    for level in (0.5, 0.8, 0.9, 0.95, 0.99):
        axes[1].axhline(level, color="#BBBBBB", linewidth=0.6)
    axes[1].set(xlabel="PC index", ylabel="Cumulative explained variance", ylim=(0, 1.01))
    fig.tight_layout()
    fig.savefig(output / "01_pc_explained_variance.png", dpi=180)
    plt.close(fig)

    pc = raw[raw["pc_index"].notna()].copy()
    pc["pc_index"] = pc["pc_index"].astype(int)
    pc_mean = pc.groupby(["split", "pc_index"], as_index=False).agg(
        wavlm_distance_sensitivity=("wavlm_distance_sensitivity", "mean"),
        logmel_l1_sensitivity=("logmel_l1_sensitivity", "mean"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for split, frame in pc_mean.groupby("split"):
        axes[0].plot(frame.pc_index, frame.wavlm_distance_sensitivity, "o-", label=split)
        axes[1].scatter(explained[frame.pc_index], frame.wavlm_distance_sensitivity, label=split)
    axes[0].set(xlabel="Sampled PC index", ylabel="WavLM sensitivity", title="PC index vs decoder sensitivity")
    axes[1].set(xlabel="Explained variance", ylabel="WavLM sensitivity", title="Variance vs decoder sensitivity")
    for axis in axes:
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "02_pc_decoder_sensitivity.png", dpi=180)
    plt.close(fig)

    reference = summary[(summary.pattern == "smooth_five") & (summary.abs_alpha == 0.25)]
    for index, (families, filename, title) in enumerate(
        [
            (("slow", "fast"), "03_slow_vs_fast.png", "Temporal subspace sensitivity"),
            (PRIMARY_FAMILIES, "04_direction_families.png", "Direction-family sensitivity"),
        ]
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for axis, metric in zip(axes, ("wavlm_distance", "mel_motion_l1")):
            frame = reference[(reference.metric == metric) & reference.direction_family.isin(families)]
            frame = frame.groupby("direction_family", as_index=False).agg(
                mean=("mean", "mean"), ci_low=("ci_low", "mean"), ci_high=("ci_high", "mean")
            )
            errorbar_bars(axis, frame, "direction_family", title, f"{metric} sensitivity")
        fig.tight_layout()
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)
    for category, filename, title in (
        ("position", "05_boundary_vs_mid.png", "Boundary vs mid-future"),
        ("split", "06_clean_vs_other.png", "Test-clean vs test-other"),
        ("pattern", "07_pattern_comparison.png", "Perturbation support"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for axis, metric in zip(axes, ("wavlm_distance", "mel_curvature_l1")):
            frame = summary[
                (summary.metric == metric)
                & (summary.direction_family == "tcfm_correction")
                & (summary.abs_alpha == 0.25)
            ]
            if category != "pattern":
                frame = frame[frame.pattern == "smooth_five"]
            frame = frame.groupby(category, as_index=False).agg(
                mean=("mean", "mean"), ci_low=("ci_low", "mean"), ci_high=("ci_high", "mean")
            )
            errorbar_bars(axis, frame, category, title, f"{metric} sensitivity")
        fig.tight_layout()
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)

    curve = summary[
        (summary.direction_family == "tcfm_correction") & (summary.pattern == "smooth_five")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, metric in zip(axes, ("wavlm_distance", "logmel_l1")):
        for (split, position), frame in curve[curve.metric == metric].groupby(["split", "position"]):
            frame = frame.groupby("abs_alpha", as_index=False).agg(mean=("mean", "mean"))
            axis.plot(frame.abs_alpha, frame["mean"], "o-", label=f"{split} {position}")
        axis.set(xlabel="|alpha| / natural-motion scale", ylabel=f"{metric} sensitivity", title="Magnitude curve")
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "08_magnitude_curves.png", dpi=180)
    plt.close(fig)

    scatter = raw[
        (raw.direction_family == "tcfm_correction")
        & (raw.pattern == "smooth_five")
        & np.isclose(raw.alpha.abs(), 0.25)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, metric in zip(axes, ("wavlm_distance", "logmel_l1")):
        axis.hexbin(
            scatter.any_codebook_flip,
            scatter[metric],
            gridsize=35,
            mincnt=1,
            cmap="viridis",
        )
        axis.set(xlabel="Any-codebook flip rate", ylabel=f"{metric} change", title="Code flips vs decoded change")
    fig.tight_layout()
    fig.savefig(output / "09_code_flip_vs_decoded_change.png", dpi=180)
    plt.close(fig)

    screen_percentile = output.parents[1] / "decoder_sensitivity" / "per_utterance_correction_sensitivity.csv"
    if screen_percentile.is_file():
        percentile = pd.read_csv(screen_percentile)
        metrics = ("wavlm_distance", "logmel_l1")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for axis, metric in zip(axes, metrics):
            values = []
            labels = []
            for (split, position), frame in percentile.groupby(["split", "position"]):
                column = f"tcfm_minus_random_{metric}"
                if column in frame:
                    values.append(frame[column].mean())
                    labels.append(f"{split}\n{position}")
            axis.bar(np.arange(len(values)), values, color="#54A24B")
            axis.axhline(0, color="#777777", linewidth=1)
            axis.set(xticks=np.arange(len(values)), xticklabels=labels, ylabel=f"TCFM - random {metric} sensitivity")
        fig.tight_layout()
        fig.savefig(output / "10_tcfm_vs_random.png", dpi=180)
        plt.close(fig)


def write_summary(
    path: Path,
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    pca_path: Path,
) -> None:
    pca = np.load(pca_path)
    explained = pca["eigenvalues"].astype(float)
    explained /= explained.sum()
    pc = raw[raw.pc_index.notna()].copy()
    pc["pc_index"] = pc.pc_index.astype(int)
    pc["explained_variance"] = explained[pc.pc_index]

    reference = summary[
        (summary.pattern == "smooth_five") & np.isclose(summary.abs_alpha, 0.25)
    ]
    with path.open("w") as handle:
        handle.write("# Decoder-Sensitivity Magnitude and Pattern Follow-up\n\n")
        handle.write(
            "This is a seed-42 mechanism characterization on 64 test-clean and "
            "64 test-other utterances. Sensitivity means that a normalized latent "
            "perturbation changes decoded measurements; it does not imply that the "
            "change improves speech quality.\n\n"
        )
        handle.write("## PCA variance association\n\n")
        handle.write("| Split | Metric | Spearman(explained variance, sensitivity) |\n")
        handle.write("|---|---|---:|\n")
        for split in ("clean", "other"):
            frame = pc[pc.split == split]
            for metric in ("wavlm_distance", "logmel_l1"):
                rho = frame[["explained_variance", f"{metric}_sensitivity"]].corr(
                    method="spearman"
                ).iloc[0, 1]
                handle.write(f"| test-{split} | {metric} | {rho:.4f} |\n")

        handle.write("\n## Direction-family sensitivity at 0.25 motion scale\n\n")
        handle.write("| Split | Position | Family | WavLM sensitivity | Mel-motion sensitivity |\n")
        handle.write("|---|---|---|---:|---:|\n")
        for split in ("clean", "other"):
            for position in ("boundary", "mid_future"):
                for family in PRIMARY_FAMILIES:
                    frame = reference[
                        (reference.split == split)
                        & (reference.position == position)
                        & (reference.direction_family == family)
                    ]
                    wavlm = frame[frame.metric == "wavlm_distance"]["mean"]
                    motion = frame[frame.metric == "mel_motion_l1"]["mean"]
                    if len(wavlm) and len(motion):
                        handle.write(
                            f"| test-{split} | {position} | {family} | "
                            f"{wavlm.mean():.6g} | {motion.mean():.6g} |\n"
                        )

        handle.write("\n## TCFM-correction magnitude curve\n\n")
        handle.write("| Absolute alpha / motion scale | WavLM sensitivity | Log-mel sensitivity |\n")
        handle.write("|---:|---:|---:|\n")
        curve = summary[
            (summary.direction_family == "tcfm_correction")
            & (summary.pattern == "smooth_five")
        ]
        for alpha in sorted(curve.abs_alpha.unique()):
            wavlm = curve[
                np.isclose(curve.abs_alpha, alpha) & (curve.metric == "wavlm_distance")
            ]["mean"].mean()
            logmel = curve[
                np.isclose(curve.abs_alpha, alpha) & (curve.metric == "logmel_l1")
            ]["mean"].mean()
            handle.write(f"| {alpha:.2f} | {wavlm:.6g} | {logmel:.6g} |\n")

        handle.write("\n## Perturbation support at 0.25 motion scale\n\n")
        handle.write("| Pattern | WavLM sensitivity | Mel-curvature sensitivity |\n")
        handle.write("|---|---:|---:|\n")
        patterns = summary[
            (summary.direction_family == "tcfm_correction")
            & np.isclose(summary.abs_alpha, 0.25)
        ]
        for pattern in sorted(patterns.pattern.unique()):
            frame = patterns[patterns.pattern == pattern]
            wavlm = frame[frame.metric == "wavlm_distance"]["mean"].mean()
            curvature = frame[frame.metric == "mel_curvature_l1"]["mean"].mean()
            handle.write(f"| {pattern} | {wavlm:.6g} | {curvature:.6g} |\n")

        handle.write(
            "\nAll values are descriptive decoder-response magnitudes. Quality "
            "direction must be established by the paired controlled evaluation, not "
            "by this perturbation experiment.\n"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    frames = []
    for split in ("clean", "other"):
        frame = pd.read_csv(args.input_root / f"test_{split}/per_perturbation.csv")
        frame["split"] = split
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    raw["abs_alpha"] = raw.alpha.abs().round(6)
    summary = aggregate(raw, args.iterations, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "magnitude_pattern_summary.csv", index=False)
    make_plots(raw, summary, args.pca, args.output_dir / "figures")
    write_summary(
        args.output_dir / "SENSITIVITY_FOLLOWUP_SUMMARY.md",
        raw,
        summary,
        args.pca,
    )
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "rows": len(raw),
                "utterances": int(raw.sample_id.nunique()),
                "iterations": args.iterations,
                "patterns": sorted(raw.pattern.unique().tolist()),
                "alphas": sorted(raw.alpha.unique().tolist()),
                "scope": "seed-42 decoder-sensitivity magnitude/pattern follow-up",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
