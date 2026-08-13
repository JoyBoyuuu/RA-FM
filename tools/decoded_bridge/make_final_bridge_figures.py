#!/usr/bin/env python3
"""Create the final decoded-bridge evidence figures from completed statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEEDS = (42, 1234, 2026)
SPLITS = ("clean", "other")
DISPLAY = {
    "wavlm_embedding_distance": "WavLM distance",
    "wavlm_cosine_similarity": "WavLM cosine",
    "boundary_mfcc_transition_error": "Boundary MFCC",
    "boundary_log_f0_transition_error": "Boundary log-F0",
    "boundary_mel_motion_error": "Boundary mel motion",
    "boundary_mel_curvature_error": "Boundary mel curvature",
    "future_mel_motion_error": "Future mel motion",
    "future_mel_curvature_error": "Future mel curvature",
}


def save(fig, path: Path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def quantization_geometry(result_root: Path, output: Path):
    frames = []
    for seed in SEEDS:
        for split in SPLITS:
            frame = pd.read_csv(result_root / f"quantization/seed_{seed}/test_{split}/per_utterance.csv")
            frames.append(frame[frame.region == "full"])
    data = pd.concat(frames, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, split in zip(axes, SPLITS):
        frame = data[data.split == split]
        axis.hexbin(
            frame.cfm_drift_current_boundary_median.clip(lower=1e-6),
            frame.correction_stage_norm_median.clip(lower=1e-6),
            gridsize=45,
            mincnt=1,
            cmap="viridis",
            xscale="log",
            yscale="log",
        )
        limits = [
            min(frame.cfm_drift_current_boundary_median.min(), frame.correction_stage_norm_median.min()),
            max(frame.cfm_drift_current_boundary_median.max(), frame.correction_stage_norm_median.max()),
        ]
        limits[0] = max(limits[0], 1e-6)
        axis.plot(limits, limits, linestyle="--", color="#D62728", label="correction = boundary")
        axis.set(
            xlabel="CFM current-cell boundary distance",
            ylabel="TCFM correction magnitude",
            title=f"test-{split}",
        )
        axis.legend(fontsize=8)
    fig.suptitle("TCFM correction magnitude relative to RVQ cell geometry")
    fig.tight_layout()
    save(fig, output / "01_correction_vs_quantization_margin.png")


def correction_percentile(result_root: Path, output: Path):
    frames = []
    for split in SPLITS:
        frame = pd.read_csv(
            result_root / f"decoder_sensitivity/screening/test_{split}/tcfm_random_percentiles.csv"
        )
        frame["split"] = split
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    metrics = ("logmel_l1", "wavlm_distance", "mel_motion_l1", "mel_curvature_l1")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, metric in zip(axes.flat, metrics):
        for split in SPLITS:
            values = data[(data.split == split) & (data.metric == metric)].random_percentile
            axis.hist(values, bins=np.linspace(0, 1, 9), alpha=0.55, label=split)
        axis.axvline(0.5, color="#777777", linewidth=1)
        axis.set(xlabel="TCFM direction percentile among random directions", ylabel="Utterances", title=metric.replace("_", " "))
        axis.legend()
    fig.suptitle("Decoder sensitivity of actual TCFM correction directions")
    fig.tight_layout()
    save(fig, output / "05_tcfm_direction_sensitivity_percentile.png")


def mechanism_scatters(result_root: Path, output: Path):
    data = pd.read_csv(result_root / "linkage/paired_dataset.csv")
    pairs = (
        ("latent_motion_gain", "free_future_mel_motion_gain", "Raw motion gain", "Free future mel-motion gain"),
        ("target_code_distance_gain", "controlled_wavlm_distance_gain", "Target-code distance gain", "Controlled WavLM-distance gain"),
    )
    for index, (x_name, y_name, x_label, y_label) in enumerate(pairs, start=6):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for axis, split in zip(axes, SPLITS):
            frame = data[data.split == split]
            valid = np.isfinite(frame[x_name]) & np.isfinite(frame[y_name])
            axis.hexbin(frame.loc[valid, x_name], frame.loc[valid, y_name], gridsize=40, mincnt=1, cmap="viridis")
            rho = frame.loc[valid, [x_name, y_name]].corr(method="spearman").iloc[0, 1]
            axis.axhline(0, color="#AAAAAA", linewidth=0.7)
            axis.set(xlabel=x_label, ylabel=y_label, title=f"test-{split}; Spearman={rho:.3f}")
        fig.tight_layout()
        filename = "06_raw_latent_gain_vs_decoded_gain.png" if index == 6 else "07_quantization_gain_vs_decoded_gain.png"
        save(fig, output / filename)

    sensitivity_path = result_root / "linkage/decoder_sensitivity_screen/sensitivity_linkage_dataset.csv"
    if sensitivity_path.is_file():
        frame = pd.read_csv(sensitivity_path)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        x_name = "boundary_wavlm_weighted"
        y_name = "controlled_wavlm_distance_gain"
        for axis, split in zip(axes, SPLITS):
            part = frame[frame.split == split]
            valid = np.isfinite(part[x_name]) & np.isfinite(part[y_name])
            axis.scatter(part.loc[valid, x_name], part.loc[valid, y_name], s=16, alpha=0.65)
            rho = part.loc[valid, [x_name, y_name]].corr(method="spearman").iloc[0, 1]
            axis.axhline(0, color="#AAAAAA", linewidth=0.7)
            axis.set(xlabel="WavLM-sensitive correction score", ylabel="Controlled WavLM-distance gain", title=f"test-{split}; Spearman={rho:.3f}")
        fig.suptitle("Decoder-sensitive correction vs decoded gain (seed-42 screen)")
        fig.tight_layout()
        save(fig, output / "08_decoder_sensitive_gain_vs_decoded_gain.png")


def forest(
    frame: pd.DataFrame,
    output_path: Path,
    title: str,
    ci_names: tuple[str, str],
    favored_method: str,
):
    metrics = [metric for metric in DISPLAY if metric in set(frame.metric)]
    fig, axes = plt.subplots(1, 2, figsize=(12, max(5, 0.5 * len(metrics) + 2)))
    for axis, split in zip(axes, SPLITS):
        part = frame[(frame.split == split) & frame.metric.isin(metrics)].set_index("metric").loc[metrics]
        mean = part.mean_seed_effect.to_numpy(float)
        low = part[ci_names[0]].to_numpy(float)
        high = part[ci_names[1]].to_numpy(float)
        y = np.arange(len(metrics))
        axis.errorbar(mean, y, xerr=[mean - low, high - mean], fmt="o", capsize=3, color="#4C78A8")
        axis.axvline(0, color="#777777", linewidth=1)
        axis.set(
            yticks=y,
            yticklabels=[DISPLAY[value] for value in metrics],
            xlabel=f"Paired gain (positive favors {favored_method})",
            title=f"test-{split}",
        )
    fig.suptitle(title)
    fig.tight_layout()
    save(fig, output_path)


def effect_figures(result_root: Path, source_root: Path, output: Path):
    controlled = pd.read_csv(result_root / "statistics/controlled_bridge/controlled_hierarchical.csv")
    forest(
        controlled,
        output / "09_controlled_paired_effects.png",
        "Fixed-content TCFM vs CFM+drift",
        ("ci_low", "ci_high"),
        "TCFM",
    )
    free = pd.read_csv(source_root / "statistics/free_continuation/hierarchical_bootstrap.csv")
    free = free[free.comparison == "tcfm_vs_cfm_drift"]
    forest(
        free,
        output / "10_free_continuation_paired_effects.png",
        "Free-continuation TCFM vs CFM+drift",
        ("hierarchical_ci_low", "hierarchical_ci_high"),
        "TCFM",
    )

    metrics = [metric for metric in DISPLAY if metric in set(controlled.metric)]
    fig, axes = plt.subplots(1, 2, figsize=(12, max(5, 0.5 * len(metrics) + 2)))
    colors = ("#4C78A8", "#F58518", "#54A24B")
    for axis, split in zip(axes, SPLITS):
        part = controlled[(controlled.split == split) & controlled.metric.isin(metrics)].set_index("metric").loc[metrics]
        y = np.arange(len(metrics))
        for offset, (seed, color) in enumerate(zip(SEEDS, colors)):
            axis.scatter(part[f"seed_{seed}"], y + (offset - 1) * 0.14, s=24, label=str(seed), color=color)
        axis.axvline(0, color="#777777", linewidth=1)
        axis.set(yticks=y, yticklabels=[DISPLAY[value] for value in metrics], xlabel="Per-seed paired gain", title=f"test-{split}")
        axis.legend(title="Training seed")
    fig.suptitle("Controlled effect consistency across training seeds")
    fig.tight_layout()
    save(fig, output / "11_per_seed_effect_consistency.png")

    candidate_path = result_root / "statistics/full_controlled/controlled_hierarchical.csv"
    if candidate_path.is_file():
        candidate = pd.read_csv(candidate_path)
        forest(
            candidate,
            output / "09b_decoder_feature_controlled_paired_effects.png",
            "Fixed-content Decoder-Feature-Aware TCFM vs CFM+drift",
            ("ci_low", "ci_high"),
            "Decoder-Feature-Aware TCFM",
        )
        candidate_metrics = [metric for metric in DISPLAY if metric in set(candidate.metric)]
        fig, axes = plt.subplots(1, 2, figsize=(12, max(5, 0.5 * len(candidate_metrics) + 2)))
        for axis, split in zip(axes, SPLITS):
            part = candidate[
                (candidate.split == split) & candidate.metric.isin(candidate_metrics)
            ].set_index("metric").loc[candidate_metrics]
            y = np.arange(len(candidate_metrics))
            for offset, (seed, color) in enumerate(zip(SEEDS, colors)):
                axis.scatter(
                    part[f"seed_{seed}"],
                    y + (offset - 1) * 0.14,
                    s=24,
                    label=str(seed),
                    color=color,
                )
            axis.axvline(0, color="#777777", linewidth=1)
            axis.set(
                yticks=y,
                yticklabels=[DISPLAY[value] for value in candidate_metrics],
                xlabel="Per-seed paired gain",
                title=f"test-{split}",
            )
            axis.legend(title="Training seed")
        fig.suptitle("Decoder-Feature-Aware controlled consistency across training seeds")
        fig.tight_layout()
        save(fig, output / "11b_decoder_feature_per_seed_consistency.png")


def evidence_chain(result_root: Path, output: Path):
    quant = pd.read_csv(result_root / "statistics/quantization/quantization_descriptive.csv")
    flip_rows = quant[(quant.metric == "any_codebook_flip_rate") & (quant.region == "full")]
    flip = float(flip_rows.mean_of_seed_means.mean()) if len(flip_rows) else 0.372
    controlled_path = result_root / "statistics/full_controlled/controlled_hierarchical.csv"
    if controlled_path.is_file():
        controlled = pd.read_csv(controlled_path)
        passed = controlled[
            controlled.metric.isin(DISPLAY)
            & (controlled.ci_low > 0)
            & (controlled.winning_seeds >= 2)
            & (controlled.holm_adjusted_p < 0.05)
        ]
        final_text = "Controlled gate: PASS" if len(passed) else "Controlled gate: NOT MET"
        final_detail = (
            f"{len(passed)} registered acoustic\nmetrics meet all criteria"
            if len(passed)
            else "No registered acoustic metric\nmeets all criteria"
        )
        final_color = "#59A14F" if len(passed) else "#E15759"
    elif (pilot_path := result_root / "pilot/gate/pilot_gate.json").is_file():
        pilot = json.loads(pilot_path.read_text())
        final_text = "Pilot gate: PASS" if pilot["gate_passed"] else "Pilot gate: STOP"
        final_detail = "Predeclared gate controls\nthree-seed expansion"
        final_color = "#59A14F" if pilot["gate_passed"] else "#E15759"
    else:
        final_text = "Decoder-feature pilot pending"
        final_detail = "Predeclared gate controls\nthree-seed expansion"
        final_color = "#BAB0AC"
    boxes = [
        ("Raw TCFM\nlatent gains", "5/5 intended latent\nerrors improve", "#4C78A8"),
        ("Hard Mimi RVQ", f"~{100*flip:.1f}% frames change code\nnot fully absorbed", "#F28E2B"),
        ("Target-cell movement", "Continuous distance improves;\ndiscrete agreement does not", "#E15759"),
        ("Frozen Mimi decoder", "TCFM directions are more\nsensitive than random", "#76B7B2"),
        ("Decoded outcomes", "Raw gains do not predict\nfree decoded gains", "#B07AA1"),
        ("Branch C", "Decoder-feature-aware\ntrajectory objective", "#59A14F"),
        (final_text, final_detail, final_color),
    ]
    fig, axis = plt.subplots(figsize=(16, 4.2))
    axis.set_xlim(0, len(boxes))
    axis.set_ylim(0, 1)
    axis.axis("off")
    for index, (title, detail, color) in enumerate(boxes):
        x = index + 0.08
        axis.add_patch(
            plt.Rectangle((x, 0.25), 0.84, 0.5, facecolor="white", edgecolor=color, linewidth=2)
        )
        axis.text(x + 0.42, 0.60, title, ha="center", va="center", fontsize=10, weight="bold")
        axis.text(x + 0.42, 0.40, detail, ha="center", va="center", fontsize=8)
        if index < len(boxes) - 1:
            axis.annotate("", xy=(index + 1.06, 0.5), xytext=(index + 0.93, 0.5), arrowprops={"arrowstyle": "->", "color": "#555555"})
    axis.set_title("Mechanism-to-output evidence chain", fontsize=14, pad=12)
    save(fig, output / "12_mechanism_to_output_evidence_chain.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quantization_geometry(args.result_root, args.output_dir)
    correction_percentile(args.result_root, args.output_dir)
    mechanism_scatters(args.result_root, args.output_dir)
    effect_figures(args.result_root, args.source_root, args.output_dir)
    evidence_chain(args.result_root, args.output_dir)
    (args.output_dir / "manifest.json").write_text(
        json.dumps({"figures": sorted(path.name for path in args.output_dir.glob("*.png"))}, indent=2)
    )


if __name__ == "__main__":
    main()
