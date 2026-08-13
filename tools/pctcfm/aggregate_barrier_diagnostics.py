#!/usr/bin/env python3
"""Aggregate three-seed PC-TCFM barrier diagnostics and generate the report."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUTCOMES = (
    "correct_retained",
    "incorrect_corrected",
    "correct_corrupted",
    "incorrect_redirected",
    "unchanged_incorrect",
)


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    os.replace(temporary, path)


def safe_float(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def correlations(frame: pd.DataFrame, utterance: pd.DataFrame) -> list[dict]:
    rows = []
    frame_pairs = [
        ("target_margin_delta", "method_correct", "margin_vs_target_correct"),
        ("target_margin_delta", "changed", "margin_vs_code_change"),
        ("correction_boundary_ratio", "changed", "ratio_vs_code_change"),
        ("cos_target_code", "method_correct", "target_direction_vs_correct"),
    ]
    utterance_pairs = [
        ("continuous_endpoint_gain", "code_agreement_gain", "continuous_vs_code_agreement"),
        ("continuous_motion_gain", "quantized_motion_gain", "continuous_vs_quantized_motion"),
        ("continuous_boundary_gain", "quantized_boundary_gain", "continuous_vs_quantized_boundary"),
        ("code_agreement_gain", "quantized_motion_gain", "hard_agreement_vs_quantized_motion"),
    ]
    for method in sorted(frame.method.unique()):
        subset = frame[frame.method == method]
        for codebook in (None, *range(16)):
            selected = subset if codebook is None else subset[subset.codebook == codebook]
            for left, right, name in frame_pairs:
                rows.append({
                    "method": method,
                    "scope": "pooled" if codebook is None else f"Q{codebook}",
                    "association": name,
                    "pearson": safe_float(selected[left].corr(selected[right], method="pearson")),
                    "spearman": safe_float(selected[left].corr(selected[right], method="spearman")),
                    "n": int(len(selected)),
                })
        selected = utterance[utterance.method == method]
        for left, right, name in utterance_pairs:
            rows.append({
                "method": method, "scope": "utterance", "association": name,
                "pearson": safe_float(selected[left].corr(selected[right], method="pearson")),
                "spearman": safe_float(selected[left].corr(selected[right], method="spearman")),
                "n": int(len(selected)),
            })
    return rows


def save_plots(frame: pd.DataFrame, utterance: pd.DataFrame, output: Path) -> None:
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    sample = frame.sample(min(50000, len(frame)), random_state=1729)
    fig, ax = plt.subplots(figsize=(7, 5))
    for method, group in sample.groupby("method"):
        ax.scatter(group.boundary_distance, group.correction_norm, s=4, alpha=0.15, label=method)
    maximum = max(float(sample.boundary_distance.quantile(.99)), 1e-6)
    ax.plot([0, maximum], [0, maximum], "k--", linewidth=1, label="ratio=1")
    ax.set(xlabel="C1 decision-boundary distance", ylabel="correction magnitude",
           xlim=(0, maximum), ylim=(0, max(float(sample.correction_norm.quantile(.99)), maximum)))
    ax.legend()
    fig.tight_layout(); fig.savefig(plots / "correction_vs_boundary.png", dpi=180); plt.close(fig)

    selected = frame[frame.outcome.isin(OUTCOMES)]
    fig, ax = plt.subplots(figsize=(9, 5))
    groups = [selected.loc[selected.outcome == outcome, "target_margin_delta"].clip(-2, 2) for outcome in OUTCOMES]
    ax.boxplot(groups, labels=[value.replace("_", "\n") for value in OUTCOMES], showfliers=False)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("target-margin change (clipped for display)")
    fig.tight_layout(); fig.savefig(plots / "target_margin_by_outcome.png", dpi=180); plt.close(fig)

    counts = frame.groupby(["method", "outcome"]).size().unstack(fill_value=0).reindex(columns=OUTCOMES, fill_value=0)
    counts.plot(kind="bar", figsize=(10, 5))
    plt.ylabel("frame-codebook count"); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(plots / "desired_undesired_flip_counts.png", dpi=180); plt.close()

    per_codebook = frame.assign(
        desired=(frame.outcome == "incorrect_corrected").astype(float),
        undesired=(frame.outcome == "correct_corrupted").astype(float),
    ).groupby(["method", "codebook"])[["desired", "undesired"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for axis, method in zip(axes, sorted(per_codebook.method.unique())):
        part = per_codebook[per_codebook.method == method]
        axis.plot(part.codebook, part.desired, marker="o", label="desired")
        axis.plot(part.codebook, part.undesired, marker="o", label="undesired")
        axis.set(title=method, xlabel="codebook", ylabel="rate"); axis.legend()
    fig.tight_layout(); fig.savefig(plots / "per_codebook_survival.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for method, group in utterance.groupby("method"):
        axes[0].scatter(group.continuous_motion_gain, group.quantized_motion_gain, s=12, alpha=.5, label=method)
        axes[1].scatter(group.continuous_boundary_gain, group.quantized_boundary_gain, s=12, alpha=.5, label=method)
    for axis, name in zip(axes, ("motion", "boundary")):
        axis.axhline(0, color="black", linewidth=.8); axis.axvline(0, color="black", linewidth=.8)
        axis.set(xlabel=f"continuous {name} gain", ylabel=f"hard-quantized {name} gain")
    axes[0].legend(); fig.tight_layout()
    fig.savefig(plots / "continuous_vs_quantized.png", dpi=180); plt.close(fig)

    regional = frame.assign(
        desired=(frame.outcome == "incorrect_corrected").astype(float),
        undesired=(frame.outcome == "correct_corrupted").astype(float),
    ).groupby(["method", "region"])[["desired", "undesired", "target_margin_delta"]].mean()
    regional.plot(kind="bar", figsize=(10, 5))
    plt.axhline(0, color="black", linewidth=.8); plt.xticks(rotation=20); plt.tight_layout()
    plt.savefig(plots / "boundary_vs_non_boundary.png", dpi=180); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    frame_paths = sorted(args.root.glob("seed_*/per_frame_codebook.csv"))
    utterance_paths = sorted(args.root.glob("seed_*/per_utterance.csv"))
    if len(frame_paths) != 3 or len(utterance_paths) != 3:
        raise RuntimeError(f"expected three complete seeds, got {len(frame_paths)} frame and {len(utterance_paths)} utterance tables")
    frame = pd.concat([pd.read_csv(path) for path in frame_paths], ignore_index=True)
    utterance = pd.concat([pd.read_csv(path) for path in utterance_paths], ignore_index=True)
    args.root.mkdir(parents=True, exist_ok=True)

    outcome = (
        frame.groupby(["method", "seed", "outcome"]).size().rename("count").reset_index()
    )
    totals = frame.groupby(["method", "seed"]).size().rename("total").reset_index()
    outcome = outcome.merge(totals, on=["method", "seed"])
    outcome["rate"] = outcome["count"] / outcome["total"]
    outcome.to_csv(args.root / "outcome_summary.csv", index=False)

    codebook = frame.assign(
        desired=(frame.outcome == "incorrect_corrected").astype(float),
        undesired=(frame.outcome == "correct_corrupted").astype(float),
        retained=(frame.outcome == "correct_retained").astype(float),
        redirected=(frame.outcome == "incorrect_redirected").astype(float),
    ).groupby(["method", "seed", "codebook", "region"]).agg(
        desired_rate=("desired", "mean"), undesired_rate=("undesired", "mean"),
        retained_rate=("retained", "mean"), redirected_rate=("redirected", "mean"),
        change_rate=("changed", "mean"), margin_delta=("target_margin_delta", "mean"),
        correction_boundary_ratio=("correction_boundary_ratio", "median"),
        target_direction=("cos_target_code", "mean"),
    ).reset_index()
    codebook.to_csv(args.root / "per_codebook_summary.csv", index=False)
    correlation_rows = correlations(frame, utterance)
    pd.DataFrame(correlation_rows).to_csv(args.root / "correlations.csv", index=False)
    save_plots(frame, utterance, args.root)

    evidence = {}
    for method in sorted(frame.method.unique()):
        subset = frame[frame.method == method]
        no_flip = subset[subset.changed < .5]
        early = subset[subset.codebook <= 3]
        late = subset[subset.codebook >= 8]
        utter = utterance[utterance.method == method]
        seed_rows = []
        for seed, part in subset.groupby("seed"):
            seed_utter = utter[utter.seed == seed]
            seed_rows.append({
                "seed": int(seed),
                "desired_rate": float((part.outcome == "incorrect_corrected").mean()),
                "undesired_rate": float((part.outcome == "correct_corrupted").mean()),
                "net_desired_rate": float((part.outcome == "incorrect_corrected").mean() - (part.outcome == "correct_corrupted").mean()),
                "agreement_gain": float(seed_utter.code_agreement_gain.mean()),
                "continuous_motion_gain": float(seed_utter.continuous_motion_gain.mean()),
                "quantized_motion_gain": float(seed_utter.quantized_motion_gain.mean()),
                "continuous_boundary_gain": float(seed_utter.continuous_boundary_gain.mean()),
                "quantized_boundary_gain": float(seed_utter.quantized_boundary_gain.mean()),
            })
        evidence[method] = {
            "seed_results": seed_rows,
            "median_ratio_no_flip": float(no_flip.correction_boundary_ratio.median()),
            "mean_target_direction": float(subset.cos_target_code.mean()),
            "mean_margin_delta": float(subset.target_margin_delta.mean()),
            "early_change_rate": float(early.changed.mean()),
            "late_change_rate": float(late.changed.mean()),
            "early_corruption_rate": float((early.outcome == "correct_corrupted").mean()),
            "late_corruption_rate": float((late.outcome == "correct_corrupted").mean()),
            "continuous_motion_positive_fraction": float((utter.continuous_motion_gain > 0).mean()),
            "quantized_motion_positive_fraction": float((utter.quantized_motion_gain > 0).mean()),
            "continuous_boundary_positive_fraction": float((utter.continuous_boundary_gain > 0).mean()),
            "quantized_boundary_positive_fraction": float((utter.quantized_boundary_gain > 0).mean()),
        }

    magnitude = all(value["median_ratio_no_flip"] < 1.0 for value in evidence.values())
    wrong_direction = any(value["mean_target_direction"] <= 0 or value["mean_margin_delta"] <= 0 for value in evidence.values())
    late_dominant = any(value["late_change_rate"] > 1.5 * max(value["early_change_rate"], 1e-12) for value in evidence.values())
    temporal_loss = any(value["quantized_motion_positive_fraction"] + .05 < value["continuous_motion_positive_fraction"] for value in evidence.values())
    if wrong_direction:
        priority = "target-aware projected temporal loss; retain Q1 margin only as a diagnostic control"
    elif magnitude:
        priority = "soft/ST projected temporal distribution with calibrated temperature and gradient dose"
    elif late_dominant:
        priority = "early-group weighted projection plus transition-aware ablation"
    else:
        priority = "projected temporal and transition losses at equal calibrated dose"
    summary = {
        "status": "completed", "seeds": sorted(int(value) for value in frame.seed.unique()),
        "frame_codebook_rows": int(len(frame)), "utterance_rows": int(len(utterance)),
        "methods": evidence,
        "barrier_hypothesis": {
            "insufficient_magnitude_supported": magnitude,
            "wrong_direction_supported": wrong_direction,
            "late_codebook_dominance_supported": late_dominant,
            "continuous_to_quantized_attenuation_supported": temporal_loss,
            "supported": bool(magnitude or wrong_direction or late_dominant or temporal_loss),
            "priority": priority,
        },
        "decoded_feature_linkage": "not estimated from this valid-128 teacher-forced diagnostic; prior oracle rows use different test prompts and autoregressive generations",
    }
    atomic_json(args.root / "aggregate_summary.json", summary)

    lines = [
        "# PC-TCFM quantization-barrier report", "",
        "This report is generated from matched valid-128 endpoints for C0, C1, M3, and E3 using identical cached flow states within each training seed. It is a teacher-forced mechanism diagnostic, not decoded evidence.", "",
        "## Decision", "",
        f"The preregistered quantization-barrier hypothesis is **{'supported' if summary['barrier_hypothesis']['supported'] else 'not supported'}** by these diagnostics.", "",
        f"Priority for Stage 2: {priority}.", "",
        "| Signal | Result |", "|---|---:|",
        f"| Corrections too small on no-flip states | {magnitude} |",
        f"| Wrong/target-inconsistent direction | {wrong_direction} |",
        f"| Late-codebook change dominance | {late_dominant} |",
        f"| Continuous motion gains attenuate after hard RVQ | {temporal_loss} |", "",
        "## Per-method evidence", "",
    ]
    for method, value in evidence.items():
        lines += [
            f"### {method}", "",
            f"Median correction/boundary ratio on unchanged codes: {value['median_ratio_no_flip']:.4f}. Mean target-code cosine: {value['mean_target_direction']:.4f}. Mean target-margin change: {value['mean_margin_delta']:.6f}.", "",
            f"Early/late change rates: {value['early_change_rate']:.4%} / {value['late_change_rate']:.4%}; early/late correct-code corruption: {value['early_corruption_rate']:.4%} / {value['late_corruption_rate']:.4%}.", "",
            "| Seed | Desired | Undesired | Net | Agreement gain | Continuous motion gain | Quantized motion gain |", "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in value["seed_results"]:
            lines.append(f"| {row['seed']} | {row['desired_rate']:.5f} | {row['undesired_rate']:.5f} | {row['net_desired_rate']:.5f} | {row['agreement_gain']:.6f} | {row['continuous_motion_gain']:.6g} | {row['quantized_motion_gain']:.6g} |")
        lines.append("")
    lines += [
        "## Boundary formula and assumptions", "",
        "For assigned centroid `a` and target (or nearest wrong) competitor `b`, squared-Euclidean assignment gives the exact affine Voronoi bisector distance `abs(||r-e_b||²-||r-e_a||²)/(2||e_a-e_b||)`. The reported ratio is the stage-residual correction norm divided by this distance. Ties and zero centroid separation are stabilized by `1e-8`/`1e-12` only.", "",
        "## Continuous-to-quantized mediation", "",
        "`correlations.csv` reports pooled and per-codebook Pearson/Spearman associations for margin, boundary ratio, desired changes, continuous motion/boundary gains, and hard-quantized gains. A hard-RVQ-to-decoded-feature correlation is not computed here because the fixed oracle pilot contains different test prompts and autoregressive trajectories; joining them would not be matched mediation and would be scientifically invalid.", "",
        "## Artifacts", "",
        "Machine-readable tables are `per_frame_codebook.csv`, `per_utterance.csv`, `outcome_summary.csv`, `per_codebook_summary.csv`, `correlations.csv`, and `aggregate_summary.json`. Figures are under `outputs/pctcfm/diagnostics/plots/`.", "",
        "No decoded-improvement claim is made.",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text("\n".join(lines) + "\n")
    os.replace(temporary, args.report)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
