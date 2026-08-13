#!/usr/bin/env python3
"""Aggregate staged decoder-sensitivity screening at the utterance level."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.latent_analysis.analysis_statistics import bootstrap_ci, holm_adjust

SPLITS = ("clean", "other")
POSITIONS = ("boundary", "mid_future")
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
PRIMARY = (
    "logmel_l1",
    "mel_motion_l1",
    "mel_curvature_l1",
    "wavlm_distance",
    "wavlm_cosine_change",
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_mean(values: np.ndarray, iterations: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, iterations, 256):
        batch = min(256, iterations - start)
        indices = rng.integers(0, len(values), size=(batch, len(values)))
        draws.append(values[indices].mean(axis=1))
    draws = np.concatenate(draws)
    p_value = min(1.0, 2.0 * min(float((draws <= 0).mean()), float((draws >= 0).mean())))
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), p_value


def sample_family(rows: list[dict]) -> list[dict]:
    output = []
    keys = sorted(
        {
            (row["sample_id"], row["split"], row["position"], row["direction_family"])
            for row in rows
        }
    )
    for sample_id, split, position, family in keys:
        subset = [
            row
            for row in rows
            if row["sample_id"] == sample_id
            and row["position"] == position
            and row["direction_family"] == family
        ]
        record = {
            "sample_id": sample_id,
            "split": split.replace("test-", ""),
            "position": position,
            "direction_family": family,
            "observations": len(subset),
        }
        for metric in METRICS:
            values = np.asarray([float(row[f"{metric}_sensitivity"]) for row in subset])
            values = values[np.isfinite(values)]
            record[f"{metric}_sensitivity"] = float(values.mean()) if len(values) else math.nan
        output.append(record)
    return output


def family_summary(rows: list[dict], iterations: int, seed: int) -> list[dict]:
    output = []
    families = sorted({row["direction_family"] for row in rows})
    for split_index, split in enumerate(SPLITS):
        for position_index, position in enumerate(POSITIONS):
            for family_index, family in enumerate(families):
                subset = [
                    row
                    for row in rows
                    if row["split"] == split
                    and row["position"] == position
                    and row["direction_family"] == family
                ]
                for metric_index, metric in enumerate(METRICS):
                    values = np.asarray([float(row[f"{metric}_sensitivity"]) for row in subset])
                    values = values[np.isfinite(values)]
                    if not len(values):
                        continue
                    low, high = bootstrap_ci(
                        values,
                        iterations,
                        seed + split_index * 10000 + position_index * 1000 + family_index * 50 + metric_index,
                    )
                    output.append(
                        {
                            "split": split,
                            "position": position,
                            "direction_family": family,
                            "metric": metric,
                            "n_utterances": len(values),
                            "mean": float(values.mean()),
                            "median": float(np.median(values)),
                            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                            "ci_low": low,
                            "ci_high": high,
                            "p90": float(np.quantile(values, 0.9)),
                        }
                    )
    return output


def correction_vs_random(rows: list[dict], iterations: int, seed: int) -> tuple[list[dict], list[dict]]:
    paired = []
    for split in SPLITS:
        for position in POSITIONS:
            ids = sorted(
                {
                    row["sample_id"]
                    for row in rows
                    if row["split"] == split and row["position"] == position
                }
            )
            for sample_id in ids:
                subset = [
                    row
                    for row in rows
                    if row["sample_id"] == sample_id and row["position"] == position
                ]
                correction = next(
                    (row for row in subset if row["direction_family"] == "tcfm_correction"),
                    None,
                )
                random = next((row for row in subset if row["direction_family"] == "random"), None)
                if correction is None or random is None:
                    continue
                record = {"sample_id": sample_id, "split": split, "position": position}
                for metric in METRICS:
                    current = float(correction[f"{metric}_sensitivity"])
                    baseline = float(random[f"{metric}_sensitivity"])
                    record[f"tcfm_{metric}_sensitivity"] = current
                    record[f"random_{metric}_sensitivity"] = baseline
                    record[f"tcfm_minus_random_{metric}"] = current - baseline
                paired.append(record)

    summary = []
    for split_index, split in enumerate(SPLITS):
        for position_index, position in enumerate(POSITIONS):
            subset = [row for row in paired if row["split"] == split and row["position"] == position]
            for metric_index, metric in enumerate(METRICS):
                values = np.asarray([float(row[f"tcfm_minus_random_{metric}"]) for row in subset])
                values = values[np.isfinite(values)]
                if not len(values):
                    continue
                low, high, p_value = bootstrap_mean(
                    values, iterations, seed + split_index * 1000 + position_index * 100 + metric_index
                )
                summary.append(
                    {
                        "split": split,
                        "position": position,
                        "metric": metric,
                        "n_utterances": len(values),
                        "mean_tcfm_minus_random": float(values.mean()),
                        "median": float(np.median(values)),
                        "ci_low": low,
                        "ci_high": high,
                        "tcfm_more_sensitive_rate": float((values > 0).mean()),
                        "bootstrap_p": p_value,
                    }
                )
    primary = [row for row in summary if row["metric"] in PRIMARY]
    adjusted = holm_adjust([row["bootstrap_p"] for row in primary])
    for row, value in zip(primary, adjusted):
        row["holm_adjusted_p"] = float(value)
        row["holm_significant_0p05"] = bool(value < 0.05)
    for row in summary:
        row.setdefault("holm_adjusted_p", None)
        row.setdefault("holm_significant_0p05", None)
    return paired, summary


def pca_correlations(raw_rows: list[dict]) -> list[dict]:
    output = []
    for split in SPLITS:
        subset = [row for row in raw_rows if row["split"].replace("test-", "") == split and row["pc_index"] not in ("", None)]
        for position in POSITIONS:
            positioned = [row for row in subset if row["position"] == position]
            for metric in PRIMARY:
                by_pc = {}
                for row in positioned:
                    by_pc.setdefault(int(row["pc_index"]), []).append(float(row[f"{metric}_sensitivity"]))
                pcs = sorted(by_pc)
                if len(pcs) < 3:
                    continue
                x = np.asarray(pcs, dtype=np.float64)
                y = np.asarray([np.mean(by_pc[pc]) for pc in pcs], dtype=np.float64)
                output.append(
                    {
                        "split": split,
                        "position": position,
                        "metric": metric,
                        "n_sampled_pcs": len(pcs),
                        "pc_index_pearson": float(pearsonr(x, y).statistic),
                        "pc_index_spearman": float(spearmanr(x, y).statistic),
                        "scope": "six-PC screening only; not a full-spectrum inference",
                    }
                )
    return output


def plots(output_dir: Path, summaries: list[dict], comparisons: list[dict]) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    families = ("top_pca", "middle_pca", "low_pca", "slow", "fast", "motion", "curvature", "random", "tcfm_correction")
    for split in SPLITS:
        for position in POSITIONS:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
            for axis, metric in zip(axes, ("logmel_l1", "wavlm_distance", "local_any_codebook_flip")):
                values = []
                labels = []
                errors = []
                for family in families:
                    matches = [
                        row
                        for row in summaries
                        if row["split"] == split
                        and row["position"] == position
                        and row["metric"] == metric
                        and row["direction_family"] == family
                    ]
                    if not matches:
                        continue
                    row = matches[0]
                    labels.append(family.replace("_", " "))
                    values.append(row["mean"])
                    errors.append([row["mean"] - row["ci_low"], row["ci_high"] - row["mean"]])
                x = np.arange(len(labels))
                axis.bar(x, values, color="#4C78A8")
                axis.errorbar(x, values, yerr=np.asarray(errors).T, fmt="none", color="#222222", capsize=2)
                axis.set(xticks=x, xticklabels=labels, ylabel=f"{metric} sensitivity")
                axis.tick_params(axis="x", rotation=45)
            fig.suptitle(f"test-{split}: {position.replace('_', ' ')}")
            fig.tight_layout()
            fig.savefig(figure_dir / f"direction_sensitivity_{split}_{position}.png", dpi=180)
            plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, metric in zip(axes, ("logmel_l1", "wavlm_distance")):
        rows = [row for row in comparisons if row["metric"] == metric]
        labels = [f"{row['split']}\n{row['position'].replace('_', ' ')}" for row in rows]
        means = np.asarray([row["mean_tcfm_minus_random"] for row in rows])
        low = np.asarray([row["ci_low"] for row in rows])
        high = np.asarray([row["ci_high"] for row in rows])
        y = np.arange(len(rows))
        axis.errorbar(means, y, xerr=[means - low, high - means], fmt="o", capsize=3)
        axis.axvline(0, color="#999999", linewidth=1)
        axis.set(yticks=y, yticklabels=labels, xlabel=f"TCFM minus random {metric} sensitivity")
    fig.tight_layout()
    fig.savefig(figure_dir / "tcfm_correction_vs_random.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    raw = []
    for split in SPLITS:
        raw.extend(read_csv(args.input_root / f"test_{split}/per_perturbation.csv"))
    per_sample_family = sample_family(raw)
    summaries = family_summary(per_sample_family, args.iterations, args.seed)
    correction_rows, correction_summary = correction_vs_random(
        per_sample_family, args.iterations, args.seed
    )
    pca_rows = pca_correlations(raw)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_sample_family_sensitivity.csv", per_sample_family)
    write_csv(args.output_dir / "direction_summary.csv", summaries)
    write_csv(args.output_dir / "per_utterance_correction_sensitivity.csv", correction_rows)
    write_csv(args.output_dir / "tcfm_vs_random.csv", correction_summary)
    write_csv(args.output_dir / "pca_screening_correlations.csv", pca_rows)
    plots(args.output_dir, summaries, correction_summary)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "iterations": args.iterations,
                "seed": args.seed,
                "primary_family": list(PRIMARY),
                "scope": "seed-42 screening on 64 stratified utterances per split",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
