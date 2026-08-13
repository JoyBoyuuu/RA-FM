#!/usr/bin/env python3
"""Aggregate matched quantization diagnostics without treating frames as samples."""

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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.evaluation.analyze_tcfm_v2_results import hierarchical_bootstrap, holm_adjust

SEEDS = (42, 1234, 2026)
SPLITS = ("clean", "other")
REGIONS = ("full", "boundary", "non_boundary", "first_second", "remaining_future")
GAIN_METRICS = (
    "q0_target_agreement_gain",
    "code_target_agreement_gain",
    "target_hamming_gain",
    "target_code_distance_gain",
    "target_cell_boundary_gain",
    "current_cell_margin_gain",
    "beneficial_minus_harmful_flip_rate",
)
DESCRIPTIVE_METRICS = (
    "q0_flip_rate",
    "any_codebook_flip_rate",
    "mean_changed_codebooks",
    "beneficial_flip_rate",
    "harmful_flip_rate",
    "correction_stage_norm_mean",
    "correction_to_cfm_boundary_mean",
    "correction_to_cfm_boundary_median",
    "correction_to_cfm_boundary_p90",
)
PRIMARY = (
    "code_target_agreement_gain",
    "target_code_distance_gain",
    "target_cell_boundary_gain",
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(row: dict, key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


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


def quantile_summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    count = max(1, int(math.ceil(0.1 * len(array)))) if len(array) else 0
    return {
        "n": int(len(array)),
        "mean": float(array.mean()) if len(array) else math.nan,
        "median": float(np.median(array)) if len(array) else math.nan,
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "p90": float(np.quantile(array, 0.9)) if len(array) else math.nan,
        "worst10_mean": float(np.sort(array)[:count].mean()) if len(array) else math.nan,
        "win_rate": float((array > 0).mean()) if len(array) else math.nan,
    }


def load_all(root: Path) -> tuple[dict, dict]:
    utterances = {}
    codebooks = {}
    for seed in SEEDS:
        for split in SPLITS:
            location = root / f"seed_{seed}" / f"test_{split}"
            utterances[(seed, split)] = read_csv(location / "per_utterance.csv")
            codebooks[(seed, split)] = read_csv(location / "per_codebook.csv")
    return utterances, codebooks


def hierarchical_rows(utterances: dict, iterations: int, random_seed: int) -> tuple[list[dict], list[dict]]:
    per_seed = []
    combined = []
    for split in SPLITS:
        for region in REGIONS:
            for metric_index, metric in enumerate(GAIN_METRICS):
                seed_values = {}
                for seed in SEEDS:
                    values = [
                        number(row, metric)
                        for row in utterances[(seed, split)]
                        if row["region"] == region
                    ]
                    values = [value for value in values if value is not None]
                    seed_values[seed] = values
                    per_seed.append(
                        {
                            "seed": seed,
                            "split": split,
                            "region": region,
                            "metric": metric,
                            **quantile_summary(values),
                        }
                    )
                result = hierarchical_bootstrap(
                    seed_values,
                    iterations,
                    random_seed + metric_index + 100 * REGIONS.index(region) + 1000 * SPLITS.index(split),
                )
                combined.append(
                    {"split": split, "region": region, "metric": metric, **result}
                )

    primary = [
        row for row in combined if row["region"] == "full" and row["metric"] in PRIMARY
    ]
    holm_adjust(primary)
    boundary = [
        row for row in combined if row["region"] == "boundary" and row["metric"] in PRIMARY
    ]
    holm_adjust(boundary)
    for row in combined:
        row.setdefault("holm_adjusted_p", None)
        row.setdefault("holm_significant_0p05", None)
        row["family"] = (
            "primary_full"
            if row in primary
            else "secondary_boundary"
            if row in boundary
            else "exploratory"
        )
    return per_seed, combined


def descriptive_rows(utterances: dict) -> list[dict]:
    output = []
    for split in SPLITS:
        for region in REGIONS:
            for metric in DESCRIPTIVE_METRICS:
                seed_means = []
                n = 0
                for seed in SEEDS:
                    values = [
                        number(row, metric)
                        for row in utterances[(seed, split)]
                        if row["region"] == region
                    ]
                    values = [value for value in values if value is not None]
                    if values:
                        seed_means.append(float(np.mean(values)))
                        n += len(values)
                output.append(
                    {
                        "split": split,
                        "region": region,
                        "metric": metric,
                        "n_seed_utterances": n,
                        "mean_of_seed_means": float(np.mean(seed_means)),
                        "seed_std": float(np.std(seed_means, ddof=1)),
                        "seed_42": seed_means[0],
                        "seed_1234": seed_means[1],
                        "seed_2026": seed_means[2],
                    }
                )
    return output


def codebook_summary(codebooks: dict) -> list[dict]:
    output = []
    for split in SPLITS:
        for region in ("full", "boundary", "non_boundary"):
            for codebook in range(16):
                rows = [
                    row
                    for seed in SEEDS
                    for row in codebooks[(seed, split)]
                    if row["region"] == region and int(row["codebook"]) == codebook
                ]
                seed_groups = {
                    seed: [
                        row
                        for row in codebooks[(seed, split)]
                        if row["region"] == region and int(row["codebook"]) == codebook
                    ]
                    for seed in SEEDS
                }
                record = {
                    "split": split,
                    "region": region,
                    "codebook": codebook,
                    "n_seed_utterances": len(rows),
                }
                for metric in (
                    "cfm_target_agreement",
                    "tcfm_target_agreement",
                    "target_agreement_gain",
                    "tcfm_vs_cfm_flip_rate",
                    "beneficial_flip_rate",
                    "harmful_flip_rate",
                    "target_code_distance_gain",
                    "correction_to_cfm_boundary_median",
                ):
                    seed_means = [
                        float(np.mean([float(row[metric]) for row in seed_groups[seed]]))
                        for seed in SEEDS
                    ]
                    record[metric] = float(np.mean(seed_means))
                    record[f"{metric}_seed_std"] = float(np.std(seed_means, ddof=1))
                output.append(record)
    return output


def plots(
    output_dir: Path,
    codebooks: list[dict],
    descriptive: list[dict],
    hierarchical: list[dict],
    candidate_name: str,
) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = {"clean": "#2878B5", "other": "#D1495B"}

    for split in SPLITS:
        rows = [row for row in codebooks if row["split"] == split and row["region"] == "full"]
        x = np.arange(16)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        width = 0.38
        ax.bar(x - width / 2, [row["cfm_target_agreement"] for row in rows], width, label="CFM+drift")
        ax.bar(
            x + width / 2,
            [row["tcfm_target_agreement"] for row in rows],
            width,
            label=candidate_name,
        )
        ax.set(xlabel="RVQ stage (Q0 is semantic)", ylabel="Target-code agreement", xticks=x)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / f"target_agreement_{split}.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.bar(x, [row["tcfm_vs_cfm_flip_rate"] for row in rows], color=colors[split])
        ax.set(
            xlabel="RVQ stage",
            ylabel=f"{candidate_name} vs CFM+drift flip rate",
            xticks=x,
        )
        fig.tight_layout()
        fig.savefig(figure_dir / f"code_flip_rate_{split}.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    region_order = ("boundary", "non_boundary", "first_second", "remaining_future")
    x = np.arange(len(region_order))
    width = 0.36
    for index, split in enumerate(SPLITS):
        values = []
        for region in region_order:
            row = next(
                row
                for row in descriptive
                if row["split"] == split
                and row["region"] == region
                and row["metric"] == "any_codebook_flip_rate"
            )
            values.append(row["mean_of_seed_means"])
        ax.bar(x + (index - 0.5) * width, values, width, label=f"test-{split}", color=colors[split])
    ax.set(xticks=x, xticklabels=[value.replace("_", " ") for value in region_order], ylabel="Any-codebook flip rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "region_flip_rates.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(PRIMARY), figsize=(15, 4.5))
    for axis, metric in zip(axes, PRIMARY):
        rows = [
            row
            for row in hierarchical
            if row["region"] == "full" and row["metric"] == metric
        ]
        effects = np.asarray([row["mean_seed_effect"] for row in rows])
        low = np.asarray([row["hierarchical_ci_low"] for row in rows])
        high = np.asarray([row["hierarchical_ci_high"] for row in rows])
        y = np.arange(len(rows))
        axis.errorbar(
            effects,
            y,
            xerr=[effects - low, high - effects],
            fmt="o",
            color="#333333",
            capsize=3,
        )
        axis.axvline(0, color="#999999", linewidth=1)
        axis.set(
            yticks=y,
            yticklabels=[f"test-{row['split']}" for row in rows],
            xlabel="Paired gain",
            title=metric.replace("_gain", "").replace("_", " "),
        )
    fig.suptitle(f"Positive effects favor {candidate_name}; each panel has its own scale")
    fig.tight_layout()
    fig.savefig(figure_dir / "quantization_primary_effects.png", dpi=180)
    plt.close(fig)


def write_summary(
    path: Path,
    hierarchical: list[dict],
    descriptive: list[dict],
    candidate_name: str,
) -> None:
    def lookup(rows, split, region, metric):
        return next(
            row
            for row in rows
            if row["split"] == split and row["region"] == region and row["metric"] == metric
        )

    with path.open("w") as handle:
        handle.write("# Quantization Bridge Summary\n\n")
        handle.write(
            "All effects use utterances as independent units and positive values favor "
            f"{candidate_name}. The primary Holm family contains three full-future "
            "mechanism metrics across two splits.\n\n"
        )
        handle.write("## Primary paired effects\n\n")
        handle.write("| Split | Metric | Effect | 95% CI | Seeds won | Holm p |\n")
        handle.write("|---|---|---:|---:|---:|---:|\n")
        for row in hierarchical:
            if row["family"] != "primary_full":
                continue
            handle.write(
                f"| test-{row['split']} | {row['metric']} | {row['mean_seed_effect']:.6g} | "
                f"[{row['hierarchical_ci_low']:.6g}, {row['hierarchical_ci_high']:.6g}] | "
                f"{row['winning_seeds']}/3 | {row['holm_adjusted_p']:.6g} |\n"
            )
        handle.write("\n## Quantizer survival diagnostics\n\n")
        handle.write("| Split | Any-code flip | Q0 flip | Changed codebooks | Median correction/boundary |\n")
        handle.write("|---|---:|---:|---:|---:|\n")
        for split in SPLITS:
            flip = lookup(descriptive, split, "full", "any_codebook_flip_rate")
            q0 = lookup(descriptive, split, "full", "q0_flip_rate")
            changed = lookup(descriptive, split, "full", "mean_changed_codebooks")
            ratio = lookup(descriptive, split, "full", "correction_to_cfm_boundary_median")
            handle.write(
                f"| test-{split} | {flip['mean_of_seed_means']:.4%} | "
                f"{q0['mean_of_seed_means']:.4%} | {changed['mean_of_seed_means']:.4f} | "
                f"{ratio['mean_of_seed_means']:.4f} |\n"
            )
        handle.write("\nInterpretation categories are assigned only after linkage and decoder-sensitivity results are available.\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quantization-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--candidate-name", default="TCFM")
    args = parser.parse_args()

    utterances, codebooks = load_all(args.quantization_root)
    per_seed, hierarchical = hierarchical_rows(utterances, args.iterations, args.seed)
    descriptive = descriptive_rows(utterances)
    per_codebook = codebook_summary(codebooks)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "quantization_per_seed.csv", per_seed)
    write_csv(args.output_dir / "quantization_hierarchical.csv", hierarchical)
    write_csv(args.output_dir / "quantization_descriptive.csv", descriptive)
    write_csv(args.output_dir / "per_codebook_summary.csv", per_codebook)
    plots(args.output_dir, per_codebook, descriptive, hierarchical, args.candidate_name)
    write_summary(
        args.output_dir / "QUANTIZATION_SUMMARY.md",
        hierarchical,
        descriptive,
        args.candidate_name,
    )
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "quantization_root": str(args.quantization_root.resolve()),
                "iterations": args.iterations,
                "seed": args.seed,
                "candidate_name": args.candidate_name,
                "primary_family": list(PRIMARY),
                "primary_region": "full",
                "primary_splits": list(SPLITS),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
