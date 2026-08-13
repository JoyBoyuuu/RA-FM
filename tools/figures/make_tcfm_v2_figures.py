import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEEDS = (42, 1234, 2026)
METHODS = ("base", "cfm", "tcfm")
COLORS = {"base": "#4C566A", "cfm": "#3B82A0", "tcfm": "#4F8A57"}
PRIMARY = (
    "wavlm_embedding_distance",
    "wavlm_cosine_similarity",
    "boundary_mfcc_transition_error",
    "boundary_log_f0_transition_error",
    "boundary_mel_motion_error",
    "boundary_mel_curvature_error",
)
LABELS = {
    "wavlm_embedding_distance": "WavLM distance",
    "wavlm_cosine_similarity": "WavLM cosine",
    "boundary_mfcc_transition_error": "Boundary MFCC error",
    "boundary_log_f0_transition_error": "Boundary log-F0 error",
    "boundary_mel_motion_error": "Boundary mel motion",
    "boundary_mel_curvature_error": "Boundary mel curvature",
    "future_mel_motion_error": "Future mel motion",
    "future_mel_curvature_error": "Future mel curvature",
}


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return np.nan


def save(figure, output_dir, name):
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(figure)


def model_family(model):
    if model == "base":
        return "base"
    return model.rsplit("_", 1)[-1]


def aggregate_method(summary_rows, split, metric):
    key = f"{metric}_mean"
    output = {}
    for method in METHODS:
        values = [
            number(row, key)
            for row in summary_rows
            if row["split"] == split and model_family(row["model"]) == method
        ]
        output[method] = float(np.nanmean(values))
    return output


def training_curves(result_root, output_dir):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for seed in SEEDS:
        for method in ("cfm", "tcfm"):
            payload = json.loads(
                (result_root / "training" / f"seed_{seed}" / method / "summary.json").read_text()
            )
            steps = [row["step"] for row in payload["history"]]
            cfm = [row["valid_cfm"] for row in payload["history"]]
            trajectory = [
                row["valid_motion"]
                + row["valid_curvature"]
                + row["valid_direction"]
                + row["valid_boundary"]
                for row in payload["history"]
            ]
            label = f"{method.upper()} seed {seed}"
            alpha = 0.95 if seed == 42 else 0.55
            axes[0].plot(steps, cfm, color=COLORS[method], alpha=alpha, label=label)
            axes[1].plot(steps, trajectory, color=COLORS[method], alpha=alpha, label=label)
    axes[0].set_title("Complete dev-clean CFM loss")
    axes[1].set_title("Complete dev-clean trajectory composite")
    for axis in axes:
        axis.set_xlabel("Training update")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Loss")
    axes[1].legend(ncol=2, fontsize=8)
    save(figure, output_dir, "01_training_validation_curves")


def checkpoint_stability(result_root, output_dir):
    rows = read_csv(result_root / "main_selection" / "top_three_checkpoints.csv")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for method in ("cfm", "tcfm"):
        subset = [row for row in rows if row["method"] == method]
        for seed in SEEDS:
            selected = [row for row in subset if int(row["seed"]) == seed]
            axes[0].scatter(
                [int(row["step"]) for row in selected],
                [seed] * len(selected),
                s=[80 if int(row["rank"]) == 1 else 35 for row in selected],
                color=COLORS[method],
                alpha=0.8,
                label=method.upper() if seed == SEEDS[0] else None,
            )
            axes[1].plot(
                [int(row["rank"]) for row in selected],
                [number(row, "selection_score") for row in selected],
                marker="o",
                color=COLORS[method],
                alpha=0.65,
            )
    axes[0].set_title("Top-three checkpoint locations")
    axes[0].set_xlabel("Update")
    axes[0].set_ylabel("Training seed")
    axes[0].set_yticks(SEEDS)
    axes[0].legend()
    axes[1].set_title("Top-three validation scores")
    axes[1].set_xlabel("Validation rank")
    axes[1].set_ylabel("Method-specific selection score")
    axes[1].set_xticks((1, 2, 3))
    for axis in axes:
        axis.grid(alpha=0.25)
    save(figure, output_dir, "02_checkpoint_stability")


def per_seed_effects(stat_root, output_dir):
    rows = read_csv(stat_root / "free_continuation" / "per_seed_paired.csv")
    figure, axes = plt.subplots(3, 2, figsize=(12, 11))
    for axis, metric in zip(axes.flat, PRIMARY):
        for split, marker in (("clean", "o"), ("other", "s")):
            subset = [
                row
                for row in rows
                if row["comparison"] == "tcfm_vs_cfm"
                and row["metric"] == metric
                and row["split"] == split
            ]
            subset.sort(key=lambda row: int(row["seed"]))
            axis.plot(
                [int(row["seed"]) for row in subset],
                [number(row, "mean_improvement") for row in subset],
                marker=marker,
                label=f"test-{split}",
            )
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(LABELS[metric])
        axis.set_xticks(SEEDS)
        axis.grid(alpha=0.2)
    axes[0, 0].legend()
    figure.suptitle("Per-seed TCFM - CFM paired effects (positive favors TCFM)", y=1.01)
    save(figure, output_dir, "03_per_seed_tcfm_cfm_effects")


def hierarchical_intervals(stat_root, output_dir):
    rows = read_csv(stat_root / "free_continuation" / "hierarchical_bootstrap.csv")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for axis, split in zip(axes, ("clean", "other")):
        subset = [
            row
            for row in rows
            if row["comparison"] == "tcfm_vs_cfm" and row["split"] == split and row["metric"] in PRIMARY
        ]
        subset.sort(key=lambda row: PRIMARY.index(row["metric"]))
        y = np.arange(len(subset))
        center = np.asarray([number(row, "mean_seed_effect") for row in subset])
        low = np.asarray([number(row, "hierarchical_ci_low") for row in subset])
        high = np.asarray([number(row, "hierarchical_ci_high") for row in subset])
        axis.errorbar(center, y, xerr=[center - low, high - center], fmt="o", color=COLORS["tcfm"], capsize=4)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(f"test-{split}")
        axis.set_xlabel("Oriented effect (positive favors TCFM)")
        axis.set_yticks(y, [LABELS[row["metric"]] for row in subset])
        axis.grid(axis="x", alpha=0.25)
    save(figure, output_dir, "04_hierarchical_bootstrap_intervals")


def paired_delta_distributions(result_root, output_dir):
    figure, axes = plt.subplots(3, 2, figsize=(12, 11))
    for axis, metric in zip(axes.flat, PRIMARY):
        distributions = []
        labels = []
        direction = "higher" if metric == "wavlm_cosine_similarity" else "lower"
        for split in ("clean", "other"):
            for seed in SEEDS:
                base_rows = read_csv(result_root / "decoded_test" / split / f"seed_{seed}_cfm" / "per_sample_metrics.csv")
                tcfm_rows = read_csv(result_root / "decoded_test" / split / f"seed_{seed}_tcfm" / "per_sample_metrics.csv")
                base = {row["sample_id"]: row for row in base_rows}
                tcfm = {row["sample_id"]: row for row in tcfm_rows}
                values = []
                for sample_id in sorted(set(base) & set(tcfm)):
                    left, right = number(base[sample_id], metric), number(tcfm[sample_id], metric)
                    if np.isnan(left) or np.isnan(right):
                        continue
                    values.append(right - left if direction == "higher" else left - right)
                distributions.append(values)
                labels.append(f"{split[0].upper()}{str(seed)[-2:]}")
        axis.boxplot(distributions, tick_labels=labels, showfliers=False)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(LABELS[metric])
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Prompt-level TCFM - CFM deltas", y=1.01)
    save(figure, output_dir, "05_paired_prompt_delta_distributions")


def grouped_metric_plot(summary_rows, metrics, output_dir, filename, title):
    figure, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 4.5))
    axes = np.atleast_1d(axes)
    for axis, metric in zip(axes, metrics):
        width = 0.24
        x = np.arange(2)
        for index, method in enumerate(METHODS):
            values = [aggregate_method(summary_rows, split, metric)[method] for split in ("clean", "other")]
            axis.bar(x + (index - 1) * width, values, width, color=COLORS[method], label=method.upper())
        axis.set_xticks(x, ("test-clean", "test-other"))
        axis.set_title(LABELS.get(metric, metric))
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend()
    figure.suptitle(title, y=1.01)
    save(figure, output_dir, filename)


def wer_tradeoff(summary_rows, output_dir):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, split in zip(axes, ("clean", "other")):
        for row in summary_rows:
            if row["split"] != split or model_family(row["model"]) not in METHODS:
                continue
            method = model_family(row["model"])
            axis.scatter(
                number(row, "corpus_wer"),
                number(row, "wavlm_embedding_distance_mean"),
                color=COLORS[method],
                marker="o" if method == "base" else ("s" if method == "cfm" else "^"),
                alpha=0.75,
            )
        axis.set_title(f"test-{split}")
        axis.set_xlabel("Reference-future lexical agreement WER")
        axis.set_ylabel("Paired WavLM distance")
        axis.grid(alpha=0.2)
    save(figure, output_dir, "09_wer_acoustic_tradeoff")


def correction_plot(stat_root, output_dir):
    rows = read_csv(stat_root / "latent_correction_summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for index, metric in enumerate(("cfm_correction_rms", "tcfm_incremental_correction_rms")):
        values = [number(row, "mean") for row in rows if row["metric"] == metric]
        axes[0].bar(np.arange(3) + (index - 0.5) * 0.32, values, 0.32, label=metric.replace("_", " "))
    axes[0].set_xticks(np.arange(3), [str(seed) for seed in SEEDS])
    axes[0].set_title("Endpoint correction magnitude")
    axes[0].set_xlabel("Training seed")
    axes[0].set_ylabel("RMS")
    axes[0].legend(fontsize=8)
    ratio = [number(row, "mean") for row in rows if row["metric"] == "incremental_to_cfm_ratio"]
    boundary = [number(row, "mean") for row in rows if row["metric"] == "tcfm_boundary_energy_fraction"]
    axes[1].bar(np.arange(3) - 0.16, ratio, 0.32, label="TCFM/CFM correction ratio")
    axes[1].bar(np.arange(3) + 0.16, boundary, 0.32, label="TCFM boundary energy fraction")
    axes[1].set_xticks(np.arange(3), [str(seed) for seed in SEEDS])
    axes[1].set_title("Incremental scale and concentration")
    axes[1].set_xlabel("Training seed")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
    save(figure, output_dir, "10_cfm_vs_tcfm_correction")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_root", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.result_root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    stat_root = args.result_root / "statistics"
    summaries = read_csv(stat_root / "free_continuation" / "method_summaries.csv")

    training_curves(args.result_root, output_dir)
    checkpoint_stability(args.result_root, output_dir)
    per_seed_effects(stat_root, output_dir)
    hierarchical_intervals(stat_root, output_dir)
    paired_delta_distributions(args.result_root, output_dir)
    grouped_metric_plot(
        summaries,
        ("wavlm_embedding_distance", "wavlm_cosine_similarity"),
        output_dir,
        "06_base_cfm_tcfm_wavlm",
        "Base, CFM, and TCFM acoustic representation metrics",
    )
    grouped_metric_plot(
        summaries,
        ("boundary_mfcc_transition_error", "boundary_log_f0_transition_error"),
        output_dir,
        "07_boundary_mfcc_f0",
        "Prefix-boundary continuity",
    )
    grouped_metric_plot(
        summaries,
        ("future_mel_motion_error", "future_mel_curvature_error"),
        output_dir,
        "08_full_future_motion_curvature",
        "Decoded full-future trajectory",
    )
    wer_tradeoff(summaries, output_dir)
    correction_plot(stat_root, output_dir)
    files = sorted(path.name for path in output_dir.iterdir() if path.suffix in {".png", ".pdf"})
    (output_dir / "figure_manifest.json").write_text(json.dumps({"files": files}, indent=2))
    print(output_dir)


if __name__ == "__main__":
    main()
