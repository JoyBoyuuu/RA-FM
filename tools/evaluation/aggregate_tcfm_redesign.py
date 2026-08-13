"""Aggregate matched TCFM metrics, natural calibration, FSD, and paired CIs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tcfm_redesign_metrics import frechet_distance


IDENTIFIERS = {
    "sample_id",
    "prompt_id",
    "method",
    "training_seed",
    "inference_seed",
    "split",
    "wav_path",
}

REPORT_METRICS = {
    "speaker_similarity",
    "speaker_1p0s_slope",
    "speaker_1p0s_final_minus_initial",
    "boundary_200ms_wavlm_cosine_distance_distance_to_natural_mean",
    "boundary_200ms_speaker_cosine_distance_distance_to_natural_mean",
    "boundary_200ms_logmel_window_l2_distance_to_natural_mean",
    "wavlm_acceleration_p95_distance_to_natural_mean",
    "silence_ratio",
    "generation_collapse",
    "genppl",
    "oracle_semantic_wer",
    "oracle_semantic_cer",
    "word_substitution_rate",
    "word_deletion_rate",
    "word_insertion_rate",
    "semantic_q0_frame_agreement",
    "semantic_q0_dtw_agreement",
}


def bootstrap_ci(values, rng, draws=2000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(samples, [0.025, 0.975]))


def scalar_columns(frame):
    output = []
    for column in frame.columns:
        if column in IDENTIFIERS or column.startswith("natural_"):
            continue
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.notna().any():
            frame[column] = converted.astype(float)
            output.append(column)
    return output


def natural_calibration(frame):
    calibrated = {}
    for column in list(frame.columns):
        if column.endswith("_valid") or column.endswith("_transition"):
            continue
        natural_column = f"natural_{column}"
        if natural_column not in frame:
            continue
        generated = pd.to_numeric(frame[column], errors="coerce")
        natural = pd.to_numeric(frame[natural_column], errors="coerce")
        distance_name = f"{column}_distance_to_natural_mean"
        z_name = f"{column}_natural_z"
        percentile_name = f"{column}_natural_percentile"
        calibrated[distance_name] = pd.Series(np.nan, index=frame.index, dtype=float)
        calibrated[z_name] = pd.Series(np.nan, index=frame.index, dtype=float)
        calibrated[percentile_name] = pd.Series(np.nan, index=frame.index, dtype=float)
        for split, indices in frame.groupby("split").groups.items():
            reference = natural.loc[indices].dropna().to_numpy(float)
            if not len(reference):
                continue
            mean = reference.mean()
            std = reference.std(ddof=1) if len(reference) > 1 else 0.0
            values = generated.loc[indices]
            calibrated[distance_name].loc[indices] = (values - mean).abs()
            calibrated[z_name].loc[indices] = (values - mean) / max(std, 1e-12)
            calibrated[percentile_name].loc[indices] = values.apply(
                lambda value: np.nan if pd.isna(value) else 100.0 * np.mean(reference <= value)
            )
    return pd.concat([frame.copy(), pd.DataFrame(calibrated, index=frame.index)], axis=1)


def summarize(frame, metrics, draws, seed):
    rng = np.random.default_rng(seed)
    rows = []
    keys = ["method", "split", "training_seed"]
    for group, part in frame.groupby(keys, dropna=False):
        for metric in metrics:
            values = pd.to_numeric(part[metric], errors="coerce").dropna().to_numpy(float)
            if not len(values):
                continue
            low, high = bootstrap_ci(values, rng, draws)
            rows.append(
                {
                    **dict(zip(keys, group)),
                    "metric": metric,
                    "n": len(values),
                    "mean": values.mean(),
                    "median": np.median(values),
                    "std": values.std(ddof=1) if len(values) > 1 else 0.0,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    return pd.DataFrame(rows)


def paired_base(frame, metrics, base_method, draws, seed):
    rng = np.random.default_rng(seed)
    rows = []
    base = frame[frame.method == base_method]
    pair_keys = ["prompt_id", "split", "inference_seed"]
    if base["training_seed"].nunique(dropna=False) > 1:
        pair_keys.append("training_seed")
    for method in sorted(set(frame.method) - {base_method}):
        for training_seed, candidate in frame[frame.method == method].groupby("training_seed"):
            merged = candidate.merge(base, on=pair_keys, suffixes=("_candidate", "_base"))
            for metric in metrics:
                left = pd.to_numeric(merged.get(f"{metric}_candidate"), errors="coerce")
                right = pd.to_numeric(merged.get(f"{metric}_base"), errors="coerce")
                difference = (left - right).dropna().to_numpy(float)
                if not len(difference):
                    continue
                low, high = bootstrap_ci(difference, rng, draws)
                rows.append(
                    {
                        "method": method,
                        "training_seed": training_seed,
                        "base_method": base_method,
                        "metric": metric,
                        "n_pairs": len(difference),
                        "mean_candidate_minus_base": difference.mean(),
                        "ci95_low": low,
                        "ci95_high": high,
                    }
                )
    return pd.DataFrame(rows)


def mean_over_seeds(frame, metrics):
    rows = []
    for (method, split), part in frame.groupby(["method", "split"], dropna=False):
        for metric in metrics:
            seed_means = (
                part.assign(_value=pd.to_numeric(part[metric], errors="coerce"))
                .groupby("training_seed")["_value"]
                .mean()
                .dropna()
                .to_numpy(float)
            )
            if not len(seed_means):
                continue
            rows.append(
                {
                    "method": method,
                    "split": split,
                    "metric": metric,
                    "training_seeds": len(seed_means),
                    "mean_over_seed_means": seed_means.mean(),
                    "std_over_seed_means": seed_means.std(ddof=1) if len(seed_means) > 1 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def hierarchical_paired(frame, metrics, base_method, draws, seed):
    rng = np.random.default_rng(seed)
    rows = []
    base = frame[frame.method == base_method]
    pair_keys = ["prompt_id", "split", "inference_seed"]
    if base["training_seed"].nunique(dropna=False) > 1:
        pair_keys.append("training_seed")
    for method in sorted(set(frame.method) - {base_method}):
        candidate = frame[frame.method == method]
        for metric in metrics:
            seed_deltas = []
            for _, seed_frame in candidate.groupby("training_seed"):
                merged = seed_frame.merge(base, on=pair_keys, suffixes=("_candidate", "_base"))
                left = pd.to_numeric(merged.get(f"{metric}_candidate"), errors="coerce")
                right = pd.to_numeric(merged.get(f"{metric}_base"), errors="coerce")
                values = (left - right).dropna().to_numpy(float)
                if len(values):
                    seed_deltas.append(values)
            if not seed_deltas:
                continue
            prompt_bootstrap = np.column_stack(
                [
                    rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
                    for values in seed_deltas
                ]
            )
            selected_seeds = rng.integers(
                0, len(seed_deltas), size=(draws, len(seed_deltas))
            )
            bootstrap = np.take_along_axis(
                prompt_bootstrap, selected_seeds, axis=1
            ).mean(axis=1)
            seed_effects = np.asarray([values.mean() for values in seed_deltas])
            rows.append(
                {
                    "method": method,
                    "base_method": base_method,
                    "metric": metric,
                    "training_seeds": len(seed_deltas),
                    "mean_seed_effect_candidate_minus_base": seed_effects.mean(),
                    "std_seed_effect": seed_effects.std(ddof=1) if len(seed_effects) > 1 else 0.0,
                    "winning_seeds_candidate_higher": int((seed_effects > 0).sum()),
                    "hierarchical_ci95_low": float(np.quantile(bootstrap, 0.025)),
                    "hierarchical_ci95_high": float(np.quantile(bootstrap, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def load_feature_dirs(feature_dirs):
    frames = []
    locations = {}
    for directory in map(Path, feature_dirs):
        path = directory / "per_sample_acoustic_metrics.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        run_dir = directory.parents[4]
        protocol = directory.parents[2].name
        split = directory.parents[1].name
        inference_seed_dir = directory.parent.name
        chunk = directory.name
        auxiliary_paths = [
            run_dir / "generated" / protocol / split / inference_seed_dir / chunk / "per_sample_metrics.csv"
        ]
        if protocol == "open_ended":
            auxiliary_paths.append(
                run_dir
                / "metrics"
                / "genppl"
                / split
                / inference_seed_dir
                / chunk
                / "per_sample_genppl.csv"
            )
        elif protocol == "oracle_semantic":
            auxiliary_paths.append(
                run_dir
                / "metrics"
                / "semantic_codes"
                / split
                / inference_seed_dir
                / chunk
                / "per_sample_semantic_code_realization.csv"
            )
        for auxiliary_path in auxiliary_paths:
            if not auxiliary_path.is_file():
                continue
            auxiliary = pd.read_csv(auxiliary_path)
            new_columns = [
                column
                for column in auxiliary.columns
                if column == "sample_id" or column not in frame.columns
            ]
            frame = frame.merge(
                auxiliary[new_columns], on="sample_id", how="left", validate="one_to_one"
            )
        frames.append(frame)
        for _, row in frame.iterrows():
            key = (
                str(row["method"]),
                str(row["training_seed"]),
                str(row["split"]),
                str(row["inference_seed"]),
                str(row["sample_id"]),
            )
            locations[key] = directory / "samples" / f"{row['sample_id']}.npz"
    return pd.concat(frames, ignore_index=True), locations


def compute_fsd(frame, locations):
    rows = []
    group_keys = ["method", "split", "training_seed"]
    for group, part in frame.groupby(group_keys, dropna=False):
        arrays = []
        for _, sample in part.iterrows():
            key = (
                str(sample["method"]),
                str(sample["training_seed"]),
                str(sample["split"]),
                str(sample["inference_seed"]),
                str(sample["sample_id"]),
            )
            path = locations.get(key)
            if path is not None and path.is_file():
                with np.load(path) as archive:
                    arrays.append({name: archive[name] for name in archive.files})
        if len(arrays) < 2:
            continue
        for representation in ("wavlm", "emotion2vec"):
            generated_key = f"generated_{representation}_embedding"
            natural_key = f"natural_{representation}_embedding"
            if generated_key not in arrays[0] or natural_key not in arrays[0]:
                continue
            generated = np.stack([array[generated_key] for array in arrays])
            natural = np.stack([array[natural_key] for array in arrays])
            rows.append(
                {
                    **dict(zip(group_keys, group)),
                    "representation": representation,
                    "n": len(arrays),
                    "fsd": frechet_distance(generated, natural),
                }
            )
    return pd.DataFrame(rows)


def markdown_table(frame, columns):
    if frame.empty:
        return "_No rows available._\n"
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in frame[columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows) + "\n"


def write_markdown_summary(path, frame, summary, fsd):
    selected = summary[summary.metric.isin(REPORT_METRICS)].copy()
    columns = [
        "method",
        "split",
        "training_seed",
        "metric",
        "n",
        "mean",
        "ci95_low",
        "ci95_high",
    ]
    lines = [
        "# TCFM Evaluation Summary",
        "",
        f"Samples: {len(frame)}",
        "",
        "All rows are reported per training seed. Use `mean_over_seeds.csv` and "
        "`hierarchical_paired_vs_base.csv` for multi-seed claims.",
        "",
        "## Core Scalar Metrics",
        "",
        markdown_table(selected, columns),
        "## Distribution-Level FSD",
        "",
        markdown_table(
            fsd,
            ["method", "split", "training_seed", "representation", "n", "fsd"],
        ),
        "Open-ended suffix-reference WER/CER are agreement diagnostics, not "
        "general intelligibility measures. Controlled WER/CER are interpreted "
        "only under fixed ground-truth future semantic conditions.",
        "",
    ]
    path.write_text("\n".join(lines))


def plot_speaker_drift(frame, output_dir):
    window_columns = sorted(
        column for column in frame.columns if column.startswith("speaker_") and column.endswith("s_slope")
    )
    if not window_columns:
        return
    for column in window_columns:
        figure, axis = plt.subplots(figsize=(7.2, 4.2))
        groups = frame.groupby("method")[column]
        labels, means, errors = [], [], []
        for label, values in groups:
            values = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
            if not len(values):
                continue
            labels.append(label)
            means.append(values.mean())
            errors.append(values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0)
        axis.errorbar(labels, means, yerr=errors, fmt="o", capsize=4)
        axis.axhline(0.0, color="#777777", linewidth=1)
        axis.set_ylabel("Speaker-similarity slope")
        axis.set_xlabel("System")
        axis.tick_params(axis="x", rotation=25)
        figure.tight_layout()
        figure.savefig(output_dir / f"{column}.png", dpi=180)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_dirs", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--base_method", default="base")
    parser.add_argument("--bootstrap_draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame, locations = load_feature_dirs(args.feature_dirs)
    frame = natural_calibration(frame)
    metrics = scalar_columns(frame)
    summary = summarize(frame, metrics, args.bootstrap_draws, args.seed)
    paired = paired_base(frame, metrics, args.base_method, args.bootstrap_draws, args.seed + 1)
    seed_summary = mean_over_seeds(frame, metrics)
    hierarchical = hierarchical_paired(
        frame, metrics, args.base_method, args.bootstrap_draws, args.seed + 2
    )
    fsd = compute_fsd(frame, locations)

    frame.to_csv(output_dir / "per_sample_calibrated.csv", index=False)
    summary.to_csv(output_dir / "scalar_summary.csv", index=False)
    paired.to_csv(output_dir / "paired_vs_base.csv", index=False)
    seed_summary.to_csv(output_dir / "mean_over_seeds.csv", index=False)
    hierarchical.to_csv(output_dir / "hierarchical_paired_vs_base.csv", index=False)
    fsd.to_csv(output_dir / "distribution_fsd.csv", index=False)
    plot_speaker_drift(frame, output_dir)
    write_markdown_summary(output_dir / "summary.md", frame, summary, fsd)
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(
            {
                "samples": len(frame),
                "methods": sorted(frame.method.unique().tolist()),
                "splits": sorted(frame.split.unique().tolist()),
                "metric_count": len(metrics),
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
