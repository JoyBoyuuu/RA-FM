#!/usr/bin/env python3
"""Link matched latent and quantization gains to paired decoded outcomes."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, rankdata, spearmanr

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from endpoint_losses import prefix_anchored_trajectory_loss
from tools.latent_analysis.analysis_statistics import holm_adjust

SEEDS = (42, 1234, 2026)
SPLITS = ("clean", "other")
TRAJECTORY_NAMES = ("motion", "curvature", "direction", "boundary_motion", "boundary_curvature")
FREE_OUTCOMES = {
    "free_wavlm_distance_gain": ("wavlm_embedding_distance", "lower"),
    "free_wavlm_cosine_gain": ("wavlm_cosine_similarity", "higher"),
    "free_boundary_mfcc_gain": ("boundary_mfcc_transition_error", "lower"),
    "free_boundary_f0_gain": ("boundary_log_f0_transition_error", "lower"),
    "free_boundary_mel_motion_gain": ("boundary_mel_motion_error", "lower"),
    "free_boundary_mel_curvature_gain": ("boundary_mel_curvature_error", "lower"),
    "free_future_mel_motion_gain": ("future_mel_motion_error", "lower"),
    "free_future_mel_curvature_gain": ("future_mel_curvature_error", "lower"),
}
CONTROLLED_OUTCOMES = {
    "controlled_wavlm_distance_gain": ("wavlm_embedding_distance", "lower"),
    "controlled_wavlm_cosine_gain": ("wavlm_cosine_similarity", "higher"),
    "controlled_boundary_mfcc_gain": ("boundary_mfcc_transition_error", "lower"),
    "controlled_boundary_f0_gain": ("boundary_log_f0_transition_error", "lower"),
    "controlled_boundary_mel_motion_gain": ("boundary_mel_motion_error", "lower"),
    "controlled_boundary_mel_curvature_gain": ("boundary_mel_curvature_error", "lower"),
    "controlled_wer_gain": ("wer", "lower"),
    "controlled_cer_gain": ("cer", "lower"),
}
PREDICTORS = (
    "latent_motion_gain",
    "latent_curvature_gain",
    "latent_direction_gain",
    "latent_boundary_motion_gain",
    "latent_boundary_curvature_gain",
    "correction_rms_raw",
    "boundary_correction_fraction_raw",
    "slow_subspace_correction_rms",
    "fast_subspace_correction_rms",
    "code_target_agreement_gain",
    "target_code_distance_gain",
    "target_cell_boundary_gain",
    "beneficial_flip_rate",
    "harmful_flip_rate",
)
PRIMARY_PAIRS = {
    ("latent_motion_gain", "free_future_mel_motion_gain"),
    ("latent_curvature_gain", "free_future_mel_curvature_gain"),
    ("latent_boundary_motion_gain", "free_boundary_mel_motion_gain"),
    ("latent_boundary_curvature_gain", "free_boundary_mel_curvature_gain"),
    ("code_target_agreement_gain", "controlled_wavlm_distance_gain"),
    ("code_target_agreement_gain", "controlled_wavlm_cosine_gain"),
    ("target_code_distance_gain", "controlled_wavlm_distance_gain"),
    ("target_code_distance_gain", "controlled_wavlm_cosine_gain"),
}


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


def trajectory_metrics(endpoint: torch.Tensor, target: torch.Tensor, prefix: torch.Tensor) -> dict[str, float]:
    mask = torch.ones(1, target.shape[0], dtype=torch.bool)
    result = prefix_anchored_trajectory_loss(
        endpoint.unsqueeze(0),
        target.unsqueeze(0),
        mask,
        prefix.unsqueeze(0),
        boundary_frames=16,
        curvature_weight=0.5,
        direction_weight=0.1,
    )
    return {name: float(result[name].item()) for name in TRAJECTORY_NAMES}


def endpoint_predictors(record: dict, std: np.ndarray, pca: np.ndarray, slow: np.ndarray, fast: np.ndarray) -> dict[str, float]:
    target = record["target"].float()
    cfm = record["cfm_drift"].float()
    tcfm = record["tcfm"].float()
    prefix = record["prefix_last_two"].float()
    base_metrics = trajectory_metrics(cfm, target, prefix)
    candidate_metrics = trajectory_metrics(tcfm, target, prefix)
    correction_raw = (tcfm.numpy() - cfm.numpy()) * std
    energy = np.square(correction_raw).sum(axis=1)
    boundary = min(16, len(energy))
    projected = correction_raw @ pca
    output = {
        f"latent_{name}_gain": base_metrics[name] - candidate_metrics[name]
        for name in TRAJECTORY_NAMES
    }
    output.update(
        {
            "correction_rms_raw": float(np.sqrt(np.mean(np.square(correction_raw)))),
            "boundary_correction_fraction_raw": float(energy[:boundary].sum() / max(energy.sum(), 1e-12)),
            "slow_subspace_correction_rms": float(np.sqrt(np.mean(np.square(projected[:, slow])))),
            "fast_subspace_correction_rms": float(np.sqrt(np.mean(np.square(projected[:, fast])))),
        }
    )
    return output


def quantization_map(path: Path) -> dict[tuple[str, str], dict]:
    rows = read_csv(path)
    return {(row["sample_id"], row["region"]): row for row in rows}


def decoded_map(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    return {row["prompt_id"]: row for row in read_csv(path)}


def append_outcomes(row: dict, baseline: dict | None, candidate: dict | None, definitions: dict) -> None:
    for output, (metric, direction) in definitions.items():
        if baseline is None or candidate is None:
            row[output] = math.nan
            row[f"baseline_{output}"] = math.nan
            continue
        base = number(baseline, metric)
        current = number(candidate, metric)
        if base is None or current is None:
            row[output] = math.nan
            row[f"baseline_{output}"] = math.nan
            continue
        row[output] = base - current if direction == "lower" else current - base
        row[f"baseline_{output}"] = base if direction == "lower" else -base


def build_dataset(result_root: Path, source_root: Path) -> list[dict]:
    pca_payload = np.load(result_root / "decoder_sensitivity/dev_geometry/pca/ground_truth_pca.npz")
    pca = pca_payload["eigenvectors"]
    subspaces = np.load(result_root / "decoder_sensitivity/dev_geometry/temporal/slow_fast_subspaces.npz")
    slow, fast = subspaces["spectral_slow"], subspaces["spectral_fast"]
    std = np.load(REPO_ROOT / "statistics/mimi_std.npy").astype(np.float32)
    rows = []
    for seed in SEEDS:
        for split in SPLITS:
            endpoint_payload = torch.load(
                result_root / f"endpoints/seed_{seed}/test_{split}.pt",
                map_location="cpu",
                weights_only=False,
            )
            quant = quantization_map(
                result_root / f"quantization/seed_{seed}/test_{split}/per_utterance.csv"
            )
            free_base = decoded_map(
                source_root / f"decoded_test/{split}/seed_{seed}_cfm_drift/per_sample_metrics.csv"
            )
            free_candidate = decoded_map(
                source_root / f"decoded_test/{split}/seed_{seed}_tcfm/per_sample_metrics.csv"
            )
            controlled_base_path = (
                result_root / f"controlled_evaluation/{split}/seed_{seed}_cfm_drift/per_sample_metrics.csv"
            )
            controlled_base = decoded_map(controlled_base_path)
            controlled_candidate = decoded_map(
                source_root / f"controlled_intelligibility/{split}/seed_{seed}_tcfm/per_sample_metrics.csv"
            )
            for record in endpoint_payload["records"]:
                sample_id = record["sample_id"]
                full = quant[(sample_id, "full")]
                boundary = quant[(sample_id, "boundary")]
                row = {
                    "sample_id": sample_id,
                    "seed": seed,
                    "split": split,
                    **endpoint_predictors(record, std, pca, slow, fast),
                    "code_target_agreement_gain": float(full["code_target_agreement_gain"]),
                    "q0_target_agreement_gain": float(full["q0_target_agreement_gain"]),
                    "target_code_distance_gain": float(full["target_code_distance_gain"]),
                    "target_cell_boundary_gain": float(full["target_cell_boundary_gain"]),
                    "beneficial_flip_rate": float(full["beneficial_flip_rate"]),
                    "harmful_flip_rate": float(full["harmful_flip_rate"]),
                    "boundary_code_target_agreement_gain": float(boundary["code_target_agreement_gain"]),
                    "boundary_target_code_distance_gain": float(boundary["target_code_distance_gain"]),
                }
                append_outcomes(row, free_base.get(sample_id), free_candidate.get(sample_id), FREE_OUTCOMES)
                append_outcomes(
                    row,
                    controlled_base.get(sample_id),
                    controlled_candidate.get(sample_id),
                    CONTROLLED_OUTCOMES,
                )
                rows.append(row)
    return rows


def residualize(values: np.ndarray, control: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(control)), control])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients


def correlation(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if len(x) < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return math.nan
    return float(pearsonr(x, y).statistic if method == "pearson" else spearmanr(x, y).statistic)


def bootstrap_seed_correlations(
    groups: dict[int, tuple[np.ndarray, np.ndarray]], method: str, iterations: int, seed: int
) -> tuple[float, float, float, list[float], float]:
    rng = np.random.default_rng(seed)
    per_seed = [correlation(*groups[value], method) for value in SEEDS]
    seed_draws = []
    for training_seed in SEEDS:
        x, y = groups[training_seed]
        if method == "spearman":
            x, y = rankdata(x), rankdata(y)
        values = []
        for start in range(0, iterations, 256):
            batch = min(256, iterations - start)
            indices = rng.integers(0, len(x), size=(batch, len(x)))
            xb, yb = x[indices], y[indices]
            xb = xb - xb.mean(axis=1, keepdims=True)
            yb = yb - yb.mean(axis=1, keepdims=True)
            denominator = np.sqrt(np.square(xb).sum(axis=1) * np.square(yb).sum(axis=1))
            values.append(np.divide((xb * yb).sum(axis=1), denominator, out=np.full(batch, np.nan), where=denominator > 1e-12))
        seed_draws.append(np.concatenate(values))
    seed_draws = np.stack(seed_draws, axis=0)
    selected = rng.integers(0, len(SEEDS), size=(iterations, len(SEEDS)))
    columns = np.arange(iterations)[:, None]
    draws = seed_draws[selected, columns].mean(axis=1)
    draws = draws[np.isfinite(draws)]
    effect = float(np.nanmean(per_seed))
    p_value = min(1.0, 2.0 * min(float((draws <= 0).mean()), float((draws >= 0).mean())))
    return effect, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), per_seed, p_value


def analyze(rows: list[dict], iterations: int, seed: int) -> tuple[list[dict], list[dict]]:
    outcomes = {**FREE_OUTCOMES, **CONTROLLED_OUTCOMES}
    correlations = []
    quartiles = []
    for split_index, split in enumerate(SPLITS):
        split_rows = [row for row in rows if row["split"] == split]
        for predictor_index, predictor in enumerate(PREDICTORS):
            for outcome_index, outcome in enumerate(outcomes):
                groups = {}
                partial_groups = {}
                for training_seed in SEEDS:
                    subset = [row for row in split_rows if row["seed"] == training_seed]
                    triples = [
                        (number(row, predictor), number(row, outcome), number(row, f"baseline_{outcome}"))
                        for row in subset
                    ]
                    triples = [value for value in triples if all(item is not None for item in value)]
                    if len(triples) < 8:
                        continue
                    array = np.asarray(triples, dtype=np.float64)
                    groups[training_seed] = (array[:, 0], array[:, 1])
                    partial_groups[training_seed] = (
                        residualize(array[:, 0], array[:, 2]),
                        residualize(array[:, 1], array[:, 2]),
                    )
                if set(groups) != set(SEEDS):
                    continue
                pair_seed = seed + split_index * 100000 + predictor_index * 1000 + outcome_index * 10
                is_primary = (predictor, outcome) in PRIMARY_PAIRS
                for method_index, method in enumerate(("pearson", "spearman")):
                    if is_primary:
                        effect, low, high, per_seed, p_value = bootstrap_seed_correlations(
                            groups, method, iterations, pair_seed + method_index
                        )
                        partial, partial_low, partial_high, _, partial_p = bootstrap_seed_correlations(
                            partial_groups, method, iterations, pair_seed + method_index + 2
                        )
                    else:
                        per_seed = [correlation(*groups[value], method) for value in SEEDS]
                        effect = float(np.nanmean(per_seed))
                        low = high = p_value = math.nan
                        partial_seed = [correlation(*partial_groups[value], method) for value in SEEDS]
                        partial = float(np.nanmean(partial_seed))
                        partial_low = partial_high = partial_p = math.nan
                    correlations.append(
                        {
                            "split": split,
                            "predictor": predictor,
                            "outcome": outcome,
                            "method": method,
                            "n_per_seed": len(groups[42][0]),
                            "effect": effect,
                            "ci_low": low,
                            "ci_high": high,
                            "bootstrap_p": p_value,
                            "seed_42": per_seed[0],
                            "seed_1234": per_seed[1],
                            "seed_2026": per_seed[2],
                            "partial_effect": partial,
                            "partial_ci_low": partial_low,
                            "partial_ci_high": partial_high,
                            "partial_bootstrap_p": partial_p,
                            "primary_pair": is_primary,
                        }
                    )
                pooled = np.concatenate([groups[value][0] for value in SEEDS])
                pooled_outcome = np.concatenate([groups[value][1] for value in SEEDS])
                low_cut, high_cut = np.quantile(pooled, [0.25, 0.75])
                bottom = pooled_outcome[pooled <= low_cut]
                top = pooled_outcome[pooled >= high_cut]
                quartiles.append(
                    {
                        "split": split,
                        "predictor": predictor,
                        "outcome": outcome,
                        "bottom25_n": len(bottom),
                        "top25_n": len(top),
                        "bottom25_outcome_mean": float(bottom.mean()),
                        "top25_outcome_mean": float(top.mean()),
                        "top_minus_bottom": float(top.mean() - bottom.mean()),
                    }
                )
    primary = [row for row in correlations if row["primary_pair"] and row["method"] == "spearman"]
    adjusted = holm_adjust([row["bootstrap_p"] for row in primary])
    for row, value in zip(primary, adjusted):
        row["holm_adjusted_p"] = float(value)
        row["holm_significant_0p05"] = bool(value < 0.05)
    for row in correlations:
        row.setdefault("holm_adjusted_p", None)
        row.setdefault("holm_significant_0p05", None)
    return correlations, quartiles


def write_summary(path: Path, correlations: list[dict]) -> None:
    primary = [row for row in correlations if row["primary_pair"] and row["method"] == "spearman"]
    with path.open("w") as handle:
        handle.write("# Latent-to-Decoded Linkage Summary\n\n")
        handle.write("Positive correlations mean larger mechanism gains are associated with larger decoded gains. Seeds and utterances are hierarchically bootstrapped.\n\n")
        handle.write("| Split | Predictor | Outcome | Spearman | 95% CI | Holm p | Partial | Partial 95% CI |\n")
        handle.write("|---|---|---|---:|---:|---:|---:|---:|\n")
        for row in primary:
            handle.write(
                f"| test-{row['split']} | {row['predictor']} | {row['outcome']} | "
                f"{row['effect']:.4f} | [{row['ci_low']:.4f}, {row['ci_high']:.4f}] | "
                f"{row['holm_adjusted_p']:.4g} | {row['partial_effect']:.4f} | "
                f"[{row['partial_ci_low']:.4f}, {row['partial_ci_high']:.4f}] |\n"
            )


def plot_heatmaps(output_dir: Path, correlations: list[dict]) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    outcomes = list({**FREE_OUTCOMES, **CONTROLLED_OUTCOMES})
    groups = {
        "raw_latent": [
            "latent_motion_gain",
            "latent_curvature_gain",
            "latent_direction_gain",
            "latent_boundary_motion_gain",
            "latent_boundary_curvature_gain",
        ],
        "quantization": [
            "code_target_agreement_gain",
            "target_code_distance_gain",
            "target_cell_boundary_gain",
            "beneficial_flip_rate",
            "harmful_flip_rate",
        ],
        "correction_subspace": [
            "correction_rms_raw",
            "boundary_correction_fraction_raw",
            "slow_subspace_correction_rms",
            "fast_subspace_correction_rms",
        ],
    }
    selected = [row for row in correlations if row["method"] == "spearman"]
    for name, predictors in groups.items():
        fig, axes = plt.subplots(2, 1, figsize=(16, max(5.5, len(predictors) * 1.25 + 2)))
        for axis, split in zip(axes, SPLITS):
            matrix = np.full((len(predictors), len(outcomes)), np.nan)
            lookup = {
                (row["predictor"], row["outcome"]): row["effect"]
                for row in selected
                if row["split"] == split
            }
            for i, predictor in enumerate(predictors):
                for j, outcome in enumerate(outcomes):
                    matrix[i, j] = lookup.get((predictor, outcome), np.nan)
            image = axis.imshow(matrix, cmap="RdBu_r", vmin=-0.15, vmax=0.15, aspect="auto")
            axis.set(
                yticks=np.arange(len(predictors)),
                yticklabels=[value.replace("_", " ") for value in predictors],
                xticks=np.arange(len(outcomes)),
                xticklabels=[value.replace("_gain", "").replace("_", " ") for value in outcomes],
                title=f"test-{split}",
            )
            axis.tick_params(axis="x", rotation=55, labelsize=7)
            axis.tick_params(axis="y", labelsize=8)
        fig.colorbar(image, ax=axes, label="Spearman correlation", shrink=0.75)
        fig.suptitle(f"{name.replace('_', ' ').title()} to decoded-gain linkage")
        fig.subplots_adjust(left=0.20, right=0.93, bottom=0.28, top=0.88, hspace=0.45)
        fig.savefig(figure_dir / f"{name}_vs_decoded_heatmap.png", dpi=180)
        plt.close(fig)

    primary_predictors = [
        "latent_motion_gain",
        "latent_curvature_gain",
        "code_target_agreement_gain",
        "target_code_distance_gain",
        "slow_subspace_correction_rms",
        "fast_subspace_correction_rms",
    ]
    primary_outcomes = [
        "free_wavlm_distance_gain",
        "free_boundary_mel_motion_gain",
        "free_future_mel_curvature_gain",
        "controlled_wavlm_distance_gain",
        "controlled_wavlm_cosine_gain",
        "controlled_boundary_mel_motion_gain",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, split in zip(axes, SPLITS):
        lookup = {
            (row["predictor"], row["outcome"]): row["effect"]
            for row in selected
            if row["split"] == split
        }
        matrix = np.asarray(
            [[lookup.get((predictor, outcome), np.nan) for outcome in primary_outcomes] for predictor in primary_predictors]
        )
        image = axis.imshow(matrix, cmap="RdBu_r", vmin=-0.15, vmax=0.15, aspect="auto")
        axis.set(
            yticks=np.arange(len(primary_predictors)),
            yticklabels=[value.replace("_", " ") for value in primary_predictors],
            xticks=np.arange(len(primary_outcomes)),
            xticklabels=[value.replace("_gain", "").replace("_", " ") for value in primary_outcomes],
            title=f"test-{split}",
        )
        axis.tick_params(axis="x", rotation=50, labelsize=7)
        axis.tick_params(axis="y", labelsize=8)
    fig.colorbar(image, ax=axes, label="Spearman correlation", shrink=0.75)
    fig.suptitle("Split-specific mechanism-to-decoded linkage")
    fig.subplots_adjust(left=0.18, right=0.92, bottom=0.30, top=0.86, wspace=0.35)
    fig.savefig(figure_dir / "split_specific_associations.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    rows = build_dataset(args.result_root, args.source_root)
    correlations, quartiles = analyze(rows, args.iterations, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "paired_dataset.csv", rows)
    write_csv(args.output_dir / "correlations.csv", correlations)
    write_csv(args.output_dir / "quartile_analysis.csv", quartiles)
    write_summary(args.output_dir / "LINKAGE_SUMMARY.md", correlations)
    plot_heatmaps(args.output_dir, correlations)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "rows": len(rows),
                "iterations": args.iterations,
                "seeds": list(SEEDS),
                "splits": list(SPLITS),
                "primary_pairs": sorted([list(value) for value in PRIMARY_PAIRS]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
