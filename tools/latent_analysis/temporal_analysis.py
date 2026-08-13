#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.latent_analysis.latent_io import load_sequences, write_csv, write_json
from tools.latent_analysis.analysis_statistics import paired_summary


def lag_autocorrelation(sequence: np.ndarray, max_lag: int) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=np.float64)
    if sequence.ndim == 1:
        sequence = sequence[:, None]
    centered = sequence - sequence.mean(axis=0, keepdims=True)
    denominator = np.square(centered).sum(axis=0)
    output = np.full((sequence.shape[1], max_lag + 1), np.nan, dtype=np.float64)
    output[:, 0] = 1.0
    for lag in range(1, max_lag + 1):
        if sequence.shape[0] <= lag:
            break
        numerator = (centered[:-lag] * centered[lag:]).sum(axis=0)
        output[:, lag] = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=denominator > 1e-12,
        )
    return output


def pooled_autocorrelation(sequences: list[np.ndarray], max_lag: int) -> np.ndarray:
    if not sequences:
        return np.empty((0, max_lag + 1))
    dimension = sequences[0].shape[1]
    sums = np.zeros((dimension, max_lag + 1), dtype=np.float64)
    counts = np.zeros((dimension, max_lag + 1), dtype=np.float64)
    for sequence in sequences:
        values = lag_autocorrelation(sequence, max_lag)
        valid = np.isfinite(values)
        sums[valid] += values[valid]
        counts[valid] += 1
    return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)


def characteristic_decay(acf: np.ndarray, threshold: float = np.e ** -1) -> np.ndarray:
    output = np.full(acf.shape[0], np.nan)
    for index, row in enumerate(acf):
        candidates = np.flatnonzero(row <= threshold)
        if candidates.size:
            output[index] = candidates[0]
    return output


def temporal_core(sequence: np.ndarray) -> dict[str, float]:
    y = np.asarray(sequence, dtype=np.float64)
    dy = np.diff(y, axis=0)
    ddy = np.diff(y, n=2, axis=0)
    adjacent = np.sum(y[1:] * y[:-1], axis=1) / np.maximum(
        np.linalg.norm(y[1:], axis=1) * np.linalg.norm(y[:-1], axis=1), 1e-12
    )
    dy_adjacent = np.sum(dy[1:] * dy[:-1], axis=1) / np.maximum(
        np.linalg.norm(dy[1:], axis=1) * np.linalg.norm(dy[:-1], axis=1), 1e-12
    ) if len(dy) > 1 else np.asarray([])
    return {
        "n_frames": int(len(y)),
        "frame_norm_mean": float(np.linalg.norm(y, axis=1).mean()),
        "motion_norm_mean": float(np.linalg.norm(dy, axis=1).mean()) if len(dy) else float("nan"),
        "curvature_norm_mean": float(np.linalg.norm(ddy, axis=1).mean()) if len(ddy) else float("nan"),
        "adjacent_frame_cosine_mean": float(adjacent.mean()) if len(adjacent) else float("nan"),
        "adjacent_motion_cosine_mean": float(dy_adjacent.mean()) if len(dy_adjacent) else float("nan"),
    }


def compute_psd(
    projected: list[np.ndarray], frame_rate: float, nperseg: int
) -> tuple[np.ndarray, np.ndarray]:
    spectra = []
    frequencies = None
    for sequence in projected:
        if sequence.shape[0] < 4:
            continue
        segment = min(nperseg, sequence.shape[0])
        frequencies, power = welch(sequence, fs=frame_rate, axis=0, nperseg=segment)
        spectra.append(power.T)
    if not spectra:
        return np.empty(0), np.empty((0, 0))
    min_bins = min(item.shape[1] for item in spectra)
    return frequencies[:min_bins], np.stack([item[:, :min_bins] for item in spectra]).mean(axis=0)


def band_statistics(
    frequencies: np.ndarray,
    power: np.ndarray,
    slow_max_hz: float,
    fast_min_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = np.maximum(power.sum(axis=1), 1e-12)
    centroid = (power * frequencies[None]).sum(axis=1) / total
    low = power[:, frequencies <= slow_max_hz].sum(axis=1) / total
    high = power[:, frequencies >= fast_min_hz].sum(axis=1) / total
    return centroid, low, high


def trajectory_error(
    prediction: np.ndarray, target: np.ndarray, indices: np.ndarray, order: int
) -> float:
    length = min(len(prediction), len(target))
    if length <= order:
        return float("nan")
    error = np.diff(prediction[:length], n=order, axis=0) - np.diff(target[:length], n=order, axis=0)
    return float(np.linalg.norm(error[:, indices], axis=1).mean())


def plot_temporal(
    method_results: dict,
    error_rows: list[dict],
    output_dir: Path,
) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, result in method_results.items():
        ax.plot(result["acf"][:, 1], label=method)
    ax.set(xlabel="Ground-truth PCA component", ylabel="Lag-1 autocorrelation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "lag1_autocorrelation_by_pc.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, result in method_results.items():
        ax.hist(result["centroid"], bins=20, alpha=0.35, density=True, label=method)
    ax.set(xlabel="Spectral centroid (Hz)", ylabel="Density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "spectral_centroid_distribution.png", dpi=180)
    plt.close(fig)

    for method, result in method_results.items():
        safe = method.replace("/", "_")
        fig, ax = plt.subplots(figsize=(9, 5))
        image = ax.imshow(result["acf"], aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
        ax.set(xlabel="Lag (frames)", ylabel="Ground-truth PCA component", title=f"{method}: autocorrelation")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(figure_dir / f"{safe}_autocorrelation_heatmap.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5))
        image = ax.imshow(np.log10(result["power"] + 1e-12), aspect="auto", origin="lower", cmap="magma")
        ax.set(xlabel="Frequency bin", ylabel="Ground-truth PCA component", title=f"{method}: log PSD")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(figure_dir / f"{safe}_psd_heatmap.png", dpi=180)
        plt.close(fig)

    if error_rows:
        labels = sorted({row["method"] for row in error_rows})
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for axis, metric in zip(axes, ("motion_error", "curvature_error")):
            x = np.arange(len(labels))
            for offset, subspace in zip((-0.25, 0, 0.25), ("slow", "fast", "full")):
                values = [
                    np.mean([r[metric] for r in error_rows if r["method"] == method and r["subspace"] == subspace])
                    for method in labels
                ]
                axis.bar(x + offset, values, width=0.24, label=subspace)
            axis.set_xticks(x, labels, rotation=20, ha="right")
            axis.set_title(metric.replace("_", " "))
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "slow_fast_trajectory_errors.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, help="method=path[:field]")
    parser.add_argument("--ground-truth-method", default="ground_truth")
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coordinate", choices=["flow_normalized", "raw_mimi"], default="flow_normalized")
    parser.add_argument("--pca-dim", type=int, default=128)
    parser.add_argument("--max-lag", type=int, default=20)
    parser.add_argument("--frame-rate", type=float, default=12.5)
    parser.add_argument("--welch-nperseg", type=int, default=64)
    parser.add_argument("--slow-max-hz", type=float, default=1.0)
    parser.add_argument("--fast-min-hz", type=float, default=3.0)
    parser.add_argument("--subspace-size", type=int, default=16)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pca = np.load(args.pca)
    mean = pca["mean"]
    basis = pca["eigenvectors"][:, : args.pca_dim]
    all_sequences = {}
    per_sample_rows = []
    method_results = {}
    pc_rows = []

    for spec in args.input:
        sequences = load_sequences(spec, REPO_ROOT, args.coordinate)
        method = sequences[0].method
        all_sequences[method] = {sequence.sample_id: sequence for sequence in sequences}
        dimension_acf = pooled_autocorrelation([sequence.latent for sequence in sequences], args.max_lag)
        projected = []
        for sequence in sequences:
            per_sample_rows.append({"sample_id": sequence.sample_id, "split": sequence.split, "method": method, **temporal_core(sequence.latent)})
            projected.append((sequence.latent - mean) @ basis)
        acf = pooled_autocorrelation(projected, args.max_lag)
        frequencies, power = compute_psd(projected, args.frame_rate, args.welch_nperseg)
        centroid, low, high = band_statistics(frequencies, power, args.slow_max_hz, args.fast_min_hz)
        decay = characteristic_decay(acf)
        method_results[method] = {
            "acf": acf,
            "frequencies": frequencies,
            "power": power,
            "centroid": centroid,
            "low": low,
            "high": high,
            "decay": decay,
        }
        for pc in range(args.pca_dim):
            pc_rows.append(
                {
                    "method": method,
                    "pc": pc + 1,
                    "lag1_autocorrelation": acf[pc, 1],
                    "decay_frames": decay[pc],
                    "spectral_centroid_hz": centroid[pc],
                    "low_frequency_ratio": low[pc],
                    "high_frequency_ratio": high[pc],
                }
            )
        write_csv(
            args.output_dir / f"{method}_autocorrelation.csv",
            [
                {"pc": pc + 1, "lag": lag, "autocorrelation": acf[pc, lag]}
                for pc in range(acf.shape[0])
                for lag in range(acf.shape[1])
            ],
        )
        write_csv(
            args.output_dir / f"{method}_dimension_autocorrelation.csv",
            [
                {"dimension": dimension, "lag": lag, "autocorrelation": dimension_acf[dimension, lag]}
                for dimension in range(dimension_acf.shape[0])
                for lag in range(dimension_acf.shape[1])
            ],
        )
        write_csv(
            args.output_dir / f"{method}_psd.csv",
            [
                {"pc": pc + 1, "frequency_hz": frequency, "power": power[pc, fi]}
                for pc in range(power.shape[0])
                for fi, frequency in enumerate(frequencies)
            ],
        )

    if args.ground_truth_method not in method_results:
        raise ValueError(f"ground-truth method {args.ground_truth_method!r} missing")
    gt = method_results[args.ground_truth_method]
    auto_slow = np.argsort(gt["acf"][:, 1])[::-1][: args.subspace_size]
    auto_fast = np.argsort(gt["acf"][:, 1])[: args.subspace_size]
    spectral_slow = np.argsort(gt["low"])[::-1][: args.subspace_size]
    spectral_fast = np.argsort(gt["high"])[::-1][: args.subspace_size]
    slow = spectral_slow
    fast = spectral_fast
    full = np.arange(args.pca_dim)

    target_map = all_sequences[args.ground_truth_method]
    error_rows = []
    for method, sequence_map in all_sequences.items():
        if method == args.ground_truth_method:
            continue
        for sample_id in sorted(set(target_map) & set(sequence_map)):
            target = (target_map[sample_id].latent - mean) @ basis
            prediction = (sequence_map[sample_id].latent - mean) @ basis
            for name, indices in (("slow", slow), ("fast", fast), ("full", full)):
                error_rows.append(
                    {
                        "sample_id": sample_id,
                        "method": method,
                        "subspace": name,
                        "motion_error": trajectory_error(prediction, target, indices, 1),
                        "curvature_error": trajectory_error(prediction, target, indices, 2),
                        "n_motion_frames": max(0, min(len(prediction), len(target)) - 1),
                        "n_curvature_frames": max(0, min(len(prediction), len(target)) - 2),
                    }
                )

    paired_rows = []
    methods = sorted({row["method"] for row in error_rows})
    for pair_index, (baseline, candidate) in enumerate(itertools.combinations(methods, 2)):
        for subspace in ("slow", "fast", "full"):
            for metric, frame_key in (("motion_error", "n_motion_frames"), ("curvature_error", "n_curvature_frames")):
                base = {
                    row["sample_id"]: row
                    for row in error_rows
                    if row["method"] == baseline and row["subspace"] == subspace
                }
                current = {
                    row["sample_id"]: row
                    for row in error_rows
                    if row["method"] == candidate and row["subspace"] == subspace
                }
                ids = sorted(set(base) & set(current))
                # Positive gain means the candidate has lower target-consistent error.
                differences = [base[sample_id][metric] - current[sample_id][metric] for sample_id in ids]
                paired_rows.append(
                    {
                        "baseline": baseline,
                        "candidate": candidate,
                        "subspace": subspace,
                        "metric": metric,
                        "n_valid_frames": int(sum(min(base[sample_id][frame_key], current[sample_id][frame_key]) for sample_id in ids)),
                        "difference_definition": "baseline_error_minus_candidate_error; positive favors candidate",
                        **paired_summary(differences, args.n_bootstrap, args.seed + pair_index),
                    }
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_sample_summary.csv", per_sample_rows)
    write_csv(args.output_dir / "pc_temporal_summary.csv", pc_rows)
    write_csv(args.output_dir / "slow_fast_trajectory_errors.csv", error_rows)
    write_csv(args.output_dir / "paired_trajectory_comparisons.csv", paired_rows)
    np.savez_compressed(
        args.output_dir / "slow_fast_subspaces.npz",
        autocorrelation_slow=auto_slow,
        autocorrelation_fast=auto_fast,
        spectral_slow=spectral_slow,
        spectral_fast=spectral_fast,
        overlap_slow=np.intersect1d(auto_slow, spectral_slow),
        overlap_fast=np.intersect1d(auto_fast, spectral_fast),
        pca_basis=basis,
        pca_mean=mean,
    )
    plot_temporal(method_results, error_rows, args.output_dir)
    write_json(
        args.output_dir / "metadata.json",
        {
            "inputs": args.input,
            "pca": args.pca,
            "coordinate": args.coordinate,
            "frame_rate": args.frame_rate,
            "frame_period_seconds": 1.0 / args.frame_rate,
            "slow_max_hz": args.slow_max_hz,
            "fast_min_hz": args.fast_min_hz,
            "autocorrelation_spectral_slow_overlap": len(np.intersect1d(auto_slow, spectral_slow)),
            "autocorrelation_spectral_fast_overlap": len(np.intersect1d(auto_fast, spectral_fast)),
        },
    )


if __name__ == "__main__":
    main()
