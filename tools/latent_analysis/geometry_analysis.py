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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.latent_analysis.latent_io import (
    deterministic_frame_sample,
    load_sequences,
    write_csv,
    write_json,
)
from tools.latent_analysis.analysis_statistics import effective_ranks, explained_variance_dimensions


def fit_geometry(frames: np.ndarray, eigen_floor: float) -> dict:
    if frames.ndim != 2 or frames.shape[1] != 512:
        raise ValueError(f"expected [N,512], got {frames.shape}")
    mean = frames.mean(axis=0, dtype=np.float64)
    centered = frames.astype(np.float64) - mean
    covariance = centered.T @ centered / max(frames.shape[0] - 1, 1)
    std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    denominator = np.outer(std, std)
    correlation = np.divide(
        covariance,
        denominator,
        out=np.zeros_like(covariance),
        where=denominator > eigen_floor,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    stable_floor = max(float(eigenvalues[0]) * eigen_floor, eigen_floor)
    condition = float(eigenvalues[0] / max(float(eigenvalues[-1]), stable_floor))
    mask = ~np.eye(correlation.shape[0], dtype=bool)
    norms = np.linalg.norm(frames, axis=1)
    return {
        "mean": mean,
        "std": std,
        "minimum": frames.min(axis=0),
        "maximum": frames.max(axis=0),
        "covariance": covariance,
        "correlation": correlation,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "condition_number_floored": condition,
        "mean_abs_offdiag_correlation": float(np.abs(correlation[mask]).mean()),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std(ddof=1)) if norms.size > 1 else 0.0,
        "norm_median": float(np.median(norms)),
        "norm_q90": float(np.quantile(norms, 0.9)),
    }


def subspace_metrics(left: dict, right: dict, ranks: list[int]) -> list[dict]:
    rows = []
    for rank in ranks:
        a = left["eigenvectors"][:, :rank]
        b = right["eigenvectors"][:, :rank]
        singular = np.linalg.svd(a.T @ b, compute_uv=False)
        singular = np.clip(singular, 0.0, 1.0)
        angles = np.degrees(np.arccos(singular))
        projection_distance = np.linalg.norm(a @ a.T - b @ b.T, ord="fro") / np.sqrt(2 * rank)
        rows.append(
            {
                "rank": rank,
                "mean_principal_angle_deg": float(angles.mean()),
                "max_principal_angle_deg": float(angles.max()),
                "projection_distance_normalized": float(projection_distance),
                "mean_squared_cosine": float(np.square(singular).mean()),
            }
        )
    return rows


def plot_outputs(results: dict[str, dict], output_dir: Path, comparison_rows: list[dict] | None = None) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(results), 2)))

    fig, ax = plt.subplots(figsize=(8, 5))
    for color, (method, result) in zip(colors, results.items()):
        ax.semilogy(np.arange(1, 513), np.maximum(result["eigenvalues"], 1e-12), label=method, color=color)
    ax.set(xlabel="Principal component", ylabel="Covariance eigenvalue", title="Mimi latent eigenspectrum")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "scree_plot.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for color, (method, result) in zip(colors, results.items()):
        values = result["eigenvalues"]
        ax.plot(np.arange(1, 513), np.cumsum(values) / max(values.sum(), 1e-12), label=method, color=color)
    for level in (0.5, 0.8, 0.9, 0.95, 0.99):
        ax.axhline(level, color="#cccccc", linewidth=0.6)
    ax.set(xlabel="Number of PCs", ylabel="Cumulative explained variance", ylim=(0, 1.01))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "cumulative_explained_variance.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for color, (method, result) in zip(colors, results.items()):
        ax.hist(np.square(result["std"]), bins=50, alpha=0.35, label=method, color=color)
    ax.set(xlabel="Per-dimension variance", ylabel="Dimension count")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "per_dimension_variance_histogram.png", dpi=180)
    plt.close(fig)

    for method, result in results.items():
        safe = method.replace("/", "_")
        for key, title, limit in (
            ("covariance", "Covariance", None),
            ("correlation", "Correlation", (-1, 1)),
        ):
            fig, ax = plt.subplots(figsize=(7, 6))
            kwargs = {"cmap": "coolwarm", "aspect": "auto"}
            if limit:
                kwargs.update(vmin=limit[0], vmax=limit[1])
            image = ax.imshow(result[key], **kwargs)
            ax.set_title(f"{method}: {title}")
            fig.colorbar(image, ax=ax, shrink=0.8)
            fig.tight_layout()
            fig.savefig(figure_dir / f"{safe}_{key}_heatmap.png", dpi=180)
            plt.close(fig)

    labels = list(results)
    pr = [effective_ranks(results[name]["eigenvalues"])["participation_ratio"] for name in labels]
    entropy = [effective_ranks(results[name]["eigenvalues"])["entropy"] for name in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.4), 5))
    ax.bar(x - 0.18, pr, width=0.36, label="Participation ratio")
    ax.bar(x + 0.18, entropy, width=0.36, label="Entropy effective rank")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("Effective dimensions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "effective_rank_comparison.png", dpi=180)
    plt.close(fig)

    if comparison_rows:
        fig, ax = plt.subplots(figsize=(9, 5))
        pairs = sorted({(row["method_a"], row["method_b"]) for row in comparison_rows})
        for left, right in pairs:
            subset = [row for row in comparison_rows if row["method_a"] == left and row["method_b"] == right]
            ax.plot(
                [int(row["rank"]) for row in subset],
                [float(row["mean_principal_angle_deg"]) for row in subset],
                marker="o",
                label=f"{left} vs {right}",
            )
        ax.set(xlabel="Compared leading-subspace rank", ylabel="Mean principal angle (degrees)")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(figure_dir / "principal_angle_comparison.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, help="method=path[:field]")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coordinate", choices=["flow_normalized", "raw_mimi"], default="flow_normalized")
    parser.add_argument("--max-frames", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eigen-floor", type=float, default=1e-12)
    parser.add_argument("--subspace-ranks", type=int, nargs="+", default=[16, 32, 64, 128])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    summary_rows = []
    for input_index, spec in enumerate(args.input):
        sequences = load_sequences(spec, REPO_ROOT, args.coordinate)
        method = sequences[0].method
        frames = deterministic_frame_sample(sequences, args.max_frames, args.seed + input_index)
        result = fit_geometry(frames, args.eigen_floor)
        results[method] = result
        ranks = effective_ranks(result["eigenvalues"])
        dimensions = explained_variance_dimensions(result["eigenvalues"])
        summary_rows.append(
            {
                "method": method,
                "coordinate": args.coordinate,
                "n_utterances": len(sequences),
                "n_frames": int(frames.shape[0]),
                **dimensions,
                "participation_ratio_rank": ranks["participation_ratio"],
                "entropy_effective_rank": ranks["entropy"],
                "condition_number_floored": result["condition_number_floored"],
                "mean_abs_offdiag_correlation": result["mean_abs_offdiag_correlation"],
                "frame_norm_mean": result["norm_mean"],
                "frame_norm_std": result["norm_std"],
                "frame_norm_median": result["norm_median"],
                "frame_norm_q90": result["norm_q90"],
            }
        )
        np.save(args.output_dir / f"{method}_covariance.npy", result["covariance"])
        np.save(args.output_dir / f"{method}_correlation.npy", result["correlation"])
        np.savez_compressed(
            args.output_dir / f"{method}_pca.npz",
            mean=result["mean"],
            eigenvalues=result["eigenvalues"],
            eigenvectors=result["eigenvectors"],
            coordinate=args.coordinate,
        )
        write_csv(
            args.output_dir / f"{method}_per_dimension.csv",
            [
                {
                    "dimension": index,
                    "mean": result["mean"][index],
                    "std": result["std"][index],
                    "minimum": result["minimum"][index],
                    "maximum": result["maximum"][index],
                }
                for index in range(512)
            ],
        )
        write_csv(
            args.output_dir / f"{method}_pca_eigenvalues.csv",
            [
                {
                    "pc": index + 1,
                    "eigenvalue": value,
                    "explained_variance_ratio": value / max(result["eigenvalues"].sum(), 1e-12),
                }
                for index, value in enumerate(result["eigenvalues"])
            ],
        )

    comparison_rows = []
    for left_name, right_name in itertools.combinations(results, 2):
        left, right = results[left_name], results[right_name]
        covariance_distance = np.linalg.norm(left["covariance"] - right["covariance"], ord="fro")
        scale = max(np.linalg.norm(left["covariance"], ord="fro"), 1e-12)
        for row in subspace_metrics(left, right, args.subspace_ranks):
            comparison_rows.append(
                {
                    "method_a": left_name,
                    "method_b": right_name,
                    "covariance_frobenius_distance": float(covariance_distance),
                    "covariance_distance_relative_to_a": float(covariance_distance / scale),
                    **row,
                }
            )
    write_csv(args.output_dir / "summary.csv", summary_rows)
    write_csv(args.output_dir / "subspace_comparisons.csv", comparison_rows)
    plot_outputs(results, args.output_dir, comparison_rows)
    write_json(
        args.output_dir / "metadata.json",
        {
            "inputs": args.input,
            "coordinate": args.coordinate,
            "max_frames": args.max_frames,
            "seed": args.seed,
            "eigen_floor": args.eigen_floor,
            "subspace_ranks": args.subspace_ranks,
        },
    )


if __name__ == "__main__":
    main()
