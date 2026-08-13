#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.latent_analysis.latent_io import load_sequences, write_csv, write_json
from tools.latent_analysis.analysis_statistics import holm_adjust


def raw_changes(tokens: np.ndarray) -> np.ndarray:
    tokens = np.asarray(tokens)
    return tokens[1:] != tokens[:-1]


def local_transition_rate(changes: np.ndarray, radius: int) -> np.ndarray:
    values = np.asarray(changes, dtype=np.float64)
    if values.size == 0:
        return values
    kernel = np.ones(2 * radius + 1, dtype=np.float64)
    numerator = np.convolve(values, kernel, mode="same")
    denominator = np.convolve(np.ones_like(values), kernel, mode="same")
    return numerator / np.maximum(denominator, 1.0)


def persistent_changes(tokens: np.ndarray, persistence: int) -> np.ndarray:
    tokens = np.asarray(tokens)
    changes = raw_changes(tokens)
    output = np.zeros_like(changes, dtype=bool)
    for index in np.flatnonzero(changes):
        new_index = index + 1
        stop = min(tokens.size, new_index + persistence)
        if stop - new_index == persistence and np.all(tokens[new_index:stop] == tokens[new_index]):
            output[index] = True
    return output


def run_lengths(tokens: np.ndarray) -> np.ndarray:
    if len(tokens) == 0:
        return np.asarray([], dtype=int)
    boundaries = np.r_[0, np.flatnonzero(tokens[1:] != tokens[:-1]) + 1, len(tokens)]
    return np.diff(boundaries)


def latent_responses(latent: np.ndarray, basis: np.ndarray | None, slow: np.ndarray | None, fast: np.ndarray | None) -> dict[str, np.ndarray]:
    y = np.asarray(latent, dtype=np.float64)
    dy = np.diff(y, axis=0)
    ddy = np.diff(y, n=2, axis=0)
    response = {
        "motion": np.linalg.norm(dy, axis=1),
        "curvature": np.linalg.norm(ddy, axis=1),
    }
    if len(dy) > 1:
        cosine = np.sum(dy[1:] * dy[:-1], axis=1) / np.maximum(
            np.linalg.norm(dy[1:], axis=1) * np.linalg.norm(dy[:-1], axis=1), 1e-12
        )
        response["direction_change"] = 1.0 - cosine
    else:
        response["direction_change"] = np.asarray([])
    if basis is not None and slow is not None and fast is not None:
        z = y @ basis
        dz = np.diff(z, axis=0)
        ddz = np.diff(z, n=2, axis=0)
        response.update(
            {
                "slow_motion": np.linalg.norm(dz[:, slow], axis=1),
                "fast_motion": np.linalg.norm(dz[:, fast], axis=1),
                "slow_curvature": np.linalg.norm(ddz[:, slow], axis=1),
                "fast_curvature": np.linalg.norm(ddz[:, fast], axis=1),
            }
        )
    return response


def align(signal: np.ndarray, response: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    length = min(len(signal), len(response))
    signal = np.asarray(signal[:length])
    response = np.asarray(response[:length])
    if lag >= 0:
        x, y = signal[: length - lag or None], response[lag:]
    else:
        offset = -lag
        x, y = signal[offset:], response[: length - offset or None]
    valid = np.isfinite(x) & np.isfinite(y)
    return x[valid], y[valid]


def pearson_only(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3:
        return float("nan")
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    if denominator <= 0:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denominator)


def pair_sufficient_statistics(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return np.asarray(
        [len(x), x.sum(), y.sum(), np.dot(x, x), np.dot(y, y), np.dot(x, y)],
        dtype=np.float64,
    )


def pearson_from_sufficient_statistics(statistics: np.ndarray) -> np.ndarray:
    values = np.asarray(statistics, dtype=np.float64)
    n, sum_x, sum_y, sum_x2, sum_y2, sum_xy = np.moveaxis(values, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        covariance = sum_xy - sum_x * sum_y / n
        variance_x = sum_x2 - np.square(sum_x) / n
        variance_y = sum_y2 - np.square(sum_y) / n
        result = covariance / np.sqrt(variance_x * variance_y)
    valid = (n >= 3) & (variance_x > 0) & (variance_y > 0)
    return np.where(valid, result, np.nan)


def bootstrap_pearson_ci(
    items: list[tuple[np.ndarray, np.ndarray]], n_bootstrap: int, seed: int
) -> tuple[float, float]:
    valid = [(x, y) for x, y in items if len(x)]
    if not valid:
        return float("nan"), float("nan")
    statistics = np.stack([pair_sufficient_statistics(x, y) for x, y in valid])
    if len(statistics) == 1:
        value = float(pearson_from_sufficient_statistics(statistics[0]))
        return value, value
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(statistics), size=(n_bootstrap, len(statistics)))
    sampled = statistics[indices].sum(axis=1)
    values = pearson_from_sufficient_statistics(sampled)
    return float(np.nanquantile(values, 0.025)), float(np.nanquantile(values, 0.975))


def correlation(x: np.ndarray, y: np.ndarray, binary: bool) -> tuple[float, float, float]:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan"), float("nan")
    pearson = pearson_only(x, y)
    spearman = spearmanr(x, y).statistic
    if binary:
        high_low = float(y[x.astype(bool)].mean() - y[~x.astype(bool)].mean()) if np.any(x) and np.any(~x.astype(bool)) else float("nan")
    else:
        low, high = np.quantile(x, [0.25, 0.75])
        high_low = float(y[x >= high].mean() - y[x <= low].mean()) if high > low else float("nan")
    return float(pearson), float(spearman), high_low


def concatenate_pairs(items: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    valid = [(x, y) for x, y in items if len(x)]
    if not valid:
        return np.asarray([]), np.asarray([])
    return np.concatenate([x for x, _ in valid]), np.concatenate([y for _, y in valid])


def plot_heatmaps(rows: list[dict], output_dir: Path) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for response in sorted({row["response"] for row in rows}):
        subset = [row for row in rows if row["response"] == response]
        definitions = sorted({row["transition_definition"] for row in subset})
        lags = sorted({int(row["lag"]) for row in subset})
        matrix = np.full((len(definitions), len(lags)), np.nan)
        for row in subset:
            matrix[definitions.index(row["transition_definition"]), lags.index(int(row["lag"]))] = float(row["pearson"])
        fig, ax = plt.subplots(figsize=(10, max(3.5, len(definitions) * 0.7)))
        image = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-0.25, vmax=0.25)
        ax.set_xticks(np.arange(len(lags)), lags)
        ax.set_yticks(np.arange(len(definitions)), definitions)
        ax.set(xlabel="Lag (latent frames)", title=f"Q0 association with {response}")
        fig.colorbar(image, ax=ax, label="Pearson / point-biserial correlation")
        fig.tight_layout()
        fig.savefig(figure_dir / f"transition_lag_{response}.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="method=path[:field]")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coordinate", choices=["flow_normalized", "raw_mimi"], default="flow_normalized")
    parser.add_argument("--subspaces", type=Path)
    parser.add_argument("--transition-strength-csv", type=Path)
    parser.add_argument("--decoded-response-csv", type=Path)
    parser.add_argument("--max-lag", type=int, default=8)
    parser.add_argument("--rate-radius", type=int, default=2)
    parser.add_argument("--persistence", type=int, default=2)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-null", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    complete = args.output_dir / "COMPLETE"
    if args.resume and complete.exists():
        print(f"already complete: {args.output_dir}")
        return

    sequences = [sequence for sequence in load_sequences(args.input, REPO_ROOT, args.coordinate) if sequence.q0 is not None]
    if not sequences:
        raise ValueError("no Q0-aware records found")
    basis = slow = fast = None
    if args.subspaces:
        data = np.load(args.subspaces)
        basis = data["pca_basis"]
        slow = data["spectral_slow"]
        fast = data["spectral_fast"]

    per_utterance = []
    density_rows = []
    run_rows = []
    rng = np.random.default_rng(args.seed)
    external_strength = {}
    if args.transition_strength_csv:
        with args.transition_strength_csv.open() as handle:
            for row in csv.DictReader(handle):
                external_strength.setdefault((row["sample_id"], row["method"]), []).append(row)
    external_decoded = {}
    if args.decoded_response_csv:
        with args.decoded_response_csv.open() as handle:
            for row in csv.DictReader(handle):
                external_decoded.setdefault(row["sample_id"], []).append(row)
    for sequence in sequences:
        tokens = np.asarray(sequence.q0)[: len(sequence.latent)]
        raw = raw_changes(tokens)
        definitions = {
            "raw_change": (raw.astype(float), True),
            "local_rate": (local_transition_rate(raw, args.rate_radius), False),
            "persistent_change": (persistent_changes(tokens, args.persistence).astype(float), True),
        }
        strength_rows = external_strength.get((sequence.sample_id, sequence.method), [])
        if strength_rows:
            embedding_distance = np.full(max(0, len(tokens) - 1), np.nan)
            quantization_margin = np.full(max(0, len(tokens) - 1), np.nan)
            for row in strength_rows:
                transition_index = int(row["frame"]) - 1
                if 0 <= transition_index < len(embedding_distance):
                    embedding_distance[transition_index] = float(row["q0_embedding_distance"])
                    quantization_margin[transition_index] = float(row["q0_margin"])
            definitions["embedding_distance"] = (embedding_distance, False)
            definitions["quantization_margin"] = (quantization_margin, False)
        if "q0_embedding_distance" in sequence.extra:
            definitions["embedding_distance"] = (np.asarray(sequence.extra["q0_embedding_distance"]), False)
        if "q0_margin" in sequence.extra:
            definitions["quantization_strength"] = (np.asarray(sequence.extra["q0_margin"]), False)
        responses = latent_responses(sequence.latent, basis, slow, fast)
        decoded_rows = external_decoded.get(sequence.sample_id, [])
        if decoded_rows:
            decoded_names = (
                "decoded_mel_motion",
                "decoded_mel_curvature",
                "decoded_f0_movement",
                "decoded_energy_movement",
            )
            for name in decoded_names:
                values = np.full(max(0, len(tokens) - 1), np.nan)
                for row in decoded_rows:
                    transition_index = int(row["frame"]) - 1
                    if 0 <= transition_index < len(values):
                        values[transition_index] = float(row[name])
                responses[name] = values
        lengths = run_lengths(tokens)
        for value in lengths:
            run_rows.append({"sample_id": sequence.sample_id, "run_length_frames": int(value)})
        for name, (signal, binary) in definitions.items():
            density_rows.append(
                {
                    "sample_id": sequence.sample_id,
                    "transition_definition": name,
                    "density_or_mean_strength": float(signal.mean()) if len(signal) else float("nan"),
                    "stable_frames": int((signal == 0).sum()) if binary else int((signal <= np.quantile(signal, 0.25)).sum()),
                    "transition_frames": int((signal > 0).sum()) if binary else int((signal >= np.quantile(signal, 0.75)).sum()),
                    "usable_binary_comparison": bool(binary and np.any(signal > 0) and np.any(signal == 0)),
                }
            )
            for response_name, response in responses.items():
                for lag in range(-args.max_lag, args.max_lag + 1):
                    x, y = align(signal, response, lag)
                    per_utterance.append(
                        {
                            "sample_id": sequence.sample_id,
                            "transition_definition": name,
                            "binary": binary,
                            "response": response_name,
                            "lag": lag,
                            "x": x,
                            "y": y,
                        }
                    )

    association_rows = []
    groups = sorted({(item["transition_definition"], item["binary"], item["response"], item["lag"]) for item in per_utterance})
    for group_index, (definition, binary, response, lag) in enumerate(groups):
        items = [(item["x"], item["y"]) for item in per_utterance if (item["transition_definition"], item["binary"], item["response"], item["lag"]) == (definition, binary, response, lag)]
        x, y = concatenate_pairs(items)
        pearson, spearman, high_low = correlation(x, y, binary)

        ci_low, ci_high = bootstrap_pearson_ci(items, args.n_bootstrap, args.seed + group_index)
        association_rows.append(
            {
                "transition_definition": definition,
                "response": response,
                "lag": lag,
                "n_utterances": len(items),
                "n_frames": len(x),
                "pearson": pearson,
                "spearman": spearman,
                "high_minus_low_response": high_low,
                "pearson_ci_low": ci_low,
                "pearson_ci_high": ci_high,
            }
        )

    # Circular-shift maximum-statistic null controls the lag search per definition/response.
    null_rows = []
    pairs = sorted({(item["transition_definition"], item["binary"], item["response"]) for item in per_utterance})
    for pair_index, (definition, binary, response) in enumerate(pairs):
        observed = [row for row in association_rows if row["transition_definition"] == definition and row["response"] == response]
        observed_best = max(observed, key=lambda row: abs(row["pearson"]) if np.isfinite(row["pearson"]) else -1)
        source = [item for item in per_utterance if item["transition_definition"] == definition and item["response"] == response and item["lag"] == 0]
        null_max = np.empty(args.n_null)
        permutation_max = np.empty(args.n_null)
        for null_index in range(args.n_null):
            shifted = []
            permuted = []
            for item in source:
                x, y = item["x"], item["y"]
                if len(x) < 3:
                    continue
                shift = int(rng.integers(1, len(x)))
                shifted.append((np.roll(x, shift), y))
                permuted.append((rng.permutation(x), y))
            values = []
            permuted_values = []
            for lag in range(-args.max_lag, args.max_lag + 1):
                lagged = [align(x, y, lag) for x, y in shifted]
                lx, ly = concatenate_pairs(lagged)
                values.append(abs(pearson_only(lx, ly)))
                lagged_permuted = [align(x, y, lag) for x, y in permuted]
                px, py = concatenate_pairs(lagged_permuted)
                permuted_values.append(abs(pearson_only(px, py)))
            null_max[null_index] = np.nanmax(values)
            permutation_max[null_index] = np.nanmax(permuted_values)
        observed_abs = abs(float(observed_best["pearson"]))
        p_value = float((1 + np.sum(null_max >= observed_abs)) / (args.n_null + 1))
        permutation_p = float((1 + np.sum(permutation_max >= observed_abs)) / (args.n_null + 1))
        null_rows.append(
            {
                "transition_definition": definition,
                "response": response,
                "best_lag": int(observed_best["lag"]),
                "best_pearson": float(observed_best["pearson"]),
                "circular_shift_maxstat_p": p_value,
                "within_utterance_permutation_maxstat_p": permutation_p,
                "null_max_mean": float(null_max.mean()),
                "null_max_q95": float(np.quantile(null_max, 0.95)),
                "permutation_max_mean": float(permutation_max.mean()),
                "permutation_max_q95": float(np.quantile(permutation_max, 0.95)),
            }
        )
    adjusted = holm_adjust([row["circular_shift_maxstat_p"] for row in null_rows])
    permutation_adjusted = holm_adjust([row["within_utterance_permutation_maxstat_p"] for row in null_rows])
    for row, value, permutation_value in zip(null_rows, adjusted, permutation_adjusted):
        row["holm_adjusted_p"] = value
        row["permutation_holm_adjusted_p"] = permutation_value

    density_summary = []
    for definition in sorted({row["transition_definition"] for row in density_rows}):
        subset = [row for row in density_rows if row["transition_definition"] == definition]
        values = np.asarray([row["density_or_mean_strength"] for row in subset], dtype=float)
        density_summary.append(
            {
                "transition_definition": definition,
                "n_utterances": len(subset),
                "mean_density_or_strength": float(np.nanmean(values)),
                "median_density_or_strength": float(np.nanmedian(values)),
                "minimum": float(np.nanmin(values)),
                "maximum": float(np.nanmax(values)),
                "stable_frames": sum(row["stable_frames"] for row in subset),
                "transition_frames": sum(row["transition_frames"] for row in subset),
                "usable_utterance_fraction": float(np.mean([row["usable_binary_comparison"] for row in subset])),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "density_summary.csv", density_summary)
    write_csv(args.output_dir / "per_utterance_density.csv", density_rows)
    write_csv(args.output_dir / "run_lengths.csv", run_rows)
    write_csv(args.output_dir / "lag_associations.csv", association_rows)
    write_csv(args.output_dir / "null_test_results.csv", null_rows)
    plot_heatmaps(association_rows, args.output_dir)
    write_json(
        args.output_dir / "metadata.json",
        {
            "input": args.input,
            "coordinate": args.coordinate,
            "max_lag": args.max_lag,
            "rate_radius": args.rate_radius,
            "persistence": args.persistence,
            "n_bootstrap": args.n_bootstrap,
            "n_null": args.n_null,
            "seed": args.seed,
            "transition_strength_csv": args.transition_strength_csv,
            "decoded_response_csv": args.decoded_response_csv,
            "lag_convention": "positive lag means latent response follows the Q0 signal",
        },
    )
    complete.touch()


if __name__ == "__main__":
    main()
