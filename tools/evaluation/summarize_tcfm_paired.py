import argparse
import csv
import json
from pathlib import Path

import numpy as np


METRICS = {
    "wer": "lower",
    "cer": "lower",
    "wavlm_embedding_distance": "lower",
    "wavlm_cosine_similarity": "higher",
    "boundary_mfcc_jump": "lower",
    "boundary_f0_jump": "lower",
    "boundary_energy_jump": "lower",
}


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def fmt(value):
    return "--" if value is None else f"{value:.6f}"


def corpus_error(rows, error_key, reference_key):
    errors = sum(number(row, error_key) or 0.0 for row in rows)
    references = sum(number(row, reference_key) or 0.0 for row in rows)
    return errors / references if references else None


def summarize(rows):
    output = {metric: mean([number(row, metric) for row in rows]) for metric in METRICS}
    output["wer"] = corpus_error(rows, "word_errors", "reference_words")
    output["cer"] = corpus_error(rows, "char_errors", "reference_chars")
    output["n"] = len(rows)
    return output


def percentile(values, probability):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def paired_bootstrap(base, candidate, metric, iterations, seed):
    shared = sorted(set(base) & set(candidate))
    if metric == "wer":
        error_key, reference_key = "word_errors", "reference_words"
    elif metric == "cer":
        error_key, reference_key = "char_errors", "reference_chars"
    else:
        error_key = reference_key = None

    pairs = []
    for sample_id in shared:
        if error_key is not None:
            values = (
                number(base[sample_id], error_key),
                number(base[sample_id], reference_key),
                number(candidate[sample_id], error_key),
                number(candidate[sample_id], reference_key),
            )
        else:
            values = (number(base[sample_id], metric), number(candidate[sample_id], metric))
        if all(value is not None for value in values) and (
            error_key is None or (values[1] > 0 and values[3] > 0)
        ):
            pairs.append(values)
    if not pairs:
        return None
    direction = METRICS[metric]

    def aggregate_gain(sampled):
        if error_key is not None:
            base_errors = sum(pair[0] for pair in sampled)
            base_references = sum(pair[1] for pair in sampled)
            candidate_errors = sum(pair[2] for pair in sampled)
            candidate_references = sum(pair[3] for pair in sampled)
            if not base_references or not candidate_references:
                return None
            return base_errors / base_references - candidate_errors / candidate_references
        return mean(
            [(a - b) if direction == "lower" else (b - a) for a, b in sampled]
        )

    observed = aggregate_gain(pairs)
    pair_array = np.asarray(pairs, dtype=np.float64)
    generator = np.random.default_rng(seed)
    draws = []
    for start in range(0, iterations, 256):
        batch_size = min(256, iterations - start)
        indices = generator.integers(0, len(pairs), size=(batch_size, len(pairs)))
        sampled = pair_array[indices]
        if error_key is not None:
            base_rate = sampled[:, :, 0].sum(axis=1) / sampled[:, :, 1].sum(axis=1)
            candidate_rate = sampled[:, :, 2].sum(axis=1) / sampled[:, :, 3].sum(axis=1)
            draws.extend((base_rate - candidate_rate).tolist())
        else:
            if direction == "lower":
                gain = sampled[:, :, 0] - sampled[:, :, 1]
            else:
                gain = sampled[:, :, 1] - sampled[:, :, 0]
            draws.extend(gain.mean(axis=1).tolist())
    if error_key is not None:
        wins = sum(pair[2] / pair[3] < pair[0] / pair[1] for pair in pairs) / len(pairs)
    else:
        wins = sum(((b < a) if direction == "lower" else (b > a)) for a, b in pairs) / len(pairs)
    return {
        "paired_n": len(pairs),
        "gain": observed,
        "ci_low": percentile(draws, 0.025),
        "ci_high": percentile(draws, 0.975),
        "win_rate": wins,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--base_method", default="base")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--bootstrap_iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = {}
    for path in sorted(root.glob("*/per_sample_metrics.csv")):
        rows = read_rows(path)
        methods[path.parent.name] = {row["sample_id"]: row for row in rows}
    if args.base_method not in methods:
        raise ValueError(f"missing base method {args.base_method} under {root}")

    summaries = {method: summarize(list(rows.values())) for method, rows in methods.items()}
    comparisons = []
    for method, rows in methods.items():
        if method == args.base_method:
            continue
        for metric in METRICS:
            result = paired_bootstrap(
                methods[args.base_method], rows, metric, args.bootstrap_iterations, args.seed
            )
            if result is not None:
                comparisons.append({"method": method, "metric": metric, **result})

    with open(output_dir / "paired_summary.json", "w") as handle:
        json.dump({"summaries": summaries, "comparisons_vs_base": comparisons}, handle, indent=2, sort_keys=True)
    with open(output_dir / "paired_comparisons.csv", "w", newline="") as handle:
        fields = ["method", "metric", "paired_n", "gain", "ci_low", "ci_high", "win_rate"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparisons)
    with open(output_dir / "main_results.md", "w") as handle:
        handle.write("# Matched TCFM Decoded Evaluation\n\n")
        handle.write("| Method | n | corpus WER | corpus CER | WavLM distance | WavLM cosine | Boundary MFCC | Boundary F0 | Boundary energy |\n")
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for method, values in summaries.items():
            handle.write(
                f"| {method} | {values['n']} | {fmt(values['wer'])} | {fmt(values['cer'])} | "
                f"{fmt(values['wavlm_embedding_distance'])} | {fmt(values['wavlm_cosine_similarity'])} | "
                f"{fmt(values['boundary_mfcc_jump'])} | {fmt(values['boundary_f0_jump'])} | "
                f"{fmt(values['boundary_energy_jump'])} |\n"
            )
        handle.write("\n## Paired Bootstrap vs Base\n\n")
        handle.write("Positive gain is better for every metric.\n\n")
        handle.write("| Method | Metric | n | Gain | 95% CI | Win rate |\n")
        handle.write("|---|---|---:|---:|---:|---:|\n")
        for row in comparisons:
            handle.write(
                f"| {row['method']} | {row['metric']} | {row['paired_n']} | {row['gain']:.6f} | "
                f"[{row['ci_low']:.6f}, {row['ci_high']:.6f}] | {row['win_rate']:.4f} |\n"
            )
    print(output_dir / "main_results.md")


if __name__ == "__main__":
    main()
