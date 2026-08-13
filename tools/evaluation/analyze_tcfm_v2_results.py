import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


PRIMARY_METRICS = {
    "wavlm_embedding_distance": "lower",
    "wavlm_cosine_similarity": "higher",
    "boundary_mfcc_transition_error": "lower",
    "boundary_log_f0_transition_error": "lower",
    "boundary_mel_motion_error": "lower",
    "boundary_mel_curvature_error": "lower",
}

SECONDARY_METRICS = {
    "boundary_voiced_unvoiced_mismatch": "lower",
    "boundary_energy_transition_error": "lower",
    "future_mel_motion_error": "lower",
    "future_mel_curvature_error": "lower",
    "future_f0_movement_error": "lower",
    "future_energy_movement_error": "lower",
    "wer": "lower",
    "cer": "lower",
    "generated_asr_avg_logprob": "higher",
    "generated_asr_no_speech_prob": "lower",
    "generated_asr_adjacent_repetition_ratio": "lower",
}

SEEDS = (42, 1234, 2026)


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def indexed(rows):
    return {row["sample_id"]: row for row in rows}


def paired_values(baseline, candidate, metric, direction):
    shared = sorted(set(baseline) & set(candidate))
    values = []
    for sample_id in shared:
        base_value = number(baseline[sample_id], metric)
        candidate_value = number(candidate[sample_id], metric)
        if base_value is None or candidate_value is None:
            continue
        improvement = base_value - candidate_value if direction == "lower" else candidate_value - base_value
        values.append((sample_id, base_value, candidate_value, improvement))
    return values


def percentile(values, probability):
    return float(np.quantile(values, probability)) if len(values) else None


def bootstrap_mean_ci(values, iterations, generator):
    values = np.asarray(values, dtype=np.float64)
    draws = []
    for start in range(0, iterations, 256):
        batch = min(256, iterations - start)
        indices = generator.integers(0, len(values), size=(batch, len(values)))
        draws.extend(values[indices].mean(axis=1).tolist())
    return percentile(draws, 0.025), percentile(draws, 0.975), np.asarray(draws)


def paired_summary(baseline, candidate, metric, direction, iterations, seed):
    pairs = paired_values(baseline, candidate, metric, direction)
    if not pairs:
        return None, np.asarray([], dtype=np.float64)
    base = np.asarray([row[1] for row in pairs], dtype=np.float64)
    cand = np.asarray([row[2] for row in pairs], dtype=np.float64)
    delta = np.asarray([row[3] for row in pairs], dtype=np.float64)
    low, high, draws = bootstrap_mean_ci(delta, iterations, np.random.default_rng(seed))
    if direction == "lower":
        worst_count = max(1, math.ceil(0.1 * len(cand)))
        worst_mean = float(np.sort(cand)[-worst_count:].mean())
    else:
        worst_count = max(1, math.ceil(0.1 * len(cand)))
        worst_mean = float(np.sort(cand)[:worst_count].mean())
    standard_deviation = float(delta.std(ddof=1)) if len(delta) > 1 else 0.0
    summary = {
        "paired_n": len(delta),
        "baseline_mean": float(base.mean()),
        "candidate_mean": float(cand.mean()),
        "mean_improvement": float(delta.mean()),
        "median_improvement": float(np.median(delta)),
        "ci_low": low,
        "ci_high": high,
        "win_rate": float((delta > 0).mean()),
        "tie_rate": float((delta == 0).mean()),
        "paired_standardized_effect": float(delta.mean() / standard_deviation) if standard_deviation else 0.0,
        "candidate_worst10_mean": worst_mean,
        "candidate_p90": float(np.quantile(cand, 0.9)),
    }
    return summary, draws


def method_summary(rows, metrics):
    output = {"n_rows": len(rows)}
    for metric in metrics:
        values = [number(row, metric) for row in rows]
        values = np.asarray([value for value in values if value is not None], dtype=np.float64)
        output[f"{metric}_n"] = int(len(values))
        output[f"{metric}_mean"] = float(values.mean()) if len(values) else None
        output[f"{metric}_median"] = float(np.median(values)) if len(values) else None
        output[f"{metric}_p90"] = float(np.quantile(values, 0.9)) if len(values) else None
    for prefix in ("word", "char"):
        errors = sum(number(row, f"{prefix}_errors") or 0.0 for row in rows)
        references = sum(number(row, f"reference_{prefix}s") or 0.0 for row in rows)
        output[f"corpus_{'wer' if prefix == 'word' else 'cer'}"] = errors / references if references else None
    return output


def hierarchical_bootstrap(seed_deltas, iterations, random_seed):
    arrays = [np.asarray(seed_deltas[seed], dtype=np.float64) for seed in SEEDS]
    generator = np.random.default_rng(random_seed)
    draws = []
    for _ in range(iterations):
        sampled_seed_indices = generator.integers(0, len(arrays), size=len(arrays))
        seed_means = []
        for index in sampled_seed_indices:
            values = arrays[index]
            prompt_indices = generator.integers(0, len(values), size=len(values))
            seed_means.append(float(values[prompt_indices].mean()))
        draws.append(float(np.mean(seed_means)))
    draws = np.asarray(draws, dtype=np.float64)
    p_value = min(1.0, 2.0 * min(float((draws <= 0).mean()), float((draws >= 0).mean())))
    seed_effects = [float(values.mean()) for values in arrays]
    return {
        "mean_seed_effect": float(np.mean(seed_effects)),
        "seed_effect_std": float(np.std(seed_effects, ddof=1)),
        "winning_seeds": int(sum(value > 0 for value in seed_effects)),
        "seed_42_effect": seed_effects[0],
        "seed_1234_effect": seed_effects[1],
        "seed_2026_effect": seed_effects[2],
        "hierarchical_ci_low": float(np.quantile(draws, 0.025)),
        "hierarchical_ci_high": float(np.quantile(draws, 0.975)),
        "bootstrap_two_sided_p": p_value,
    }


def holm_adjust(rows):
    order = sorted(range(len(rows)), key=lambda index: rows[index]["bootstrap_two_sided_p"])
    adjusted = [None] * len(rows)
    running = 0.0
    count = len(rows)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * rows[index]["bootstrap_two_sided_p"])
        running = max(running, value)
        adjusted[index] = running
    for row, value in zip(rows, adjusted):
        row["holm_adjusted_p"] = value
        row["holm_significant_0p05"] = value < 0.05


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_decoded(root, output_dir, iterations, random_seed, controlled=False):
    metrics = {**PRIMARY_METRICS, **SECONDARY_METRICS}
    if controlled:
        metrics = {
            key: value
            for key, value in metrics.items()
            if key in {
                "wer",
                "cer",
                "generated_asr_avg_logprob",
                "generated_asr_no_speech_prob",
                "generated_asr_adjacent_repetition_ratio",
                "wavlm_embedding_distance",
                "wavlm_cosine_similarity",
            }
        }
    method_rows = []
    paired_rows = []
    comparison_seed_deltas = {}
    for split in ("clean", "other"):
        split_root = root / split
        base_path = split_root / "base" / "per_sample_metrics.csv"
        if not base_path.is_file():
            raise FileNotFoundError(base_path)
        base = indexed(read_rows(base_path))
        method_rows.append({"split": split, "model": "base", **method_summary(list(base.values()), metrics)})
        for seed in SEEDS:
            loaded = {}
            methods = ("cfm", "tcfm") if controlled else ("cfm", "cfm_drift", "tcfm")
            for method in methods:
                model = f"seed_{seed}_{method}"
                rows = indexed(read_rows(split_root / model / "per_sample_metrics.csv"))
                loaded[method] = rows
                method_rows.append({"split": split, "model": model, **method_summary(list(rows.values()), metrics)})
                for metric, direction in metrics.items():
                    summary, _ = paired_summary(
                        base,
                        rows,
                        metric,
                        direction,
                        iterations,
                        random_seed + seed,
                    )
                    if summary:
                        comparison = f"{method}_vs_base"
                        paired_rows.append(
                            {
                                "split": split,
                                "comparison": comparison,
                                "seed": seed,
                                "metric": metric,
                                "positive_is_better": True,
                                **summary,
                            }
                        )
                        pairs = paired_values(base, rows, metric, direction)
                        comparison_seed_deltas[(split, comparison, metric, seed)] = [
                            pair[3] for pair in pairs
                        ]
            matched_comparisons = [("cfm", "tcfm_vs_cfm")]
            if not controlled:
                matched_comparisons.append(("cfm_drift", "tcfm_vs_cfm_drift"))
            for baseline_method, comparison in matched_comparisons:
                for metric, direction in metrics.items():
                    summary, _ = paired_summary(
                        loaded[baseline_method],
                        loaded["tcfm"],
                        metric,
                        direction,
                        iterations,
                        random_seed + seed + 17,
                    )
                    if summary:
                        paired_rows.append(
                            {
                                "split": split,
                                "comparison": comparison,
                                "seed": seed,
                                "metric": metric,
                                "positive_is_better": True,
                                **summary,
                            }
                        )
                        pairs = paired_values(
                            loaded[baseline_method], loaded["tcfm"], metric, direction
                        )
                        comparison_seed_deltas[(split, comparison, metric, seed)] = [
                            pair[3] for pair in pairs
                        ]

    hierarchical = []
    for split in ("clean", "other"):
        comparisons = ("cfm_vs_base", "tcfm_vs_base", "tcfm_vs_cfm")
        if not controlled:
            comparisons = (
                "cfm_vs_base",
                "cfm_drift_vs_base",
                "tcfm_vs_base",
                "tcfm_vs_cfm",
                "tcfm_vs_cfm_drift",
            )
        for comparison in comparisons:
            for metric in metrics:
                seed_deltas = {
                    seed: comparison_seed_deltas[(split, comparison, metric, seed)]
                    for seed in SEEDS
                    if (split, comparison, metric, seed) in comparison_seed_deltas
                }
                if len(seed_deltas) != len(SEEDS) or any(not values for values in seed_deltas.values()):
                    continue
                row = {
                    "split": split,
                    "comparison": comparison,
                    "metric": metric,
                    **hierarchical_bootstrap(seed_deltas, iterations, random_seed + len(hierarchical)),
                }
                hierarchical.append(row)
    for split in ("clean", "other"):
        comparisons_to_correct = ["tcfm_vs_cfm"]
        if not controlled:
            comparisons_to_correct.append("tcfm_vs_cfm_drift")
        for comparison in comparisons_to_correct:
            family = [
                row
                for row in hierarchical
                if row["split"] == split
                and row["comparison"] == comparison
                and row["metric"] in PRIMARY_METRICS
            ]
            holm_adjust(family)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "method_summaries.csv", method_rows)
    write_csv(output_dir / "per_seed_paired.csv", paired_rows)
    write_csv(output_dir / "hierarchical_bootstrap.csv", hierarchical)
    with open(output_dir / "decoded_statistics.json", "w") as handle:
        json.dump(
            {"method_summaries": method_rows, "per_seed_paired": paired_rows, "hierarchical": hierarchical},
            handle,
            indent=2,
            sort_keys=True,
        )
    return method_rows, paired_rows, hierarchical


def analyze_latent(root, output_dir, iterations, random_seed):
    rows = []
    paired_rows = []
    seed_deltas = {}
    latent_metrics = (
        "cfm_loss",
        "endpoint_mse",
        "motion",
        "curvature",
        "direction",
        "boundary_motion",
        "boundary_curvature",
        "drift",
    )
    for seed in SEEDS:
        metrics = read_rows(root / f"seed_{seed}" / "per_utterance_latent_metrics.csv")
        for field in (
            "cfm_correction_rms",
            "tcfm_incremental_correction_rms",
            "incremental_to_cfm_ratio",
            "correction_cosine_alignment",
            "tcfm_boundary_energy_fraction",
            "tcfm_post_boundary_energy_fraction",
            "tcfm_correction_first_difference_rms",
            "tcfm_correction_second_difference_rms",
        ):
            values = np.asarray([number(row, field) for row in metrics if number(row, field) is not None])
            rows.append(
                {
                    "seed": seed,
                    "metric": field,
                    "n": len(values),
                    "mean": float(values.mean()),
                    "median": float(np.median(values)),
                    "p90": float(np.quantile(values, 0.9)),
                }
            )
        for baseline_method, comparison in (("cfm", "tcfm_vs_cfm"), ("cfm_drift", "tcfm_vs_cfm_drift")):
            for metric in latent_metrics:
                baseline = {
                    row["sample_id"]: {"sample_id": row["sample_id"], "value": row[f"{baseline_method}_{metric}"]}
                    for row in metrics
                }
                candidate = {
                    row["sample_id"]: {"sample_id": row["sample_id"], "value": row[f"tcfm_{metric}"]}
                    for row in metrics
                }
                summary, _ = paired_summary(
                    baseline,
                    candidate,
                    "value",
                    "lower",
                    iterations,
                    random_seed + seed,
                )
                paired_rows.append(
                    {
                        "seed": seed,
                        "comparison": comparison,
                        "metric": metric,
                        **summary,
                    }
                )
                pairs = paired_values(baseline, candidate, "value", "lower")
                seed_deltas[(comparison, metric, seed)] = [pair[3] for pair in pairs]
    hierarchical = []
    for comparison in ("tcfm_vs_cfm", "tcfm_vs_cfm_drift"):
        for metric in latent_metrics:
            values = {seed: seed_deltas[(comparison, metric, seed)] for seed in SEEDS}
            hierarchical.append(
                {
                    "comparison": comparison,
                    "metric": metric,
                    **hierarchical_bootstrap(values, iterations, random_seed + len(hierarchical)),
                }
            )
    write_csv(output_dir / "latent_correction_summary.csv", rows)
    write_csv(output_dir / "latent_per_seed_paired.csv", paired_rows)
    write_csv(output_dir / "latent_hierarchical_bootstrap.csv", hierarchical)
    return rows, paired_rows, hierarchical


def write_markdown(path, hierarchical, controlled_hierarchical, latent):
    with open(path, "w") as handle:
        handle.write("# TCFM v2 Statistical Results\n\n")
        handle.write("Positive effects favor TCFM over matched CFM. Test metrics were analyzed only after checkpoint freezing.\n\n")
        handle.write("## Hierarchical Bootstrap\n\n")
        handle.write("| Split | Comparison | Metric | Mean effect | 95% CI | Winning seeds | Holm p |\n")
        handle.write("|---|---|---|---:|---:|---:|---:|\n")
        for row in hierarchical:
            holm = row.get("holm_adjusted_p")
            handle.write(
                f"| {row['split']} | {row['comparison']} | {row['metric']} | {row['mean_seed_effect']:.6f} | "
                f"[{row['hierarchical_ci_low']:.6f}, {row['hierarchical_ci_high']:.6f}] | "
                f"{row['winning_seeds']}/3 | {'--' if holm is None else f'{holm:.6f}'} |\n"
            )
        handle.write("\n## Controlled Content\n\n")
        handle.write("The same future Mimi semantic-code sequence is supplied to each acoustic method.\n\n")
        handle.write("| Split | Comparison | Metric | Mean effect | 95% CI | Winning seeds |\n")
        handle.write("|---|---|---|---:|---:|---:|\n")
        for row in controlled_hierarchical:
            handle.write(
                f"| {row['split']} | {row['comparison']} | {row['metric']} | {row['mean_seed_effect']:.6f} | "
                f"[{row['hierarchical_ci_low']:.6f}, {row['hierarchical_ci_high']:.6f}] | "
                f"{row['winning_seeds']}/3 |\n"
            )
        handle.write("\n## Latent Correction Magnitudes\n\n")
        handle.write("| Seed | Metric | Mean | Median | p90 |\n")
        handle.write("|---:|---|---:|---:|---:|\n")
        for row in latent:
            handle.write(
                f"| {row['seed']} | {row['metric']} | {row['mean']:.6f} | "
                f"{row['median']:.6f} | {row['p90']:.6f} |\n"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_root", type=Path, required=True)
    parser.add_argument("--bootstrap_iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    output_dir = args.result_root / "statistics"
    _, _, hierarchical = analyze_decoded(
        args.result_root / "decoded_test",
        output_dir / "free_continuation",
        args.bootstrap_iterations,
        args.seed,
        controlled=False,
    )
    _, _, controlled_hierarchical = analyze_decoded(
        args.result_root / "controlled_intelligibility",
        output_dir / "controlled_content",
        args.bootstrap_iterations,
        args.seed + 10000,
        controlled=True,
    )
    latent, _, _ = analyze_latent(
        args.result_root / "latent_diagnostics",
        output_dir,
        args.bootstrap_iterations,
        args.seed + 20000,
    )
    write_markdown(output_dir / "STATISTICAL_RESULTS.md", hierarchical, controlled_hierarchical, latent)
    print(output_dir / "STATISTICAL_RESULTS.md")


if __name__ == "__main__":
    main()
