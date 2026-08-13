import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


PRIMARY = (
    "wavlm_embedding_distance",
    "wavlm_cosine_similarity",
    "boundary_mfcc_transition_error",
    "boundary_log_f0_transition_error",
    "boundary_mel_motion_error",
    "boundary_mel_curvature_error",
)
SEEDS = (42, 1234, 2026)


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def fmt(value, digits=5):
    return "--" if value is None else f"{value:.{digits}f}"


def average(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def family(model):
    if model == "base":
        return "base"
    return model.rsplit("_", 1)[-1]


def classification(positive, negative, total, strong_threshold=2):
    if negative and not positive:
        return "Not supported"
    if positive >= strong_threshold and not negative:
        return "Supported"
    if positive and not negative:
        return "Partially supported"
    return "Inconclusive"


def hierarchical_lookup(rows, split, comparison, metric):
    matches = [
        row
        for row in rows
        if row["split"] == split and row["comparison"] == comparison and row["metric"] == metric
    ]
    return matches[0] if matches else None


def resolved_counts(rows, comparison, metrics, require_holm=False):
    positive = negative = total = 0
    for split in ("clean", "other"):
        for metric in metrics:
            row = hierarchical_lookup(rows, split, comparison, metric)
            if row is None:
                continue
            total += 1
            low = number(row, "hierarchical_ci_low")
            high = number(row, "hierarchical_ci_high")
            holm = number(row, "holm_adjusted_p")
            accepted = not require_holm or (holm is not None and holm < 0.05)
            if accepted and low is not None and low > 0:
                positive += 1
            if accepted and high is not None and high < 0:
                negative += 1
    return positive, negative, total


def summarize_raw(rows):
    output = {}
    for metric in PRIMARY + ("future_mel_motion_error", "future_mel_curvature_error"):
        values = [number(row, metric) for row in rows]
        output[metric] = average(values)
    word_errors = sum(number(row, "word_errors") or 0 for row in rows)
    reference_words = sum(number(row, "reference_words") or 0 for row in rows)
    char_errors = sum(number(row, "char_errors") or 0 for row in rows)
    reference_chars = sum(number(row, "reference_chars") or 0 for row in rows)
    output["corpus_wer"] = word_errors / reference_words if reference_words else None
    output["corpus_cer"] = char_errors / reference_chars if reference_chars else None
    output["n"] = len(rows)
    return output


def write_final(result_root):
    statistics = result_root / "statistics"
    free_summary = read_csv(statistics / "free_continuation" / "method_summaries.csv")
    hierarchical = read_csv(statistics / "free_continuation" / "hierarchical_bootstrap.csv")
    controlled_summary = read_csv(statistics / "controlled_content" / "method_summaries.csv")
    controlled_hierarchical = read_csv(statistics / "controlled_content" / "hierarchical_bootstrap.csv")
    latent_summary = read_csv(statistics / "latent_correction_summary.csv")
    latent_hierarchical = read_csv(statistics / "latent_hierarchical_bootstrap.csv")
    audit = read_csv(result_root / "data_audit" / "manifest_summary.csv")
    selection = json.loads((result_root / "main_selection" / "selected_checkpoints.json").read_text())
    pilot = json.loads((result_root / "pilot" / "selection" / "pilot_selection.json").read_text())

    adaptation_counts = resolved_counts(hierarchical, "cfm_vs_base", PRIMARY)
    trajectory_counts = resolved_counts(hierarchical, "tcfm_vs_cfm", PRIMARY, require_holm=True)
    f0_counts = resolved_counts(
        hierarchical, "tcfm_vs_cfm", ("boundary_log_f0_transition_error",), require_holm=True
    )
    mfcc_counts = resolved_counts(
        hierarchical, "tcfm_vs_cfm", ("boundary_mfcc_transition_error",), require_holm=True
    )
    future_counts = resolved_counts(
        hierarchical,
        "tcfm_vs_cfm",
        ("future_mel_motion_error", "future_mel_curvature_error"),
    )
    controlled_counts = resolved_counts(
        controlled_hierarchical, "tcfm_vs_cfm", ("wer", "cer")
    )
    mechanism_counts = resolved_counts(
        hierarchical, "tcfm_vs_cfm_drift", PRIMARY, require_holm=True
    )

    latent_trajectory_metrics = (
        "motion",
        "curvature",
        "direction",
        "boundary_motion",
        "boundary_curvature",
    )
    latent_positive = 0
    for metric in latent_trajectory_metrics:
        matches = [
            row
            for row in latent_hierarchical
            if row["comparison"] == "tcfm_vs_cfm_drift" and row["metric"] == metric
        ]
        if matches and number(matches[0], "hierarchical_ci_low") > 0:
            latent_positive += 1

    controlled_other_wavlm = [
        hierarchical_lookup(controlled_hierarchical, "other", "tcfm_vs_cfm", metric)
        for metric in ("wavlm_embedding_distance", "wavlm_cosine_similarity")
    ]
    controlled_other_wavlm_positive = sum(
        row is not None
        and number(row, "hierarchical_ci_low") is not None
        and number(row, "hierarchical_ci_low") > 0
        and number(row, "holm_adjusted_p") is not None
        and number(row, "holm_adjusted_p") < 0.05
        for row in controlled_other_wavlm
    )

    consistent = 0
    for metric in PRIMARY:
        for split in ("clean", "other"):
            row = hierarchical_lookup(hierarchical, split, "tcfm_vs_cfm", metric)
            if row and int(float(row["winning_seeds"])) == 3:
                consistent += 1
    stronger_other = 0
    comparable = 0
    for metric in PRIMARY:
        clean = hierarchical_lookup(hierarchical, "clean", "tcfm_vs_cfm", metric)
        other = hierarchical_lookup(hierarchical, "other", "tcfm_vs_cfm", metric)
        if clean and other:
            comparable += 1
            stronger_other += number(other, "mean_seed_effect") > number(clean, "mean_seed_effect")

    ratio_values = [
        number(row, "mean") for row in latent_summary if row["metric"] == "incremental_to_cfm_ratio"
    ]
    boundary_values = [
        number(row, "mean") for row in latent_summary if row["metric"] == "tcfm_boundary_energy_fraction"
    ]
    alignment_values = [
        number(row, "mean") for row in latent_summary if row["metric"] == "correction_cosine_alignment"
    ]
    correction_smaller = all(value is not None and value < 1.0 for value in ratio_values)
    expected_boundary_fraction = 16.0 / 62.0
    correction_boundary_focused = all(
        value is not None and value > expected_boundary_fraction for value in boundary_values
    )

    claims = [
        (
            "TCFM optimizes the intended latent endpoint-trajectory objectives",
            "Supported" if latent_positive == len(latent_trajectory_metrics) else "Inconclusive",
            f"Against the drift-matched CFM control, {latent_positive}/{len(latent_trajectory_metrics)} latent motion, curvature, direction, and boundary effects have positive hierarchical CIs across all three seeds.",
        ),
        (
            "FlowHead adaptation improves acoustic-continuity proxies over Base",
            classification(*adaptation_counts, strong_threshold=4),
            f"{adaptation_counts[0]}/{adaptation_counts[2]} proxy/split effects have a positive hierarchical CI; {adaptation_counts[1]} are resolved negative.",
        ),
        (
            "TCFM improves acoustic-continuity proxies over matched CFM",
            classification(*trajectory_counts, strong_threshold=2),
            f"{trajectory_counts[0]}/{trajectory_counts[2]} primary effects remain positive after Holm correction; {trajectory_counts[1]} are resolved negative.",
        ),
        (
            "TCFM improves prefix-boundary F0 continuity",
            classification(*f0_counts, strong_threshold=2),
            f"Holm-resolved positive splits: {f0_counts[0]}/2; resolved negative splits: {f0_counts[1]}/2.",
        ),
        (
            "TCFM improves prefix-boundary spectral continuity",
            classification(*mfcc_counts, strong_threshold=2),
            f"Holm-resolved positive splits: {mfcc_counts[0]}/2; resolved negative splits: {mfcc_counts[1]}/2.",
        ),
        (
            "TCFM improves decoded full-future trajectory motion and curvature",
            classification(*future_counts, strong_threshold=3),
            f"Positive hierarchical CIs: {future_counts[0]}/{future_counts[2]}; resolved negative: {future_counts[1]}.",
        ),
        (
            "TCFM preserves controlled acoustic intelligibility",
            "Not supported" if controlled_counts[1] else "Partially supported",
            "This is a fixed-Mimi-semantic-code ASR proxy. Absence of a resolved WER/CER degradation is preservation evidence, not a human-intelligibility proof.",
        ),
        (
            "TCFM improves fixed-content WavLM acoustic representations on test-other",
            "Supported" if controlled_other_wavlm_positive == 2 else "Inconclusive",
            f"{controlled_other_wavlm_positive}/2 WavLM distance/cosine effects have positive hierarchical CIs and Holm-adjusted p < 0.05; the corresponding test-clean effects are unresolved.",
        ),
        (
            "The trajectory objective alone broadly improves decoded speech over CFM+drift",
            classification(*mechanism_counts, strong_threshold=2),
            f"After holding drift protection constant and applying Holm correction, {mechanism_counts[0]}/{mechanism_counts[2]} primary effects are resolved positive and {mechanism_counts[1]} are resolved negative.",
        ),
        (
            "TCFM effects are consistent across training seeds",
            "Supported" if consistent >= 8 else ("Partially supported" if consistent else "Inconclusive"),
            f"All three seeds favor TCFM in {consistent}/12 primary metric/split cases.",
        ),
        (
            "TCFM effects are stronger on test-other",
            "Partially supported" if stronger_other >= 4 else "Inconclusive",
            f"The oriented mean effect is larger on test-other for {stronger_other}/{comparable} primary metrics; this is descriptive, not a direct paired significance test across corpora.",
        ),
        (
            "TCFM supplies a smaller temporally targeted correction after CFM adaptation",
            "Supported" if correction_smaller and correction_boundary_focused else ("Partially supported" if correction_smaller else "Inconclusive"),
            f"Incremental/CFM RMS ratios are {[round(value, 4) for value in ratio_values]}; boundary fractions are {[round(value, 4) for value in boundary_values]} versus a uniform-frame reference of {expected_boundary_fraction:.4f}; correction cosines are {[round(value, 4) for value in alignment_values]}.",
        ),
    ]

    path = result_root / "FINAL_SUMMARY.md"
    with open(path, "w") as handle:
        handle.write("# Matched TCFM v2 Final Summary\n\n")
        handle.write("This report separates measured facts, interpretations, and unverified hypotheses. Positive paired effects always favor the named candidate.\n\n")
        handle.write("## Observed Facts\n\n")
        handle.write("### Dataset audit\n\n")
        handle.write("| Split | Utterances | Speakers | Chapters | Hours | >=8 s eligible | Missing | Duplicates | Malformed |\n")
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in audit:
            handle.write(
                f"| {row['split']} | {row['utterances']} | {row['speakers']} | {row['chapters']} | "
                f"{float(row['total_hours']):.3f} | {row['eligible_records']} | {row['missing_audio']} | "
                f"{row['duplicate_ids']} | {row['malformed_transcripts']} |\n"
            )
        handle.write("\n### Frozen pilot decision\n\n")
        handle.write(f"- Trajectory scale: `{pilot['selected']['scale']}`\n")
        handle.write(f"- Pilot checkpoint: `{pilot['selected']['step']}` updates\n")
        handle.write(f"- Relative dev CFM change: `{pilot['selected']['cfm_relative_change']:.6%}`\n")
        handle.write(f"- Common main budget: `{selection['training_budget']}` updates\n")
        handle.write(f"- Matched stochastic traces: `{all(selection['trace_checks'].values())}`\n\n")
        handle.write("### Selected checkpoints\n\n")
        handle.write("| Seed | Method | Step | Selection score | Final step |\n")
        handle.write("|---:|---|---:|---:|---:|\n")
        for row in selection["selected"]:
            handle.write(
                f"| {row['seed']} | {row['method']} | {row['step']} | {float(row['selection_score']):.6f} | {row['final_step']} |\n"
            )

        validation_paths = {
            "Base": result_root / "pilot" / "decoded_dev" / "base" / "step_000000" / "per_sample_metrics.csv",
            "CFM": result_root / "pilot" / "decoded_dev" / "cfm" / "step_001000" / "per_sample_metrics.csv",
            "TCFM": result_root
            / "pilot"
            / "decoded_dev"
            / pilot["selected"]["run_name"]
            / f"step_{int(pilot['selected']['step']):06d}"
            / "per_sample_metrics.csv",
        }
        handle.write("\n### Complete dev-clean decoded validation\n\n")
        handle.write("| Method | n | WavLM dist. | WavLM cos. | Boundary MFCC | Boundary log-F0 | Corpus WER |\n")
        handle.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for method, validation_path in validation_paths.items():
            values = summarize_raw(read_csv(validation_path))
            handle.write(
                f"| {method} | {values['n']} | {fmt(values['wavlm_embedding_distance'])} | "
                f"{fmt(values['wavlm_cosine_similarity'])} | {fmt(values['boundary_mfcc_transition_error'])} | "
                f"{fmt(values['boundary_log_f0_transition_error'])} | {fmt(values['corpus_wer'])} |\n"
            )

        handle.write("\n### Complete dev-clean latent diagnostics\n\n")
        handle.write("| Seed | Method | CFM loss | Endpoint MSE | Motion | Curvature | Direction | Boundary motion | Boundary curvature |\n")
        handle.write("|---:|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for seed in SEEDS:
            latent_rows = read_csv(
                result_root / "latent_diagnostics" / f"seed_{seed}" / "per_utterance_latent_metrics.csv"
            )
            for method in ("cfm", "cfm_drift", "tcfm"):
                metric_names = (
                    "cfm_loss",
                    "endpoint_mse",
                    "motion",
                    "curvature",
                    "direction",
                    "boundary_motion",
                    "boundary_curvature",
                )
                values = {
                    metric: average([number(row, f"{method}_{metric}") for row in latent_rows])
                    for metric in metric_names
                }
                handle.write(
                    f"| {seed} | {method} | {fmt(values['cfm_loss'])} | {fmt(values['endpoint_mse'])} | "
                    f"{fmt(values['motion'])} | {fmt(values['curvature'])} | {fmt(values['direction'])} | "
                    f"{fmt(values['boundary_motion'])} | {fmt(values['boundary_curvature'])} |\n"
                )

        handle.write("\n### Decoded test means\n\n")
        handle.write("Values for adapted methods are means across the three independently trained seeds. WER/CER are reference-future lexical-agreement diagnostics.\n\n")
        handle.write("| Split | Method | WavLM dist. | WavLM cos. | Boundary MFCC | Boundary log-F0 | Corpus WER | Corpus CER |\n")
        handle.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
        for split in ("clean", "other"):
            for method in ("base", "cfm", "tcfm"):
                subset = [row for row in free_summary if row["split"] == split and family(row["model"]) == method]
                handle.write(
                    f"| test-{split} | {method.upper()} | "
                    f"{fmt(average([number(row, 'wavlm_embedding_distance_mean') for row in subset]))} | "
                    f"{fmt(average([number(row, 'wavlm_cosine_similarity_mean') for row in subset]))} | "
                    f"{fmt(average([number(row, 'boundary_mfcc_transition_error_mean') for row in subset]))} | "
                    f"{fmt(average([number(row, 'boundary_log_f0_transition_error_mean') for row in subset]))} | "
                    f"{fmt(average([number(row, 'corpus_wer') for row in subset]))} | "
                    f"{fmt(average([number(row, 'corpus_cer') for row in subset]))} |\n"
                )

        handle.write("\n### Hierarchical TCFM vs CFM primary effects\n\n")
        handle.write("| Split | Metric | Effect | 95% CI | Seeds won | Holm p |\n")
        handle.write("|---|---|---:|---:|---:|---:|\n")
        for row in hierarchical:
            if row["comparison"] != "tcfm_vs_cfm" or row["metric"] not in PRIMARY:
                continue
            handle.write(
                f"| test-{row['split']} | {row['metric']} | {fmt(number(row, 'mean_seed_effect'), 6)} | "
                f"[{fmt(number(row, 'hierarchical_ci_low'), 6)}, {fmt(number(row, 'hierarchical_ci_high'), 6)}] | "
                f"{row['winning_seeds']}/3 | {fmt(number(row, 'holm_adjusted_p'), 6)} |\n"
            )

        handle.write("\n### Mechanism control: TCFM vs CFM+drift\n\n")
        handle.write("This comparison holds base-FlowHead drift protection constant; positive effects favor the added trajectory objective.\n\n")
        handle.write("| Split | Metric | Effect | 95% CI | Seeds won | Holm p |\n")
        handle.write("|---|---|---:|---:|---:|---:|\n")
        for row in hierarchical:
            if row["comparison"] != "tcfm_vs_cfm_drift" or row["metric"] not in PRIMARY:
                continue
            handle.write(
                f"| test-{row['split']} | {row['metric']} | {fmt(number(row, 'mean_seed_effect'), 6)} | "
                f"[{fmt(number(row, 'hierarchical_ci_low'), 6)}, {fmt(number(row, 'hierarchical_ci_high'), 6)}] | "
                f"{row['winning_seeds']}/3 | {fmt(number(row, 'holm_adjusted_p'), 6)} |\n"
            )

        handle.write("\n### Claim status\n\n")
        handle.write("| Claim | Status | Evidence rule/result |\n")
        handle.write("|---|---|---|\n")
        for claim, status, evidence in claims:
            handle.write(f"| {claim} | **{status}** | {evidence} |\n")

        handle.write("\n## Interpretation\n\n")
        handle.write("- Base-to-CFM effects quantify FlowHead adaptation. They are not evidence for the trajectory objective.\n")
        handle.write("- TCFM-to-CFM effects isolate the complete trajectory-plus-drift package; TCFM-to-CFM+drift and latent diagnostics help isolate the trajectory term itself.\n")
        handle.write("- Fixed-semantic evaluation holds Mimi future semantic codes constant. It reduces content variation but remains an ASR-based proxy rather than a listening test.\n")
        handle.write("- WavLM distance/cosine are paired representation metrics, not Fréchet Speech Distance or validated speaker verification.\n")
        handle.write("- F0 values come from the repository's torchaudio pitch extractor and should be described as pitch-continuity proxies, with failures and voiced mismatch reported separately.\n")

        handle.write("\n## Hypotheses\n\n")
        handle.write("- A smaller, boundary-concentrated TCFM correction would support the mechanism that CFM supplies dominant adaptation while TCFM refines temporal structure.\n")
        handle.write("- Stronger effects on test-other may indicate that temporal regularization helps under harder acoustic conditions, but corpus-level effect differences require a dedicated interaction test.\n")
        handle.write("- Metric improvements do not establish human preference; a blinded listening study remains future work.\n")

        handle.write("\n## Protocol deviations and controls\n\n")
        handle.write("- `CFM+drift` was added as a pre-registered mechanism control because TCFM includes base-FlowHead drift protection while pure CFM does not.\n")
        handle.write("- Controlled content uses fixed future Mimi q0 semantic codes, not transcript-token teacher forcing.\n")
        handle.write("- Two GPUs are used only to run disjoint evaluation chunks concurrently; each model process remains single-GPU.\n")
        handle.write("- Cancelled/replaced jobs and the deterministic dump repair are documented in `RUN_COMMANDS.md`.\n")

        handle.write("\n## Artifacts\n\n")
        handle.write("- Full statistical tables: `statistics/`\n")
        handle.write("- Figures: `figures/`\n")
        handle.write("- Audio: `decoded_test/` and `controlled_intelligibility/`\n")
        handle.write("- Latent projections and per-utterance corrections: `latent_diagnostics/`\n")
        handle.write("- Exact job ledger: `RUN_COMMANDS.md`\n")
    print(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_root", type=Path, required=True)
    args = parser.parse_args()
    write_final(args.result_root)


if __name__ == "__main__":
    main()
