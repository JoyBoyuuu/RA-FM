#!/usr/bin/env python3
"""Apply the predeclared decoded-bridge success and continuation gates."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


ACOUSTIC_PRIMARY = {
    "wavlm_embedding_distance",
    "wavlm_cosine_similarity",
    "boundary_mfcc_transition_error",
    "boundary_log_f0_transition_error",
    "boundary_mel_motion_error",
    "boundary_mel_curvature_error",
    "future_mel_motion_error",
    "future_mel_curvature_error",
}
INTELLIGIBILITY_DIAGNOSTICS = {
    "wer",
    "cer",
    "generated_asr_avg_logprob",
    "generated_asr_no_speech_prob",
    "generated_asr_adjacent_repetition_ratio",
}
MECHANISM_PRIMARY = {
    "code_target_agreement_gain",
    "target_code_distance_gain",
    "target_cell_boundary_gain",
}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def value(row: dict, key: str) -> float:
    try:
        result = float(row[key])
    except (KeyError, TypeError, ValueError):
        return math.nan
    return result


def significant_positive(row: dict, low_key: str) -> bool:
    return (
        value(row, low_key) > 0
        and value(row, "winning_seeds") >= 2
        and value(row, "holm_adjusted_p") < 0.05
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    controlled = read_rows(
        args.result_root / "statistics/full_controlled/controlled_hierarchical.csv"
    )
    mechanism = read_rows(
        args.result_root / "statistics/full_mechanism/quantization_hierarchical.csv"
    )

    acoustic_hits = [
        row
        for row in controlled
        if row["metric"] in ACOUSTIC_PRIMARY and significant_positive(row, "ci_low")
    ]
    resolved_intelligibility_degradation = [
        row
        for row in controlled
        if row["metric"] in INTELLIGIBILITY_DIAGNOSTICS and value(row, "ci_high") < 0
    ]
    mechanism_hits = [
        row
        for row in mechanism
        if row["region"] == "full"
        and row["metric"] in MECHANISM_PRIMARY
        and significant_positive(row, "hierarchical_ci_low")
    ]

    criterion_1 = bool(acoustic_hits)
    criterion_2 = not resolved_intelligibility_degradation
    criterion_3 = bool(mechanism_hits)
    full_success = criterion_1 and criterion_2 and criterion_3
    free_continuation_authorized = full_success

    payload = {
        "criterion_1_controlled_decoded_improvement": criterion_1,
        "criterion_2_no_resolved_intelligibility_degradation": criterion_2,
        "criterion_3_mechanism_linkage": criterion_3,
        "full_success": full_success,
        "free_continuation_authorized": free_continuation_authorized,
        "acoustic_hits": [
            {key: row.get(key) for key in ("split", "metric", "mean_seed_effect", "ci_low", "ci_high", "winning_seeds", "holm_adjusted_p")}
            for row in acoustic_hits
        ],
        "resolved_intelligibility_degradation": [
            {key: row.get(key) for key in ("split", "metric", "mean_seed_effect", "ci_low", "ci_high")}
            for row in resolved_intelligibility_degradation
        ],
        "mechanism_hits": [
            {key: row.get(key) for key in ("split", "metric", "mean_seed_effect", "hierarchical_ci_low", "hierarchical_ci_high", "winning_seeds", "holm_adjusted_p")}
            for row in mechanism_hits
        ],
        "rule": "All three required criteria must pass before free continuation.",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "full_gate.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True)
    )
    with (args.output_dir / "FULL_GATE.md").open("w") as handle:
        handle.write("# Decoder-Feature-Aware TCFM Full Gate\n\n")
        handle.write("| Criterion | Result |\n|---|---|\n")
        handle.write(
            f"| Registered controlled acoustic improvement | {'PASS' if criterion_1 else 'NOT MET'} |\n"
        )
        handle.write(
            f"| No resolved controlled intelligibility degradation | {'PASS' if criterion_2 else 'NOT MET'} |\n"
        )
        handle.write(
            f"| Registered quantization mechanism improvement | {'PASS' if criterion_3 else 'NOT MET'} |\n"
        )
        handle.write(
            f"| Overall method success | {'PASS' if full_success else 'NOT MET'} |\n"
        )
        handle.write(
            f"| Free-continuation evaluation | {'AUTHORIZED' if free_continuation_authorized else 'STOPPED BY GATE'} |\n\n"
        )
        handle.write(
            "A controlled acoustic hit requires a favorable hierarchical 95% CI, "
            "at least 2/3 favorable seeds, and Holm-adjusted p < 0.05. The same "
            "rule is used for registered quantization mechanism metrics.\n\n"
        )
        handle.write("## Controlled acoustic hits\n\n")
        if acoustic_hits:
            for row in acoustic_hits:
                handle.write(f"- test-{row['split']}: `{row['metric']}`\n")
        else:
            handle.write("- None.\n")
        handle.write("\n## Resolved intelligibility degradations\n\n")
        if resolved_intelligibility_degradation:
            for row in resolved_intelligibility_degradation:
                handle.write(f"- test-{row['split']}: `{row['metric']}`\n")
        else:
            handle.write("- None.\n")
        handle.write("\n## Quantization mechanism hits\n\n")
        if mechanism_hits:
            for row in mechanism_hits:
                handle.write(f"- test-{row['split']}: `{row['metric']}`\n")
        else:
            handle.write("- None.\n")


if __name__ == "__main__":
    main()
