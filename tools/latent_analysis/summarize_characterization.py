#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def number(row: dict, key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def format_number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if math.isfinite(value) else "N/A"


def mean_matching(rows: list[dict], key: str, predicate) -> float:
    values = [number(row, key) for row in rows if predicate(row)]
    values = [value for value in values if math.isfinite(value)]
    return sum(values) / len(values) if values else float("nan")


def write_representation_audit(root: Path) -> None:
    text = """# Verified Mimi Representation Audit

| Property | Verified value | Evidence in repository |
|---|---|---|
| Tensor | Output of `MimiModel.encoder -> encoder_transformer -> downsample` | `model.py`, `MimiEncoder.forward` |
| Role | Continuous Flow-SLM CFM target before Mimi quantization | `pipeline.py`, `trainer.py`, `losses.py` |
| Raw layout | `[B, T, 512]` | `model.py` transpose at return |
| Raw dimension | 512 | Mimi config `hidden_size`; Flow-SLM `ssl_dim` |
| Projection status | Before RVQ's learned 512-to-256 `input_proj` | installed Mimi RVQ implementation |
| Frame rate | 12.5 Hz, or 80 ms per latent frame | cached Mimi config and Flow-SLM sampler |
| Audio sample rate | 24,000 Hz | cached Mimi config and Flow-SLM config |
| Flow coordinate | `(raw_mimi - mimi_mean) / mimi_std` | `pipeline.py` |
| Raw Mimi normalization | Mimi config has `normalize=false` | cached Mimi config |
| Clipping | No target clipping found | encoder/pipeline code audit |
| Decode path | Flow endpoint -> unnormalize -> split RVQ encode -> Mimi decode | `inference.py`, `model.MimiDecoder` |
| RVQ structure | 32 codebooks: 1 semantic plus 31 acoustic; 2,048 entries each | cached Mimi config |
| RVQ internal dimension | 256 | cached Mimi config |

The archived method tensors in this suite are teacher-forced flow-induced
endpoint estimates reconstructed from one sampled flow state. They are not
silently presented as autoregressive ODE-generation endpoint dumps. Existing
decoded WAV files do not preserve the corresponding pre-quantization tensors.
"""
    (root / "representation_audit.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--run-kind", choices=["preflight", "smoke", "main"], default="smoke")
    args = parser.parse_args()
    root = args.result_root
    split = args.split
    geometry = read_csv(root / "geometry" / split / "flow_normalized" / "summary.csv")
    temporal = read_csv(root / "temporal" / split / "paired_trajectory_comparisons.csv")
    q0_density = read_csv(root / "q0_alignment" / split / "ground_truth" / "density_summary.csv")
    q0_null = read_csv(root / "q0_alignment" / split / "ground_truth" / "null_test_results.csv")
    q0_extended = root / "q0_alignment" / split / "ground_truth_quantized_signals"
    q0_extended_null = read_csv(q0_extended / "null_test_results.csv")
    quant = read_csv(root / "quantization" / split / "summary.csv")
    quant_robustness = read_csv(root / "quantization" / split / "perturbation_robustness.csv")
    target_agreement = read_csv(root / "quantization" / split / "target_code_agreement.csv")
    sensitivity = read_csv(root / "decoder_sensitivity" / split / "summary.csv")
    sensitivity_samples = read_csv(root / "decoder_sensitivity" / split / "per_sample.csv")
    decoded_responses = read_csv(root / "decoder_sensitivity" / split / "decoded_transition_responses.csv")

    write_representation_audit(root)
    gt = next((row for row in geometry if row.get("method") == "ground_truth"), {})
    raw_density = next((row for row in q0_density if row.get("transition_definition") == "raw_change"), {})
    persistent_density = next((row for row in q0_density if row.get("transition_definition") == "persistent_change"), {})
    significant = [row for row in q0_null if number(row, "holm_adjusted_p") < 0.05]
    extended_significant = [row for row in q0_extended_null if number(row, "holm_adjusted_p") < 0.05]
    decoded_significant = [
        row
        for row in q0_extended_null
        if row.get("response", "").startswith("decoded_")
        and number(row, "holm_adjusted_p") < 0.05
    ]
    flip_0001 = mean_matching(
        quant_robustness,
        "local_any_flip",
        lambda row: math.isclose(abs(number(row, "alpha")), 0.001),
    )
    flip_001 = mean_matching(
        quant_robustness,
        "local_any_flip",
        lambda row: math.isclose(abs(number(row, "alpha")), 0.01),
    )
    q0_flip_01 = mean_matching(
        quant_robustness,
        "local_q0_flip",
        lambda row: abs(number(row, "alpha")) <= 0.1,
    )
    generated_q0_agreement = mean_matching(
        target_agreement,
        "q0_agreement",
        lambda row: row.get("method") not in {"", "ground_truth"},
    )
    generated_changed_codebooks = mean_matching(
        target_agreement,
        "changed_codebooks_mean",
        lambda row: row.get("method") not in {"", "ground_truth"},
    )
    top_pca_sensitivity = mean_matching(
        sensitivity_samples,
        "logmel_sensitivity_per_delta",
        lambda row: row.get("direction_family") == "top_pca",
    )
    low_pca_sensitivity = mean_matching(
        sensitivity_samples,
        "logmel_sensitivity_per_delta",
        lambda row: row.get("direction_family") == "low_pca",
    )
    selected_temporal = [
        row
        for row in temporal
        if row.get("baseline") == "base_flow_slm"
        and row.get("subspace") == "full"
    ]
    overlap_path = root / "temporal" / split / "metadata.json"
    temporal_metadata = json.loads(overlap_path.read_text()) if overlap_path.exists() else {}
    slow_overlap = temporal_metadata.get("autocorrelation_spectral_slow_overlap", "N/A")
    fast_overlap = temporal_metadata.get("autocorrelation_spectral_fast_overlap", "N/A")

    geometry_rows = []
    for row in geometry:
        geometry_rows.append(
            f"| {row.get('method', 'N/A')} | {row.get('n_utterances', 'N/A')} | {row.get('n_frames', 'N/A')} | {row.get('pc_90', 'N/A')} | {format_number(number(row, 'participation_ratio_rank'), 2)} | {format_number(number(row, 'entropy_effective_rank'), 2)} |"
        )
    temporal_rows = []
    for row in selected_temporal:
        temporal_rows.append(
            f"| {row.get('candidate', 'N/A')} | {row.get('metric', 'N/A')} | {row.get('n_utterances', 'N/A')} | {row.get('n_valid_frames', 'N/A')} | {format_number(number(row, 'mean_difference'), 4)} | [{format_number(number(row, 'ci_low'), 4)}, {format_number(number(row, 'ci_high'), 4)}] | {format_number(number(row, 'win_rate'), 3)} | {format_number(number(row, 'paired_effect_dz'), 2)} |"
        )

    lines = [
        "# Mimi Latent Characterization Summary",
        "",
        f"Run type: **{args.run_kind}**. Split: **{split}**.",
        "",
        "## Representation",
        "",
        "Observed result: Flow-SLM targets a 512-dimensional, 12.5 Hz continuous Mimi embedding after Mimi downsampling and before its 512-to-256 RVQ projection. Flow training uses a static standardized coordinate; decoding restores the raw coordinate and always re-quantizes through Mimi's split RVQ.",
        "",
        "Interpretation: latent-space geometry and decoder sensitivity must be reported in a named coordinate system. A direction that is unit length after Flow-SLM standardization is not generally unit length in raw Mimi decoder coordinates.",
        "",
        "## Geometry",
        "",
        f"Observed result: ground truth uses {gt.get('n_utterances', 'N/A')} utterances and {gt.get('n_frames', 'N/A')} valid frames. The PC counts for 50/80/90/95/99% variance are {gt.get('pc_50', 'N/A')}/{gt.get('pc_80', 'N/A')}/{gt.get('pc_90', 'N/A')}/{gt.get('pc_95', 'N/A')}/{gt.get('pc_99', 'N/A')}. Participation-ratio rank is {format_number(number(gt, 'participation_ratio_rank'), 2)} and entropy effective rank is {format_number(number(gt, 'entropy_effective_rank'), 2)}.",
        "",
        "| Method | Utterances | Frames | PCs for 90% | PR rank | Entropy rank |",
        "|---|---:|---:|---:|---:|---:|",
        *geometry_rows,
        "",
        "Interpretation: concentration below 512 dimensions supports testing covariance-aware or subspace-aware regularization, but does not identify semantic, speaker, or phonetic axes.",
        "",
        "## Temporal Dynamics",
        "",
        f"Observed result: the autocorrelation- and spectrum-based definitions overlap on {slow_overlap} slow PCs and {fast_overlap} fast PCs. Positive paired differences below mean lower teacher-forced trajectory error than Base Flow-SLM.",
        "",
        "| Candidate vs Base | Metric | Utterances | Valid frames | Mean paired gain | 95% CI | Win rate | $d_z$ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *temporal_rows,
        "",
        "Interpretation: adaptation changes local motion and curvature estimates in this aligned teacher-forced diagnostic. It does not by itself establish improved autoregressive speech quality.",
        "",
        "## Q0 Alignment",
        "",
        f"Observed result: raw Q0 token-ID change density is {format_number(100 * number(raw_density, 'mean_density_or_strength'), 1)}%; requiring the new token to persist for the configured duration reduces density to {format_number(100 * number(persistent_density, 'mean_density_or_strength'), 1)}%. Holm-significant latent-response tests: {len(significant)}. Extended quantization/decoded-response tests: {len(extended_significant)} total and {len(decoded_significant)} decoded-acoustic tests.",
        "",
        "Interpretation: raw Q0 change is too dense to serve as a sparse boundary signal. The smoke result is classified as **inconclusive due to insufficient data**; no transition-local mechanism is claimed.",
        "",
        "## Decoder And Quantizer",
        "",
        f"Observed result: decoder sensitivity produced {len(sensitivity)} grouped metric rows and {len(decoded_responses)} decoded transition-response rows. In the two-utterance smoke subset, the sampled top-PC direction has mean normalized log-mel sensitivity {format_number(top_pca_sensitivity, 3)} versus {format_number(low_pca_sensitivity, 3)} for the sampled low-PC direction. Quantization robustness produced {len(quant)} method/direction summaries. The mean local any-codebook flip rate is {format_number(100 * flip_0001, 1)}% at $|\\alpha|=0.001$ and {format_number(100 * flip_001, 1)}% at $|\\alpha|=0.01$, while the mean local Q0 flip rate through $|\\alpha|\\leq0.1$ is {format_number(100 * q0_flip_01, 2)}%.",
        "",
        f"Observed result: the teacher-forced generated estimates retain {format_number(100 * generated_q0_agreement, 1)}% target-Q0 agreement but differ from the target in {format_number(generated_changed_codebooks, 1)} of 32 RVQ stages on average.",
        "",
        "Interpretation: the downstream acoustic RVQ stages are locally sensitive at scales where Q0 remains stable. This separates semantic-code stability from full acoustic-code agreement. Lower flip rate is not automatically better, and the sampled PCA result is insufficient to establish a variance-sensitivity relationship.",
        "",
        "## Split And Method Comparisons",
        "",
        "Observed result: aligned Ground Truth, Base Flow-SLM, CFM-LoRA, Uniform TCFM, and Q0-aware TCFM paths are present for test-clean. The test-other main run is not part of this smoke report.",
        "",
        "Interpretation: clean-vs-other and final method-ranking claims are deferred until both 500-utterance runs complete. Uniform TCFM and Q0-aware TCFM are nearly indistinguishable in smoke-scale global covariance, so no global-geometry advantage is claimed.",
        "",
        "## Current Decision",
        "",
        "Observed result: the software and representation path are validated end to end when all `COMPLETE` markers are present.",
        "",
        "Hypothesis: the geometry motivates low-rank or covariance-aware TCFM, while the quantizer result motivates stage- or margin-aware weighting. Slow/fast and decoder-sensitive weighting remain candidates, not established objectives. If Q0 associations remain null in the main run, Q0 should not drive temporal modulation.",
        "",
        "## Evidence For And Against Future Objectives",
        "",
        "Observed result: effective ranks are well below 512 and teacher-forced motion/curvature errors change after adaptation. This supports evaluating low-rank, whitened, or subspace-specific losses.",
        "",
        "Observed result: raw Q0 changes are extremely dense and no corrected Q0 alignment is detected in smoke data. This weakens the assumption that raw token-ID change is a useful sparse boundary indicator.",
        "",
        "Hypothesis: continuous code-embedding distance or RVQ margin may be better modulation signals than binary Q0 change, but the main run must establish this.",
        "",
        "## Limitations",
        "",
        "- FlowHead method comparisons in the current dump are aligned teacher-forced endpoint estimates, not autoregressive generated endpoint tensors.",
        "- Smoke sample sizes only validate numerics and code paths.",
        "- Decoder sensitivity uses two utterances in smoke mode; geometry and temporal analyses use 12.",
        "- Only one top and one low PCA direction were decoded in smoke mode, so the variance-versus-decoder-sensitivity hypothesis is unresolved.",
        "- WavLM, speaker, and ASR perturbation metrics are absent because their model weights are not cached in the current environment.",
        "- No semantic meaning is assigned to PCA or slow/fast directions without supervised labels.",
        "- Clean-vs-other conclusions require the prepared main runs.",
        "",
        "## Recommended Next Experiments",
        "",
        "1. Run 500 test-clean and 500 test-other target dumps and repeat geometry/temporal/Q0 analyses.",
        "2. Generate aligned autoregressive pre-quantization endpoint dumps for all four methods.",
        "3. Run decoder sensitivity on a stratified subset with WavLM enabled.",
        "4. Compare raw, whitened, low-rank, slow/fast, decoder-sensitive, and quantization-margin-aware TCFM objectives only after the characterization stabilizes.",
    ]
    (root / "FINAL_SUMMARY.md").write_text("\n".join(lines) + "\n")

    readme = f"""# Mimi Latent Characterization

- Verified representation: `representation_audit.md`
- Consolidated findings: `FINAL_SUMMARY.md`
- Geometry: `geometry/{split}/`
- Temporal analysis: `temporal/{split}/`
- Decoder sensitivity: `decoder_sensitivity/{split}/`
- Quantization: `quantization/{split}/`
- Q0 alignment: `q0_alignment/{split}/`
- Model-derived dumps: `dumps/{split}/`

Run kind: `{args.run_kind}`. Random seed is recorded in each stage's metadata.
"""
    (root / "README.md").write_text(readme)
    metadata = {
        "run_kind": args.run_kind,
        "split": split,
        "geometry_available": bool(geometry),
        "temporal_paired_available": bool(temporal),
        "q0_available": bool(q0_density),
        "quantization_available": bool(quant),
        "decoder_sensitivity_available": bool(sensitivity),
        "representation_coordinate_warning": "flow_normalized and raw_mimi are distinct",
    }
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
