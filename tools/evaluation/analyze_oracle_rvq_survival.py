#!/usr/bin/env python3
"""Compare candidate hard-RVQ codes with matched Pointwise TCFM outputs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aligned_codes(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as archive:
        generated = archive["generated_future_codes"]
        natural = archive["natural_future_codes"]
        intended = archive["intended_q0"]
    frames = min(len(generated), len(natural))
    codebooks = min(generated.shape[1], natural.shape[1])
    return generated[:frames, :codebooks], natural[:frames, :codebooks], intended


def safe_rate(numerator: np.ndarray, denominator: np.ndarray) -> float:
    count = int(denominator.sum())
    return float(numerator[denominator].mean()) if count else float("nan")


def compare(candidate: np.ndarray, baseline: np.ndarray, target: np.ndarray) -> dict:
    frames = min(len(candidate), len(baseline), len(target))
    codebooks = min(candidate.shape[1], baseline.shape[1], target.shape[1])
    candidate = candidate[:frames, :codebooks]
    baseline = baseline[:frames, :codebooks]
    target = target[:frames, :codebooks]
    changed = candidate != baseline
    baseline_correct = baseline == target
    candidate_correct = candidate == target
    corrected = changed & ~baseline_correct & candidate_correct
    corrupted = changed & baseline_correct & ~candidate_correct
    changed_count = int(changed.sum())
    output = {
        "frames": frames,
        "codebooks": codebooks,
        "changed_any_code_rate": float(changed.any(axis=1).mean()),
        "mean_changed_codebooks": float(changed.sum(axis=1).mean()),
        "changed_code_rate": float(changed.mean()),
        "target_consistent_change_rate": float(corrected.sum() / max(changed_count, 1)),
        "target_inconsistent_change_rate": float(corrupted.sum() / max(changed_count, 1)),
        "correct_code_retained": safe_rate(candidate_correct, baseline_correct),
        "incorrect_code_corrected": safe_rate(candidate_correct, ~baseline_correct),
        "correct_code_corrupted": safe_rate(~candidate_correct, baseline_correct),
        "candidate_reference_agreement": float(candidate_correct.mean()),
        "c1_reference_agreement": float(baseline_correct.mean()),
        "reference_agreement_delta": float(candidate_correct.mean() - baseline_correct.mean()),
        "candidate_full_frame_agreement": float(candidate_correct.all(axis=1).mean()),
        "c1_full_frame_agreement": float(baseline_correct.all(axis=1).mean()),
    }
    q0_changed = changed[:, 0]
    q0_base_correct = baseline_correct[:, 0]
    q0_candidate_correct = candidate_correct[:, 0]
    output.update(
        {
            "q0_changed_rate": float(q0_changed.mean()),
            "q0_reference_agreement_delta": float(
                q0_candidate_correct.mean() - q0_base_correct.mean()
            ),
            "q0_correct_retained": safe_rate(q0_candidate_correct, q0_base_correct),
            "q0_incorrect_corrected": safe_rate(q0_candidate_correct, ~q0_base_correct),
            "q0_correct_corrupted": safe_rate(~q0_candidate_correct, q0_base_correct),
        }
    )
    for codebook in range(codebooks):
        output[f"codebook_{codebook}_agreement_delta"] = float(
            candidate_correct[:, codebook].mean() - baseline_correct[:, codebook].mean()
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--base_method", default="C1_tcfm")
    parser.add_argument("--methods", nargs="+", default=["C0_cfm", "M3_meanvar_10pct", "E3_energy_10pct"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2026])
    parser.add_argument("--splits", nargs="+", default=["test_clean", "test_other"])
    parser.add_argument("--inference_seed", type=int, default=7001)
    args = parser.parse_args()
    rows = []
    for method in args.methods:
        for seed in args.seeds:
            for split in args.splits:
                candidate_dir = (
                    args.root
                    / method
                    / f"seed_{seed}"
                    / "metrics/semantic_codes"
                    / split
                    / f"inference_seed_{args.inference_seed}"
                    / "chunk_0/samples"
                )
                baseline_dir = (
                    args.root
                    / args.base_method
                    / f"seed_{seed}"
                    / "metrics/semantic_codes"
                    / split
                    / f"inference_seed_{args.inference_seed}"
                    / "chunk_0/samples"
                )
                candidate_paths = sorted(candidate_dir.glob("*.npz"))
                if len(candidate_paths) != 128:
                    raise ValueError(f"expected 128 RVQ archives in {candidate_dir}, got {len(candidate_paths)}")
                for candidate_path in candidate_paths:
                    baseline_path = baseline_dir / candidate_path.name
                    if not baseline_path.is_file():
                        raise FileNotFoundError(baseline_path)
                    candidate, target, intended = aligned_codes(candidate_path)
                    baseline, baseline_target, baseline_intended = aligned_codes(baseline_path)
                    if not np.array_equal(target, baseline_target):
                        raise ValueError(f"natural RVQ target mismatch: {candidate_path.name}")
                    if not np.array_equal(intended, baseline_intended):
                        raise ValueError(f"oracle semantic target mismatch: {candidate_path.name}")
                    rows.append(
                        {
                            "method": method,
                            "base_method": args.base_method,
                            "training_seed": seed,
                            "split": split,
                            "sample_id": candidate_path.stem,
                            **compare(candidate, baseline, target),
                        }
                    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_sample_rvq_survival.csv", rows)
    numeric = [key for key in rows[0] if key not in {"method", "base_method", "training_seed", "split", "sample_id"}]
    summary = []
    for method in args.methods:
        for seed in args.seeds:
            for split in args.splits:
                selected = [row for row in rows if row["method"] == method and row["training_seed"] == seed and row["split"] == split]
                for metric in numeric:
                    values = np.asarray([row[metric] for row in selected], dtype=float)
                    values = values[np.isfinite(values)]
                    if len(values):
                        summary.append(
                            {
                                "method": method,
                                "training_seed": seed,
                                "split": split,
                                "metric": metric,
                                "n": len(values),
                                "mean": float(values.mean()),
                                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                            }
                        )
    write_csv(args.output_dir / "rvq_survival_summary.csv", summary)
    payload = {"status": "completed", "samples": len(rows), "methods": args.methods, "base_method": args.base_method}
    temporary = args.output_dir / f".summary.json.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(temporary, args.output_dir / "summary.json")
    print(payload)


if __name__ == "__main__":
    main()
