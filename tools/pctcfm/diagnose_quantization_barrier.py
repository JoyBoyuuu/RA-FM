#!/usr/bin/env python3
"""Matched C1-to-DistTCFM Mimi quantization-barrier diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import MimiModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

METHODS = ("M3", "E3")
ALL_SYSTEMS = ("target", "C0", "C1", "M3", "E3")


def _project(rvq, value: torch.Tensor) -> torch.Tensor:
    return rvq.input_proj(value) if rvq.input_proj is not None else value


def _mimi_distance(frames: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Use Mimi's exact torch.cdist path so near-tie hard assignments agree."""
    return torch.cdist(frames[None], codebook[None], p=2)[0]


def _cosine(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    numerator = (left * right).sum(-1)
    denominator = torch.linalg.vector_norm(left, dim=-1) * torch.linalg.vector_norm(right, dim=-1)
    return numerator / denominator.clamp_min(1e-12)


def _nearest_wrong(distance_sq: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    masked = distance_sq.clone()
    masked.scatter_(1, target[:, None], torch.inf)
    value, index = masked.min(1)
    return value, index


def _boundary_distance(
    distance_sq: torch.Tensor,
    assigned: torch.Tensor,
    competitor: torch.Tensor,
    codebook: torch.Tensor,
) -> torch.Tensor:
    rows = torch.arange(assigned.numel(), device=assigned.device)
    numerator = (distance_sq[rows, competitor] - distance_sq[rows, assigned]).abs()
    normal = torch.linalg.vector_norm(codebook[assigned] - codebook[competitor], dim=1)
    return numerator / (2.0 * normal.clamp_min(1e-12))


def _hard_branch_final(rvq, value: torch.Tensor, layers: int) -> torch.Tensor:
    residual = _project(rvq, value).float()
    quantized_sum = torch.zeros_like(residual)
    for layer in rvq.layers[:layers]:
        codes = layer.encode(residual).squeeze(0)
        quantized = layer.codebook.embed.float()[codes].T.unsqueeze(0)
        quantized_sum += quantized
        residual -= quantized
    return quantized_sum


def _branch_rows(
    rvq,
    tensors: dict[str, torch.Tensor],
    layers: int,
    offset: int,
    sample_id: str,
    seed: int,
    boundary_frames: int,
    confidence_temperature: float,
) -> tuple[list[dict], dict[str, torch.Tensor]]:
    residuals = {name: _project(rvq, value).float() for name, value in tensors.items()}
    branch_inputs = {name: value.clone() for name, value in residuals.items()}
    target_final = _hard_branch_final(rvq, tensors["target"], layers)
    rows: list[dict] = []
    codes_by_system = {name: [] for name in tensors}

    for local_codebook, layer in enumerate(rvq.layers[:layers]):
        codebook_index = offset + local_codebook
        codebook = layer.codebook.embed.detach().float()
        stage: dict[str, dict[str, torch.Tensor]] = {}
        for name, residual in residuals.items():
            frames = residual.squeeze(0).T.contiguous()
            distance = _mimi_distance(frames, codebook)
            distance_sq = distance.square()
            hard_code = layer.encode(residual).squeeze(0)
            frame_rows = torch.arange(hard_code.numel(), device=hard_code.device)
            top1 = distance[frame_rows, hard_code]
            other_distance = distance.clone()
            other_distance.scatter_(1, hard_code[:, None], torch.inf)
            top2 = other_distance.min(1).values
            logits = -distance_sq / confidence_temperature
            confidence = torch.exp(logits[frame_rows, hard_code] - torch.logsumexp(logits, 1))
            stage[name] = {
                "distance_sq": distance_sq,
                "code": hard_code,
                "top1": top1,
                "top2": top2,
                "confidence": confidence,
            }
            codes_by_system[name].append(hard_code)

        target_code = stage["target"]["code"]
        c1_code = stage["C1"]["code"]
        frame_index = torch.arange(target_code.numel(), device=target_code.device)
        c1_target_sq = stage["C1"]["distance_sq"][frame_index, target_code]
        c1_wrong_sq, c1_wrong_code = _nearest_wrong(stage["C1"]["distance_sq"], target_code)
        c1_margin = c1_wrong_sq.sqrt() - c1_target_sq.sqrt()

        for method in METHODS:
            values = stage[method]
            method_code = values["code"]
            method_target_sq = values["distance_sq"][frame_index, target_code]
            method_wrong_sq, method_wrong_code = _nearest_wrong(values["distance_sq"], target_code)
            method_margin = method_wrong_sq.sqrt() - method_target_sq.sqrt()
            c1_correct = c1_code.eq(target_code)
            method_correct = method_code.eq(target_code)
            changed = method_code.ne(c1_code)
            outcomes = np.full(target_code.numel(), "unchanged_incorrect", dtype=object)
            outcomes[(c1_correct & method_correct).cpu().numpy()] = "correct_retained"
            outcomes[((~c1_correct) & method_correct).cpu().numpy()] = "incorrect_corrected"
            outcomes[(c1_correct & (~method_correct)).cpu().numpy()] = "correct_corrupted"
            outcomes[((~c1_correct) & (~method_correct) & changed).cpu().numpy()] = "incorrect_redirected"

            competitor = torch.where(c1_correct, c1_wrong_code, target_code)
            boundary = _boundary_distance(
                stage["C1"]["distance_sq"], c1_code, competitor, codebook
            )
            delta = (residuals[method] - residuals["C1"]).squeeze(0).T
            correction_norm = torch.linalg.vector_norm(delta, dim=1)
            target_direction = codebook[target_code] - residuals["C1"].squeeze(0).T
            target_residual_direction = residuals["target"].squeeze(0).T - residuals["C1"].squeeze(0).T
            boundary_direction = codebook[competitor] - codebook[c1_code]
            wrong_direction = codebook[c1_wrong_code] - residuals["C1"].squeeze(0).T
            input_delta = (branch_inputs[method] - branch_inputs["C1"]).squeeze(0).T
            final_direction = (target_final - branch_inputs["C1"]).squeeze(0).T

            cpu = {
                "target_code": target_code.cpu().numpy(),
                "c1_code": c1_code.cpu().numpy(),
                "method_code": method_code.cpu().numpy(),
                "c1_correct": c1_correct.cpu().numpy(),
                "method_correct": method_correct.cpu().numpy(),
                "changed": changed.cpu().numpy(),
                "c1_target_distance": c1_target_sq.sqrt().cpu().numpy(),
                "method_target_distance": method_target_sq.sqrt().cpu().numpy(),
                "c1_nearest_wrong_distance": c1_wrong_sq.sqrt().cpu().numpy(),
                "method_nearest_wrong_distance": method_wrong_sq.sqrt().cpu().numpy(),
                "c1_margin": c1_margin.cpu().numpy(),
                "method_margin": method_margin.cpu().numpy(),
                "c1_confidence": stage["C1"]["confidence"].cpu().numpy(),
                "method_confidence": values["confidence"].cpu().numpy(),
                "c1_top_gap": (stage["C1"]["top2"] - stage["C1"]["top1"]).cpu().numpy(),
                "method_top_gap": (values["top2"] - values["top1"]).cpu().numpy(),
                "boundary_distance": boundary.cpu().numpy(),
                "correction_norm": correction_norm.cpu().numpy(),
                "correction_boundary_ratio": (correction_norm / boundary.clamp_min(1e-8)).cpu().numpy(),
                "cos_target_code": _cosine(delta, target_direction).cpu().numpy(),
                "cos_target_residual": _cosine(delta, target_residual_direction).cpu().numpy(),
                "cos_target_final_quantized": _cosine(input_delta, final_direction).cpu().numpy(),
                "cos_boundary": _cosine(delta, boundary_direction).cpu().numpy(),
                "cos_nearest_wrong": _cosine(delta, wrong_direction).cpu().numpy(),
            }
            for frame in range(target_code.numel()):
                row = {
                    "sample_id": sample_id,
                    "seed": seed,
                    "method": method,
                    "frame": frame,
                    "codebook": codebook_index,
                    "codebook_group": (
                        "Q0" if codebook_index == 0 else
                        "Q0-Q3" if codebook_index <= 3 else
                        "Q4-Q7" if codebook_index <= 7 else "Q8-Q15"
                    ),
                    "region": "boundary" if frame < boundary_frames else "non_boundary",
                    "outcome": outcomes[frame],
                }
                for key, value in cpu.items():
                    scalar = value[frame]
                    row[key] = int(scalar) if key in {"target_code", "c1_code", "method_code"} else float(scalar)
                row["target_margin_delta"] = row["method_margin"] - row["c1_margin"]
                row["target_distance_gain"] = row["c1_target_distance"] - row["method_target_distance"]
                row["top_gap_delta"] = row["method_top_gap"] - row["c1_top_gap"]
                rows.append(row)

        for name, values in stage.items():
            quantized = codebook[values["code"]].T.unsqueeze(0)
            residuals[name] = residuals[name] - quantized

    return rows, {name: torch.stack(codes, dim=1) for name, codes in codes_by_system.items()}


def _masked_temporal_metrics(value: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    def mse(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.float() - b.float()).square().mean().item())

    output = {"endpoint": mse(value, target)}
    output["motion"] = mse(value[1:] - value[:-1], target[1:] - target[:-1]) if len(value) > 1 else math.nan
    output["shape"] = (
        mse(value[2:] - 2 * value[1:-1] + value[:-2], target[2:] - 2 * target[1:-1] + target[:-2])
        if len(value) > 2 else math.nan
    )
    output["boundary"] = mse(value[0], target[0])
    return output


def _write_csv_atomic(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty table: {path}")
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-quantizers", type=int, default=16)
    parser.add_argument("--boundary-frames", type=int, default=2)
    parser.add_argument("--confidence-temperature", type=float, default=0.1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.num_quantizers != 16:
        raise ValueError("the matched primary decoded protocol uses exactly 16 Mimi codebooks")
    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    records = payload["records"][: args.limit] if args.limit else payload["records"]
    seed = int(payload["meta"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Mimi diagnostics must run in a Slurm GPU allocation")
    mimi = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    for parameter in mimi.parameters():
        parameter.requires_grad = False
    mean = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_mean.npy")).float().to(device)
    std = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_std.npy")).float().to(device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame_path = args.output_dir / "per_frame_codebook.csv"
    frame_tmp = frame_path.with_suffix(f".{os.getpid()}.tmp")
    frame_handle = frame_tmp.open("w", newline="")
    frame_writer = None
    utterance_rows: list[dict] = []
    outcome_counts: dict[str, dict[str, int]] = {method: {} for method in METHODS}

    with torch.inference_mode():
        for record_index, record in enumerate(records):
            tensors = {
                name: (record[name].float().to(device) * std + mean).T.unsqueeze(0)
                for name in ALL_SYSTEMS
            }
            quantizer = mimi.quantizer
            semantic_rows, semantic_codes = _branch_rows(
                quantizer.semantic_residual_vector_quantizer,
                tensors,
                int(quantizer.num_semantic_quantizers),
                0,
                record["sample_id"], seed, args.boundary_frames, args.confidence_temperature,
            )
            acoustic_count = args.num_quantizers - int(quantizer.num_semantic_quantizers)
            acoustic_rows, acoustic_codes = _branch_rows(
                quantizer.acoustic_residual_vector_quantizer,
                tensors,
                acoustic_count,
                int(quantizer.num_semantic_quantizers),
                record["sample_id"], seed, args.boundary_frames, args.confidence_temperature,
            )
            frame_rows = semantic_rows + acoustic_rows
            if frame_writer is None:
                frame_writer = csv.DictWriter(frame_handle, fieldnames=list(frame_rows[0]))
                frame_writer.writeheader()
            frame_writer.writerows(frame_rows)
            for row in frame_rows:
                counts = outcome_counts[row["method"]]
                counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1

            codes = {
                name: torch.cat([semantic_codes[name], acoustic_codes[name]], dim=1)
                for name in ALL_SYSTEMS
            }
            for name, code in codes.items():
                reference_codes = mimi.quantizer.encode(tensors[name], args.num_quantizers).squeeze(1).T
                if not torch.equal(code, reference_codes):
                    mismatch = int(code.ne(reference_codes).sum().item())
                    raise RuntimeError(f"split hard trace mismatch for {name}: {mismatch} indices")
            hard = {
                name: mimi.quantizer.decode(code.T.unsqueeze(0)).squeeze(0).T.float()
                for name, code in codes.items()
            }
            continuous = {name: record[name].float() for name in ("C1", *METHODS)}
            target_continuous = record["target"].float()
            target_hard = hard["target"]
            for method in METHODS:
                c1_cont = _masked_temporal_metrics(continuous["C1"], target_continuous)
                method_cont = _masked_temporal_metrics(continuous[method], target_continuous)
                c1_hard = _masked_temporal_metrics(hard["C1"], target_hard)
                method_hard = _masked_temporal_metrics(hard[method], target_hard)
                c1_codes = codes["C1"].squeeze(0)
                method_codes = codes[method].squeeze(0)
                target_codes = codes["target"].squeeze(0)
                c1_correct = c1_codes.eq(target_codes)
                method_correct = method_codes.eq(target_codes)
                changed = method_codes.ne(c1_codes)
                transition_target = target_codes[1:].ne(target_codes[:-1]).float()
                transition_c1 = c1_codes[1:].ne(c1_codes[:-1]).float()
                transition_method = method_codes[1:].ne(method_codes[:-1]).float()
                row = {
                    "sample_id": record["sample_id"], "seed": seed, "method": method,
                    "frames": int(record["length"]),
                    "code_agreement_c1": float(c1_correct.float().mean().item()),
                    "code_agreement_method": float(method_correct.float().mean().item()),
                    "code_agreement_gain": float((method_correct.float().mean() - c1_correct.float().mean()).item()),
                    "desired_flip_rate": float(((~c1_correct) & method_correct).float().mean().item()),
                    "undesired_flip_rate": float((c1_correct & (~method_correct)).float().mean().item()),
                    "any_frame_change_rate": float(changed.any(1).float().mean().item()),
                    "mean_changed_codebooks": float(changed.float().sum(1).mean().item()),
                    "transition_mismatch_c1": float((transition_c1 - transition_target).abs().mean().item()),
                    "transition_mismatch_method": float((transition_method - transition_target).abs().mean().item()),
                }
                for metric in c1_cont:
                    row[f"continuous_{metric}_c1"] = c1_cont[metric]
                    row[f"continuous_{metric}_method"] = method_cont[metric]
                    row[f"continuous_{metric}_gain"] = c1_cont[metric] - method_cont[metric]
                    row[f"quantized_{metric}_c1"] = c1_hard[metric]
                    row[f"quantized_{metric}_method"] = method_hard[metric]
                    row[f"quantized_{metric}_gain"] = c1_hard[metric] - method_hard[metric]
                utterance_rows.append(row)
            if (record_index + 1) % 16 == 0 or record_index + 1 == len(records):
                print(f"diagnosed={record_index + 1}/{len(records)}", flush=True)

    frame_handle.close()
    os.replace(frame_tmp, frame_path)
    _write_csv_atomic(args.output_dir / "per_utterance.csv", utterance_rows)
    summary = {
        "status": "completed",
        "seed": seed,
        "records": len(records),
        "frames": sum(int(record["length"]) for record in records),
        "num_quantizers": args.num_quantizers,
        "semantic_quantizers": int(mimi.quantizer.num_semantic_quantizers),
        "acoustic_quantizers_used": args.num_quantizers - int(mimi.quantizer.num_semantic_quantizers),
        "codebook_size": int(mimi.config.codebook_size),
        "codebook_dim": int(mimi.config.codebook_dim),
        "outcome_counts": outcome_counts,
        "boundary_formula": "abs(||r-e_b||^2-||r-e_a||^2)/(2||e_a-e_b||)",
        "correction_boundary_ratio": "||r_method-r_C1||/(d_boundary+1e-8)",
    }
    temporary = args.output_dir / f"summary.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True))
    os.replace(temporary, args.output_dir / "summary.json")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
