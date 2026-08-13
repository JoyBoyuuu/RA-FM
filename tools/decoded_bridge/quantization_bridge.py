#!/usr/bin/env python3
"""Paired 16-stage Mimi RVQ analysis for matched CFM+drift and TCFM endpoints."""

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


def squared_distances(frames: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Return pairwise squared distances for [T,D] frames and [K,D] codes."""
    values = frames.square().sum(dim=1, keepdim=True)
    codes = codebook.square().sum(dim=1).unsqueeze(0)
    return (values + codes - 2.0 * frames @ codebook.T).clamp_min(0.0)


def voronoi_boundary_distance(
    distance_sq: torch.Tensor,
    assigned: torch.Tensor,
    competitor: torch.Tensor,
    codebook: torch.Tensor,
) -> torch.Tensor:
    """Signed distance to the bisector between assigned and competitor codes."""
    rows = torch.arange(distance_sq.shape[0], device=distance_sq.device)
    assigned_distance = distance_sq[rows, assigned]
    competitor_distance = distance_sq[rows, competitor]
    code_distance = torch.linalg.vector_norm(
        codebook[assigned] - codebook[competitor], dim=1
    ).clamp_min(1e-12)
    return (competitor_distance - assigned_distance) / (2.0 * code_distance)


def target_cell_boundary_distance(
    distance_sq: torch.Tensor, target_codes: torch.Tensor, codebook: torch.Tensor
) -> torch.Tensor:
    """Signed distance to the closest target-cell bisector; negative means outside."""
    target_vectors = codebook[target_codes]
    pair_distance = torch.cdist(target_vectors, codebook).clamp_min(1e-12)
    rows = torch.arange(distance_sq.shape[0], device=distance_sq.device)
    target_distance = distance_sq[rows, target_codes].unsqueeze(1)
    signed = (distance_sq - target_distance) / (2.0 * pair_distance)
    signed[rows, target_codes] = torch.inf
    return signed.min(dim=1).values


def project(rvq, embeddings: torch.Tensor) -> torch.Tensor:
    return rvq.input_proj(embeddings) if rvq.input_proj is not None else embeddings


def branch_trace(
    rvq,
    tensors: dict[str, torch.Tensor],
    num_layers: int,
) -> dict[str, dict[str, torch.Tensor]]:
    residuals = {name: project(rvq, value).float() for name, value in tensors.items()}
    output: dict[str, dict[str, list[torch.Tensor]]] = {
        name: {
            "codes": [],
            "nearest_distance": [],
            "second_distance": [],
            "distance_margin": [],
            "normalized_margin": [],
            "current_boundary": [],
            "target_code_distance": [],
            "target_cell_boundary": [],
            "residual_norm": [],
        }
        for name in tensors
    }
    correction_norm = []
    correction_to_boundary = []

    for layer in rvq.layers[:num_layers]:
        codebook = layer.codebook.embed.float()
        stage = {}
        for name, residual in residuals.items():
            frames = residual.squeeze(0).T.contiguous()
            distance_sq = squared_distances(frames, codebook)
            nearest_values, nearest_indices = torch.topk(
                distance_sq, k=2, largest=False, dim=1
            )
            stage[name] = {
                "distance_sq": distance_sq,
                "nearest": nearest_indices[:, 0],
                "second": nearest_indices[:, 1],
                "nearest_sq": nearest_values[:, 0],
                "second_sq": nearest_values[:, 1],
            }

        target_codes = stage["target"]["nearest"]
        for name, values in stage.items():
            rows = torch.arange(target_codes.shape[0], device=target_codes.device)
            nearest = values["nearest"]
            second = values["second"]
            nearest_distance = values["nearest_sq"].sqrt()
            second_distance = values["second_sq"].sqrt()
            margin = second_distance - nearest_distance
            current_boundary = voronoi_boundary_distance(
                values["distance_sq"], nearest, second, codebook
            )
            target_distance = values["distance_sq"][rows, target_codes].sqrt()
            target_boundary = target_cell_boundary_distance(
                values["distance_sq"], target_codes, codebook
            )
            destination = output[name]
            destination["codes"].append(nearest)
            destination["nearest_distance"].append(nearest_distance)
            destination["second_distance"].append(second_distance)
            destination["distance_margin"].append(margin)
            destination["normalized_margin"].append(
                margin / second_distance.clamp_min(1e-8)
            )
            destination["current_boundary"].append(current_boundary)
            destination["target_code_distance"].append(target_distance)
            destination["target_cell_boundary"].append(target_boundary)
            destination["residual_norm"].append(
                torch.linalg.vector_norm(residuals[name], dim=1).squeeze(0)
            )

        delta = residuals["tcfm"] - residuals["cfm_drift"]
        delta_norm = torch.linalg.vector_norm(delta, dim=1).squeeze(0)
        correction_norm.append(delta_norm)
        correction_to_boundary.append(
            delta_norm / output["cfm_drift"]["current_boundary"][-1].clamp_min(1e-8)
        )

        for name, values in stage.items():
            quantized = codebook[values["nearest"]].T.unsqueeze(0)
            residuals[name] = residuals[name] - quantized

    result = {
        name: {key: torch.stack(value, dim=1) for key, value in metrics.items()}
        for name, metrics in output.items()
    }
    result["paired"] = {
        "correction_stage_norm": torch.stack(correction_norm, dim=1),
        "correction_to_cfm_boundary": torch.stack(correction_to_boundary, dim=1),
    }
    return result


def trace_split_rvq(
    quantizer,
    tensors: dict[str, torch.Tensor],
    num_quantizers: int,
) -> dict[str, dict[str, torch.Tensor]]:
    semantic_count = int(quantizer.num_semantic_quantizers)
    if num_quantizers < semantic_count or num_quantizers > int(quantizer.max_num_quantizers):
        raise ValueError(
            f"num_quantizers={num_quantizers} outside "
            f"[{semantic_count}, {quantizer.max_num_quantizers}]"
        )
    pieces = [
        branch_trace(
            quantizer.semantic_residual_vector_quantizer,
            tensors,
            semantic_count,
        )
    ]
    acoustic_count = num_quantizers - semantic_count
    if acoustic_count:
        pieces.append(
            branch_trace(
                quantizer.acoustic_residual_vector_quantizer,
                tensors,
                acoustic_count,
            )
        )
    result = {}
    for family in pieces[0]:
        result[family] = {}
        for metric in pieces[0][family]:
            result[family][metric] = torch.cat(
                [piece[family][metric] for piece in pieces], dim=1
            )
    return result


def region_masks(length: int, boundary_frames: int, first_second_frames: int) -> dict[str, np.ndarray]:
    index = np.arange(length)
    return {
        "full": np.ones(length, dtype=bool),
        "boundary": index < min(boundary_frames, length),
        "non_boundary": index >= min(boundary_frames, length),
        "first_second": index < min(first_second_frames, length),
        "remaining_future": index >= min(first_second_frames, length),
    }


def finite_summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"mean": math.nan, "median": math.nan, "std": math.nan, "p90": math.nan}
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std()),
        "p90": float(np.quantile(values, 0.9)),
    }


def summarize_record(
    sample_id: str,
    seed: int,
    split: str,
    trace: dict[str, dict[str, torch.Tensor]],
    boundary_frames: int,
    first_second_frames: int,
) -> tuple[list[dict], list[dict]]:
    arrays = {
        family: {metric: value.detach().float().cpu().numpy() for metric, value in metrics.items()}
        for family, metrics in trace.items()
    }
    target_codes = arrays["target"]["codes"].astype(np.int64)
    cfm_codes = arrays["cfm_drift"]["codes"].astype(np.int64)
    tcfm_codes = arrays["tcfm"]["codes"].astype(np.int64)
    length, codebooks = target_codes.shape
    regions = region_masks(length, boundary_frames, first_second_frames)
    utterance_rows = []
    codebook_rows = []

    for region, mask in regions.items():
        if not mask.any():
            continue
        target_region = target_codes[mask]
        cfm_region = cfm_codes[mask]
        tcfm_region = tcfm_codes[mask]
        cfm_match = cfm_region == target_region
        tcfm_match = tcfm_region == target_region
        changed = tcfm_region != cfm_region
        cfm_count = cfm_match.sum(axis=1)
        tcfm_count = tcfm_match.sum(axis=1)
        row = {
            "sample_id": sample_id,
            "seed": seed,
            "split": split,
            "region": region,
            "frames": int(mask.sum()),
            "codebooks": codebooks,
            "cfm_q0_target_agreement": float(cfm_match[:, 0].mean()),
            "tcfm_q0_target_agreement": float(tcfm_match[:, 0].mean()),
            "q0_target_agreement_gain": float((tcfm_match[:, 0].astype(float) - cfm_match[:, 0]).mean()),
            "cfm_code_target_agreement": float(cfm_match.mean()),
            "tcfm_code_target_agreement": float(tcfm_match.mean()),
            "code_target_agreement_gain": float(tcfm_match.mean() - cfm_match.mean()),
            "cfm_full_tuple_target_agreement": float(cfm_match.all(axis=1).mean()),
            "tcfm_full_tuple_target_agreement": float(tcfm_match.all(axis=1).mean()),
            "cfm_target_hamming": float((~cfm_match).mean()),
            "tcfm_target_hamming": float((~tcfm_match).mean()),
            "target_hamming_gain": float((~cfm_match).mean() - (~tcfm_match).mean()),
            "frames_target_agreement_improved": float((tcfm_count > cfm_count).mean()),
            "frames_target_agreement_worsened": float((tcfm_count < cfm_count).mean()),
            "frames_target_agreement_identical": float((tcfm_count == cfm_count).mean()),
            "q0_flip_rate": float(changed[:, 0].mean()),
            "any_codebook_flip_rate": float(changed.any(axis=1).mean()),
            "full_tuple_change_rate": float(changed.any(axis=1).mean()),
            "mean_changed_codebooks": float(changed.sum(axis=1).mean()),
            "beneficial_flip_rate": float(((~cfm_match) & tcfm_match).mean()),
            "harmful_flip_rate": float((cfm_match & (~tcfm_match)).mean()),
        }
        for method in ("cfm_drift", "tcfm"):
            for metric in (
                "target_code_distance",
                "nearest_distance",
                "distance_margin",
                "normalized_margin",
                "target_cell_boundary",
                "current_boundary",
                "residual_norm",
            ):
                values = arrays[method][metric][mask]
                summary = finite_summary(values)
                row[f"{method}_{metric}_mean"] = summary["mean"]
                row[f"{method}_{metric}_median"] = summary["median"]
        row["target_code_distance_gain"] = (
            row["cfm_drift_target_code_distance_mean"]
            - row["tcfm_target_code_distance_mean"]
        )
        row["target_cell_boundary_gain"] = (
            row["tcfm_target_cell_boundary_mean"]
            - row["cfm_drift_target_cell_boundary_mean"]
        )
        row["current_cell_margin_gain"] = (
            row["tcfm_current_boundary_mean"]
            - row["cfm_drift_current_boundary_mean"]
        )
        row["beneficial_minus_harmful_flip_rate"] = (
            row["beneficial_flip_rate"] - row["harmful_flip_rate"]
        )
        for metric in ("correction_stage_norm", "correction_to_cfm_boundary"):
            summary = finite_summary(arrays["paired"][metric][mask])
            for statistic, value in summary.items():
                row[f"{metric}_{statistic}"] = value
        utterance_rows.append(row)

        for codebook in range(codebooks):
            codebook_rows.append(
                {
                    "sample_id": sample_id,
                    "seed": seed,
                    "split": split,
                    "region": region,
                    "codebook": codebook,
                    "frames": int(mask.sum()),
                    "cfm_target_agreement": float(cfm_match[:, codebook].mean()),
                    "tcfm_target_agreement": float(tcfm_match[:, codebook].mean()),
                    "target_agreement_gain": float(
                        tcfm_match[:, codebook].mean() - cfm_match[:, codebook].mean()
                    ),
                    "tcfm_vs_cfm_flip_rate": float(changed[:, codebook].mean()),
                    "beneficial_flip_rate": float(
                        ((~cfm_match[:, codebook]) & tcfm_match[:, codebook]).mean()
                    ),
                    "harmful_flip_rate": float(
                        (cfm_match[:, codebook] & (~tcfm_match[:, codebook])).mean()
                    ),
                    "cfm_target_code_distance": float(
                        arrays["cfm_drift"]["target_code_distance"][mask, codebook].mean()
                    ),
                    "tcfm_target_code_distance": float(
                        arrays["tcfm"]["target_code_distance"][mask, codebook].mean()
                    ),
                    "target_code_distance_gain": float(
                        arrays["cfm_drift"]["target_code_distance"][mask, codebook].mean()
                        - arrays["tcfm"]["target_code_distance"][mask, codebook].mean()
                    ),
                    "correction_to_cfm_boundary_median": float(
                        np.median(arrays["paired"]["correction_to_cfm_boundary"][mask, codebook])
                    ),
                }
            )
    return utterance_rows, codebook_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-quantizers", type=int, default=16)
    parser.add_argument("--boundary-frames", type=int, default=16)
    parser.add_argument("--first-second-frames", type=int, default=13)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mimi-cache", default="kyutai/mimi")
    args = parser.parse_args()

    if args.num_quantizers != 16:
        print("WARNING: primary matched-v2 decoding used 16 quantizers", file=sys.stderr)
    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    records = payload["records"]
    if args.limit is not None:
        records = records[: args.limit]
    seed = int(payload["meta"]["seed"])
    source_split = payload["meta"].get("source_meta", {}).get("split_name", "unknown")
    split = source_split.replace("test-", "")
    mean = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_mean.npy")).float()
    std = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_std.npy")).float()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MimiModel.from_pretrained(args.mimi_cache, local_files_only=True).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    frame_payload = []
    utterance_rows = []
    codebook_rows = []
    with torch.inference_mode():
        for index, record in enumerate(records):
            tensors = {}
            for name in ("target", "cfm_drift", "tcfm"):
                raw = record[name].float() * std + mean
                tensors[name] = raw.T.unsqueeze(0).to(device)
            trace = trace_split_rvq(model.quantizer, tensors, args.num_quantizers)
            per_utterance, per_codebook = summarize_record(
                record["sample_id"],
                seed,
                split,
                trace,
                args.boundary_frames,
                args.first_second_frames,
            )
            utterance_rows.extend(per_utterance)
            codebook_rows.extend(per_codebook)
            frame_payload.append(
                {
                    "sample_id": record["sample_id"],
                    "length": int(record["length"]),
                    **{
                        family: {metric: value.detach().cpu() for metric, value in metrics.items()}
                        for family, metrics in trace.items()
                    },
                }
            )
            if (index + 1) % 25 == 0 or index + 1 == len(records):
                print(f"quantized={index + 1}/{len(records)}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_utterance.csv", utterance_rows)
    write_csv(args.output_dir / "per_codebook.csv", codebook_rows)
    frame_output = args.output_dir / "per_frame.pt"
    temporary = frame_output.with_suffix(f".{os.getpid()}.tmp")
    torch.save(
        {
            "records": frame_payload,
            "meta": {
                "input": str(args.input.resolve()),
                "seed": seed,
                "split": split,
                "num_quantizers": args.num_quantizers,
                "boundary_frames": args.boundary_frames,
                "first_second_frames": args.first_second_frames,
                "distance_coordinate": "stage-specific 256-D split-RVQ residual",
                "correction_coordinate": "stage-specific projected residual",
            },
        },
        temporary,
    )
    os.replace(temporary, frame_output)
    metadata = {
        "input": str(args.input.resolve()),
        "seed": seed,
        "split": split,
        "utterances": len(records),
        "frames": sum(int(record["length"]) for record in records),
        "num_quantizers": args.num_quantizers,
        "primary_decode_matched": args.num_quantizers == 16,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True)
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
