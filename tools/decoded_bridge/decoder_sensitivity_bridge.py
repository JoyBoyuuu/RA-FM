#!/usr/bin/env python3
"""Staged decoder-sensitivity screening around matched CFM+drift endpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from transformers import MimiModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.decoded_bridge.dump_matched_endpoints import canonical_sample_id
from tools.latent_analysis.decoder_sensitivity import AudioFeatures, difference_l1, quantize_decode
from tools.latent_analysis.quantization_utils import code_flip_statistics

METRICS = (
    "logmel_l1",
    "mel_motion_l1",
    "mel_curvature_l1",
    "wavlm_distance",
    "wavlm_cosine_change",
    "f0_log_l1",
    "voiced_mismatch",
    "energy_l1",
    "any_codebook_flip",
    "q0_flip",
    "local_any_codebook_flip",
)


def normalize(value: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= eps:
        raise ValueError("cannot normalize a zero direction")
    return (value / norm).astype(np.float32)


def load_context(path: Path) -> dict[str, np.ndarray]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    output = {}
    for record in payload["records"]:
        if "prefix" not in record:
            raise KeyError(f"full prefix is absent from {path}")
        output[canonical_sample_id(record["utt_id"])] = record["prefix"].float().numpy()
    return output


def selected_ids(path: Path) -> set[str]:
    payload = json.loads(path.read_text())
    return {record["sample_id"] for record in payload["records"]}


def fixed_random_directions(count: int, dimension: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [normalize(rng.standard_normal(dimension)) for _ in range(count)]


def local_motion(target: np.ndarray, frame: int) -> np.ndarray:
    if frame == 0:
        return target[min(1, len(target) - 1)] - target[0]
    return target[frame] - target[frame - 1]


def local_curvature(target: np.ndarray, frame: int) -> np.ndarray:
    left = max(0, frame - 1)
    right = min(len(target) - 1, frame + 1)
    return target[right] - 2.0 * target[frame] + target[left]


def direction_set(
    target: np.ndarray,
    cfm: np.ndarray,
    tcfm: np.ndarray,
    base: np.ndarray | None,
    frame: int,
    pca_basis: np.ndarray,
    slow_indices: np.ndarray,
    fast_indices: np.ndarray,
    random_directions: list[np.ndarray],
    seed: int,
) -> list[dict]:
    directions = []
    for family, indices in (
        ("top_pca", (0, 15)),
        ("middle_pca", (240, 271)),
        ("low_pca", (496, 511)),
    ):
        for direction_index, pc in enumerate(indices):
            directions.append(
                {"family": family, "index": direction_index, "pc": pc, "value": normalize(pca_basis[:, pc])}
            )
    for index, value in enumerate(random_directions):
        directions.append({"family": "random", "index": index, "pc": None, "value": value})

    rng = np.random.default_rng(seed)
    for family, indices in (("slow", slow_indices), ("fast", fast_indices)):
        coefficients = rng.standard_normal(len(indices))
        value = pca_basis[:, indices] @ coefficients
        directions.append({"family": family, "index": 0, "pc": None, "value": normalize(value)})

    candidates = {
        "motion": local_motion(target, frame),
        "curvature": local_curvature(target, frame),
        "tcfm_correction": tcfm[frame] - cfm[frame],
    }
    if base is not None:
        candidates["cfm_adaptation"] = cfm[frame] - base[frame]
    for family, value in candidates.items():
        if float(np.linalg.norm(value)) > 1e-10:
            directions.append({"family": family, "index": 0, "pc": None, "value": normalize(value)})
    return directions


def perturbation_weights(frame: int, length: int, pattern: str) -> list[tuple[int, float]]:
    if pattern == "single_frame":
        return [(frame, 1.0)]
    if pattern == "three_frame":
        if frame == 0:
            positions = np.arange(0, min(3, length))
        else:
            positions = np.arange(max(0, frame - 1), min(length, frame + 2))
        return [(int(position), 1.0) for position in positions]
    if pattern != "smooth_five":
        raise ValueError(f"unsupported perturbation pattern: {pattern}")
    sigma = 1.25
    if frame == 0:
        positions = np.arange(0, min(5, length))
        weights = np.exp(-0.5 * np.square(positions / sigma))
    else:
        positions = np.arange(max(0, frame - 2), min(length, frame + 3))
        weights = np.exp(-0.5 * np.square((positions - frame) / sigma))
    weights = weights / weights.max()
    return [(int(position), float(weight)) for position, weight in zip(positions, weights)]


def smooth_weights(frame: int, length: int) -> list[tuple[int, float]]:
    """Backward-compatible name for the primary smooth-five pattern."""
    return perturbation_weights(frame, length, "smooth_five")


def perturb(
    future: np.ndarray,
    frame: int,
    magnitude: float,
    direction: np.ndarray,
    pattern: str = "smooth_five",
) -> tuple[np.ndarray, list[int]]:
    output = future.copy()
    locations = perturbation_weights(frame, len(future), pattern)
    for position, weight in locations:
        output[position] += magnitude * weight * direction
    return output, [position for position, _ in locations]


def wavlm_embedding(model, waveform: torch.Tensor, source_sr: int, target_sr: int, device: torch.device) -> torch.Tensor:
    audio = waveform.float().cpu().reshape(1, -1)
    if source_sr != target_sr:
        audio = torchaudio.functional.resample(audio, source_sr, target_sr)
    features, _ = model.extract_features(audio.to(device))
    return features[-1].mean(dim=1).squeeze(0).float()


def pitch_features(waveform: torch.Tensor, sample_rate: int) -> tuple[torch.Tensor, torch.Tensor]:
    pitch = torchaudio.functional.detect_pitch_frequency(
        waveform.float().cpu(), sample_rate, frame_time=0.02, win_length=15
    ).squeeze(0)
    frame_length = max(1, int(round(0.04 * sample_rate)))
    hop = max(1, int(round(0.02 * sample_rate)))
    audio = waveform.float().cpu().reshape(-1)
    if audio.numel() < frame_length:
        audio = F.pad(audio, (0, frame_length - audio.numel()))
    energy = audio.unfold(0, frame_length, hop).square().mean(dim=-1).sqrt()
    length = min(len(pitch), len(energy))
    pitch, energy = pitch[:length], energy[:length]
    threshold = max(float(torch.quantile(energy, 0.2).item()) * 1.5, 1e-4)
    voiced = (pitch > 1.0) & (energy > threshold)
    return pitch, voiced


def audio_metrics(
    baseline_wave: torch.Tensor,
    current_wave: torch.Tensor,
    baseline_codes: torch.Tensor,
    current_codes: torch.Tensor,
    local_frames: list[int],
    prefix_frames: int,
    frame_rate: float,
    features: AudioFeatures,
    wavlm,
    wavlm_sr: int,
    sample_rate: int,
    device: torch.device,
    baseline_embedding: torch.Tensor,
) -> dict[str, float]:
    prefix_samples = int(round(prefix_frames / frame_rate * sample_rate))
    baseline_future = baseline_wave[..., prefix_samples:]
    current_future = current_wave[..., prefix_samples:]
    length = min(baseline_future.shape[-1], current_future.shape[-1])
    baseline_future, current_future = baseline_future[..., :length], current_future[..., :length]
    baseline_mel = features.log_mel(baseline_future.squeeze(0))
    current_mel = features.log_mel(current_future.squeeze(0))
    baseline_energy = features.energy(baseline_future.squeeze(0))
    current_energy = features.energy(current_future.squeeze(0))
    current_embedding = wavlm_embedding(wavlm, current_future, sample_rate, wavlm_sr, device)
    pitch_a, voiced_a = pitch_features(baseline_future, sample_rate)
    pitch_b, voiced_b = pitch_features(current_future, sample_rate)
    pitch_length = min(len(pitch_a), len(pitch_b))
    pitch_a, pitch_b = pitch_a[:pitch_length], pitch_b[:pitch_length]
    voiced_a, voiced_b = voiced_a[:pitch_length], voiced_b[:pitch_length]
    both = voiced_a & voiced_b
    f0_log_l1 = (
        float((pitch_a[both].log() - pitch_b[both].log()).abs().mean().item())
        if both.any()
        else math.nan
    )
    flips = code_flip_statistics(baseline_codes, current_codes)
    code_locations = torch.tensor(
        [prefix_frames + frame for frame in local_frames],
        dtype=torch.long,
        device=baseline_codes.device,
    )
    local_changed = baseline_codes[:, :, code_locations].ne(current_codes[:, :, code_locations])
    return {
        "logmel_l1": difference_l1(current_mel, baseline_mel, 0),
        "mel_motion_l1": difference_l1(current_mel, baseline_mel, 1),
        "mel_curvature_l1": difference_l1(current_mel, baseline_mel, 2),
        "wavlm_distance": float(torch.linalg.vector_norm(current_embedding - baseline_embedding).item()),
        "wavlm_cosine_change": float(
            (1.0 - F.cosine_similarity(current_embedding[None], baseline_embedding[None])).item()
        ),
        "f0_log_l1": f0_log_l1,
        "voiced_mismatch": float(voiced_a.ne(voiced_b).float().mean().item()) if pitch_length else math.nan,
        "energy_l1": difference_l1(current_energy, baseline_energy, 0),
        "q0_flip": float(flips["q0_flip"].item()),
        "any_codebook_flip": float(flips["any_flip"].item()),
        "local_any_codebook_flip": float(local_changed.any(dim=1).float().mean().item()),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summaries(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped = []
    keys = sorted(
        {(row["direction_family"], row["position"], row["alpha"]) for row in rows}
    )
    for family, position, alpha in keys:
        subset = [
            row
            for row in rows
            if row["direction_family"] == family
            and row["position"] == position
            and row["alpha"] == alpha
        ]
        for metric in METRICS:
            values = np.asarray([float(row[metric]) for row in subset], dtype=np.float64)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            grouped.append(
                {
                    "direction_family": family,
                    "position": position,
                    "alpha": alpha,
                    "metric": metric,
                    "n": len(values),
                    "mean": float(values.mean()),
                    "median": float(np.median(values)),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "p90": float(np.quantile(values, 0.9)),
                }
            )

    percentiles = []
    for sample_id in sorted({row["sample_id"] for row in rows}):
        for position in ("boundary", "mid_future"):
            subset = [row for row in rows if row["sample_id"] == sample_id and row["position"] == position]
            for metric in METRICS:
                correction = [
                    float(row[f"{metric}_sensitivity"])
                    for row in subset
                    if row["direction_family"] == "tcfm_correction" and math.isfinite(float(row[f"{metric}_sensitivity"]))
                ]
                random = [
                    float(row[f"{metric}_sensitivity"])
                    for row in subset
                    if row["direction_family"] == "random" and math.isfinite(float(row[f"{metric}_sensitivity"]))
                ]
                if correction and random:
                    value = float(np.mean(correction))
                    percentiles.append(
                        {
                            "sample_id": sample_id,
                            "position": position,
                            "metric": metric,
                            "tcfm_correction_sensitivity": value,
                            "random_mean": float(np.mean(random)),
                            "random_median": float(np.median(random)),
                            "random_percentile": float(np.mean(np.asarray(random) <= value)),
                            "random_directions": len(random),
                        }
                    )
    return grouped, percentiles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--subspaces", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-quantizers", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--alphas", type=float, nargs="+")
    parser.add_argument(
        "--patterns",
        nargs="+",
        choices=("single_frame", "three_frame", "smooth_five"),
        default=("smooth_five",),
    )
    parser.add_argument("--random-directions", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    alpha_values = args.alphas if args.alphas is not None else [-args.alpha, args.alpha]
    if not alpha_values or any(value == 0 for value in alpha_values):
        raise ValueError("perturbation alphas must be nonzero")

    if args.num_quantizers != 16:
        raise ValueError("primary matched-v2 sensitivity must use 16 codebooks")
    payload = torch.load(args.endpoints, map_location="cpu", weights_only=False)
    ids = selected_ids(args.selection)
    records = [record for record in payload["records"] if record["sample_id"] in ids]
    if len(records) != len(ids):
        missing = sorted(ids - {record["sample_id"] for record in records})
        raise RuntimeError(f"selection alignment failed; missing {len(missing)} IDs: {missing[:3]}")
    if args.limit is not None:
        records = records[: args.limit]
    contexts = load_context(args.context)
    pca = np.load(args.pca)
    pca_basis = pca["eigenvectors"].astype(np.float32)
    subspaces = np.load(args.subspaces)
    slow_indices = subspaces["spectral_slow"]
    fast_indices = subspaces["spectral_fast"]
    random_directions = fixed_random_directions(args.random_directions, 512, args.seed)
    mean = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_mean.npy")).float().numpy()
    std = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_std.npy")).float().numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mimi = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    for parameter in mimi.parameters():
        parameter.requires_grad = False
    wavlm_bundle = torchaudio.pipelines.WAVLM_BASE
    wavlm = wavlm_bundle.get_model().to(device).eval()
    for parameter in wavlm.parameters():
        parameter.requires_grad = False
    features = AudioFeatures(mimi.config.sampling_rate, device)
    rows = []

    with torch.inference_mode():
        for record_index, record in enumerate(records):
            sample_id = record["sample_id"]
            prefix = contexts[sample_id] * std + mean
            target = record["target"].float().numpy() * std + mean
            cfm = record["cfm_drift"].float().numpy() * std + mean
            tcfm = record["tcfm"].float().numpy() * std + mean
            base = record["base"].float().numpy() * std + mean if "base" in record else None
            natural_scale = float(np.median(np.linalg.norm(np.diff(target, axis=0), axis=1)))
            base_sequence = np.concatenate([prefix, cfm], axis=0).astype(np.float32)
            base_tensor = torch.from_numpy(base_sequence).unsqueeze(0).to(device)
            baseline_wave, baseline_codes = quantize_decode(mimi, base_tensor, args.num_quantizers)
            baseline_future_samples = int(round(len(prefix) / mimi.config.frame_rate * mimi.config.sampling_rate))
            baseline_embedding = wavlm_embedding(
                wavlm,
                baseline_wave[0, baseline_future_samples:],
                mimi.config.sampling_rate,
                wavlm_bundle.sample_rate,
                device,
            )
            positions = {"boundary": 0, "mid_future": len(cfm) // 2}
            sample_seed = args.seed + int(hashlib.sha256(sample_id.encode()).hexdigest()[:8], 16)
            for position_name, frame in positions.items():
                directions = direction_set(
                    target,
                    cfm,
                    tcfm,
                    base,
                    frame,
                    pca_basis,
                    slow_indices,
                    fast_indices,
                    random_directions,
                    sample_seed + frame,
                )
                for direction in directions:
                    for pattern in args.patterns:
                        for alpha in alpha_values:
                            magnitude = alpha * natural_scale
                            changed_future, local_frames = perturb(
                                cfm, frame, magnitude, direction["value"], pattern=pattern
                            )
                            sequence = np.concatenate([prefix, changed_future], axis=0).astype(np.float32)
                            tensor = torch.from_numpy(sequence).unsqueeze(0).to(device)
                            waveform, codes = quantize_decode(mimi, tensor, args.num_quantizers)
                            metrics = audio_metrics(
                                baseline_wave[0],
                                waveform[0],
                                baseline_codes,
                                codes,
                                local_frames,
                                len(prefix),
                                float(mimi.config.frame_rate),
                                features,
                                wavlm,
                                wavlm_bundle.sample_rate,
                                int(mimi.config.sampling_rate),
                                device,
                                baseline_embedding,
                            )
                            denominator = max(abs(magnitude), 1e-12)
                            rows.append(
                                {
                                    "sample_id": sample_id,
                                    "split": payload["meta"]["source_meta"]["split_name"],
                                    "seed": payload["meta"]["seed"],
                                    "position": position_name,
                                    "future_frame": frame,
                                    "pattern": pattern,
                                    "direction_family": direction["family"],
                                    "direction_index": direction["index"],
                                    "pc_index": direction["pc"],
                                    "alpha": alpha,
                                    "natural_motion_scale": natural_scale,
                                    "delta_l2": abs(magnitude),
                                    **metrics,
                                    **{f"{metric}_sensitivity": metrics[metric] / denominator for metric in METRICS},
                                }
                            )
            print(f"sensitivity={record_index + 1}/{len(records)} {sample_id}", flush=True)

    grouped, percentiles = summaries(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_perturbation.csv", rows)
    write_csv(args.output_dir / "direction_summary.csv", grouped)
    write_csv(args.output_dir / "tcfm_random_percentiles.csv", percentiles)
    metadata = {
        "endpoints": str(args.endpoints.resolve()),
        "context": str(args.context.resolve()),
        "selection": str(args.selection.resolve()),
        "utterances": len(records),
        "perturbations": len(rows),
        "num_quantizers": args.num_quantizers,
        "alphas": alpha_values,
        "patterns": list(args.patterns),
        "coordinates": "raw pre-RVQ Mimi, unit-L2 directions",
        "decode_context": "full 3-second prefix plus 5-second future",
        "wavlm": "torchaudio WAVLM_BASE",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
