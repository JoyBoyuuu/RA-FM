#!/usr/bin/env python3
"""Decoded speech-time trajectory diagnostics for TCFM experiments.

This evaluator works from already-decoded wav files. It does not load
Flow-SLM, checkpoints, ASR, WavLM, or speaker models.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF


METRIC_DIRECTIONS = {
    "mel_l1": "down",
    "mel_motion_l1": "down",
    "mel_curv_l1": "down",
    "boundary_mel_l1": "down",
    "boundary_mel_motion_l1": "down",
    "boundary_mel_curv_l1": "down",
    "logf0_rmse": "down",
    "logf0_corr": "up",
    "logf0_delta_l1": "down",
    "vuv_error": "down",
    "boundary_logf0_delta_l1": "down",
    "energy_rmse": "down",
    "energy_corr": "up",
    "energy_delta_l1": "down",
    "energy_curv_l1": "down",
    "boundary_energy_delta_l1": "down",
    "speaker_similarity": "up",
    "wavlm_fsd": "down",
    "wer": "down",
    "cer": "down",
}


METHOD_LABELS = {
    "base_flow_slm": "Base Flow-SLM",
    "lora_only_best": "CFM-LoRA",
    "transition_boundary_C1": "TCFM",
}


def fval(value, default=None):
    if value in (None, "", "None", "nan"):
        return default
    try:
        out = float(value)
    except Exception:
        return default
    return default if math.isnan(out) else out


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_sample_id(sample_id: str) -> tuple[str, str, str, str]:
    parts = sample_id.split("_")
    if len(parts) < 4:
        raise ValueError(f"Cannot parse sample_id={sample_id}")
    split = parts[0]
    speaker = parts[1]
    chapter = parts[2]
    utterance = parts[3]
    return split, speaker, chapter, utterance


def reference_path(sample_id: str, libri_root: Path) -> Path:
    split, speaker, chapter, utterance = parse_sample_id(sample_id)
    return libri_root / split / speaker / chapter / f"{utterance}.flac"


def resolve_wav_path(row: dict, method_dir: Path) -> Path:
    raw = row.get("wav_path") or ""
    path = Path(raw)
    if path.is_file():
        return path
    fallback = method_dir / "wavs" / f"{row['sample_id']}.wav"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"Cannot find wav for {row['sample_id']} in {method_dir}")


def load_audio(path: Path, target_sr: int) -> torch.Tensor:
    wav, sr = torchaudio.load(str(path))
    wav = wav.float()
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0).contiguous()


def crop_audio(wav: torch.Tensor, sr: int, start_s: float, end_s: float | None) -> torch.Tensor:
    start = max(0, int(round(start_s * sr)))
    end = wav.numel() if end_s is None else min(wav.numel(), int(round(end_s * sr)))
    if end <= start:
        return wav.new_zeros(1)
    return wav[start:end]


def match_len(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = min(a.shape[0], b.shape[0])
    if n <= 0:
        return a[:0], b[:0]
    return a[:n], b[:n]


def safe_mean(x: torch.Tensor) -> float:
    if x.numel() == 0:
        return float("nan")
    return float(x.float().mean().item())


def corr_np(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return float("nan")
    aa = a[mask]
    bb = b[mask]
    if float(np.std(aa)) < 1e-8 or float(np.std(bb)) < 1e-8:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


class FeatureComputer:
    def __init__(self, sr: int, n_mels: int, n_fft: int, hop_length: int, win_length: int):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=20.0,
            f_max=sr / 2,
            power=2.0,
            normalized=False,
        )

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        min_len = max(self.win_length, self.n_fft)
        if wav.numel() < min_len:
            wav = torch.nn.functional.pad(wav, (0, min_len - wav.numel()))
        mel = self.mel(wav.unsqueeze(0)).squeeze(0).transpose(0, 1)
        return torch.log(mel.clamp_min(1e-6))

    def log_energy(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.numel() < self.win_length:
            wav = torch.nn.functional.pad(wav, (0, self.win_length - wav.numel()))
        frames = wav.unfold(0, self.win_length, self.hop_length)
        rms = torch.sqrt((frames.float() ** 2).mean(dim=-1).clamp_min(1e-12))
        return torch.log(rms.clamp_min(1e-6))

    def pitch(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.numel() < int(0.2 * self.sr):
            return torch.empty(0)
        try:
            f0 = AF.detect_pitch_frequency(
                wav.unsqueeze(0),
                self.sr,
                frame_time=float(self.hop_length) / float(self.sr),
                win_length=max(3, int(round(0.03 * self.sr / self.hop_length))),
                freq_low=50,
                freq_high=500,
            ).squeeze(0)
        except Exception:
            return torch.empty(0)
        return f0.float()


def diff_l1(a: torch.Tensor, b: torch.Tensor, order: int) -> float:
    a, b = match_len(a, b)
    if order == 0:
        pass
    elif order == 1:
        if a.shape[0] < 2:
            return float("nan")
        a = a[1:] - a[:-1]
        b = b[1:] - b[:-1]
    elif order == 2:
        if a.shape[0] < 3:
            return float("nan")
        a = a[2:] - 2 * a[1:-1] + a[:-2]
        b = b[2:] - 2 * b[1:-1] + b[:-2]
    else:
        raise ValueError(order)
    return safe_mean((a - b).abs().sum(dim=-1) if a.ndim == 2 else (a - b).abs())


def window_metric(
    gen_feat: torch.Tensor,
    ref_feat: torch.Tensor,
    hop_length: int,
    sr: int,
    start_s: float,
    end_s: float,
    order: int,
) -> float:
    gen_feat, ref_feat = match_len(gen_feat, ref_feat)
    if gen_feat.shape[0] == 0:
        return float("nan")
    frame_times = np.arange(gen_feat.shape[0]) * float(hop_length) / float(sr)
    keep = (frame_times >= start_s) & (frame_times <= end_s)
    idx = np.nonzero(keep)[0]
    if idx.size == 0:
        return float("nan")
    lo = max(0, int(idx[0]) - 2)
    hi = min(gen_feat.shape[0], int(idx[-1]) + 3)
    return diff_l1(gen_feat[lo:hi], ref_feat[lo:hi], order=order)


def f0_metrics(gen_f0: torch.Tensor, ref_f0: torch.Tensor) -> dict:
    gen_f0, ref_f0 = match_len(gen_f0, ref_f0)
    if gen_f0.numel() == 0:
        return {
            "logf0_rmse": float("nan"),
            "logf0_corr": float("nan"),
            "logf0_delta_l1": float("nan"),
            "vuv_error": float("nan"),
        }
    gen_v = gen_f0 > 1.0
    ref_v = ref_f0 > 1.0
    both = gen_v & ref_v
    vuv_error = safe_mean((gen_v != ref_v).float())
    if int(both.sum().item()) < 3:
        return {
            "logf0_rmse": float("nan"),
            "logf0_corr": float("nan"),
            "logf0_delta_l1": float("nan"),
            "vuv_error": vuv_error,
        }
    gen_log = torch.log(gen_f0[both].clamp_min(1.0))
    ref_log = torch.log(ref_f0[both].clamp_min(1.0))
    rmse = float(torch.sqrt(((gen_log - ref_log) ** 2).mean()).item())
    corr = corr_np(gen_log.cpu().numpy(), ref_log.cpu().numpy())
    if gen_log.numel() >= 2:
        delta_l1 = safe_mean(((gen_log[1:] - gen_log[:-1]) - (ref_log[1:] - ref_log[:-1])).abs())
    else:
        delta_l1 = float("nan")
    return {
        "logf0_rmse": rmse,
        "logf0_corr": corr,
        "logf0_delta_l1": delta_l1,
        "vuv_error": vuv_error,
    }


def sequence_rmse_corr(gen: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    gen, ref = match_len(gen, ref)
    if gen.numel() == 0:
        return float("nan"), float("nan")
    rmse = float(torch.sqrt(((gen - ref) ** 2).mean()).item())
    corr = corr_np(gen.cpu().numpy(), ref.cpu().numpy())
    return rmse, corr


def evaluate_pair(
    row: dict,
    method_dir: Path,
    libri_root: Path,
    features: FeatureComputer,
    prefix_s: float,
    boundary_window_s: float,
    segment_edges: list[float],
) -> dict:
    sample_id = row["sample_id"]
    gen_path = resolve_wav_path(row, method_dir)
    ref_path = reference_path(sample_id, libri_root)
    gen_full = load_audio(gen_path, features.sr)
    ref_full = load_audio(ref_path, features.sr)

    cont_s = fval(row.get("continuation_duration_sec"), 5.0) or 5.0
    end_s = prefix_s + cont_s
    gen_cont = crop_audio(gen_full, features.sr, prefix_s, end_s)
    ref_cont = crop_audio(ref_full, features.sr, prefix_s, end_s)
    n = min(gen_cont.numel(), ref_cont.numel())
    gen_cont = gen_cont[:n]
    ref_cont = ref_cont[:n]

    gen_mel = features.log_mel(gen_cont)
    ref_mel = features.log_mel(ref_cont)
    gen_full_mel = features.log_mel(crop_audio(gen_full, features.sr, 0.0, end_s))
    ref_full_mel = features.log_mel(crop_audio(ref_full, features.sr, 0.0, end_s))

    gen_energy = features.log_energy(gen_cont)
    ref_energy = features.log_energy(ref_cont)
    gen_full_energy = features.log_energy(crop_audio(gen_full, features.sr, 0.0, end_s))
    ref_full_energy = features.log_energy(crop_audio(ref_full, features.sr, 0.0, end_s))
    energy_rmse, energy_corr = sequence_rmse_corr(gen_energy, ref_energy)

    gen_f0 = features.pitch(gen_cont)
    ref_f0 = features.pitch(ref_cont)
    f0 = f0_metrics(gen_f0, ref_f0)

    out = {
        "sample_id": sample_id,
        "prompt_id": row.get("prompt_id", ""),
        "method": method_dir.name,
        "method_label": METHOD_LABELS.get(method_dir.name, method_dir.name),
        "split": sample_id.split("_", 1)[0],
        "wav_path": str(gen_path),
        "reference_path": str(ref_path),
        "duration_sec": fval(row.get("duration_sec")),
        "continuation_duration_sec": cont_s,
        "wer": fval(row.get("wer")),
        "cer": fval(row.get("cer")),
        "wavlm_fsd": fval(row.get("wavlm_fsd")),
        "speaker_similarity": fval(row.get("speaker_similarity")),
        "boundary_mfcc_jump": fval(row.get("boundary_mfcc_jump")),
        "boundary_f0_jump": fval(row.get("boundary_f0_jump")),
        "energy_jump": fval(row.get("energy_jump")),
        "mel_l1": diff_l1(gen_mel, ref_mel, order=0) if False else safe_mean((match_len(gen_mel, ref_mel)[0] - match_len(gen_mel, ref_mel)[1]).abs().sum(dim=-1)),
        "mel_motion_l1": diff_l1(gen_mel, ref_mel, order=1),
        "mel_curv_l1": diff_l1(gen_mel, ref_mel, order=2),
        "boundary_mel_l1": window_metric(gen_full_mel, ref_full_mel, features.hop_length, features.sr, prefix_s - boundary_window_s, prefix_s + boundary_window_s, order=0),
        "boundary_mel_motion_l1": window_metric(gen_full_mel, ref_full_mel, features.hop_length, features.sr, prefix_s - boundary_window_s, prefix_s + boundary_window_s, order=1),
        "boundary_mel_curv_l1": window_metric(gen_full_mel, ref_full_mel, features.hop_length, features.sr, prefix_s - boundary_window_s, prefix_s + boundary_window_s, order=2),
        "energy_rmse": energy_rmse,
        "energy_corr": energy_corr,
        "energy_delta_l1": diff_l1(gen_energy, ref_energy, order=1),
        "energy_curv_l1": diff_l1(gen_energy, ref_energy, order=2),
        "boundary_energy_delta_l1": window_metric(gen_full_energy, ref_full_energy, features.hop_length, features.sr, prefix_s - boundary_window_s, prefix_s + boundary_window_s, order=1),
    }
    out.update(f0)

    gen_full_f0 = features.pitch(crop_audio(gen_full, features.sr, 0.0, end_s))
    ref_full_f0 = features.pitch(crop_audio(ref_full, features.sr, 0.0, end_s))
    out["boundary_logf0_delta_l1"] = window_metric(
        torch.log(gen_full_f0.clamp_min(1.0)),
        torch.log(ref_full_f0.clamp_min(1.0)),
        features.hop_length,
        features.sr,
        prefix_s - boundary_window_s,
        prefix_s + boundary_window_s,
        order=1,
    )

    for lo, hi in zip(segment_edges[:-1], segment_edges[1:]):
        label = f"{lo:g}_{hi:g}s".replace(".", "p")
        gs = crop_audio(gen_cont, features.sr, lo, hi)
        rs = crop_audio(ref_cont, features.sr, lo, hi)
        if min(gs.numel(), rs.numel()) < features.win_length:
            continue
        gm = features.log_mel(gs)
        rm = features.log_mel(rs)
        ge = features.log_energy(gs)
        re = features.log_energy(rs)
        out[f"seg_{label}_mel_motion_l1"] = diff_l1(gm, rm, order=1)
        out[f"seg_{label}_mel_curv_l1"] = diff_l1(gm, rm, order=2)
        out[f"seg_{label}_energy_delta_l1"] = diff_l1(ge, re, order=1)
    return out


def metric_values(rows: list[dict], key: str) -> list[float]:
    vals = []
    for row in rows:
        value = fval(row.get(key))
        if value is not None:
            vals.append(value)
    return vals


def summarize(rows: list[dict], metric_keys: list[str]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["method"])].append(row)
    out = []
    for (split, method), group in sorted(grouped.items()):
        item = {"split": split, "method": method, "method_label": METHOD_LABELS.get(method, method), "n": len(group)}
        for key in metric_keys:
            vals = metric_values(group, key)
            if vals:
                item[f"{key}_mean"] = float(np.mean(vals))
                item[f"{key}_std"] = float(np.std(vals))
                item[f"{key}_median"] = float(np.median(vals))
        out.append(item)
    return out


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0])
    samples = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def paired_stats(rows: list[dict], metric_keys: list[str], baseline: str, n_boot: int, seed: int) -> list[dict]:
    by_key = {}
    for row in rows:
        by_key[(row["split"], row["method"], row["sample_id"])] = row
    splits = sorted({row["split"] for row in rows})
    methods = sorted({row["method"] for row in rows if row["method"] != baseline})
    rng = np.random.default_rng(seed)
    out = []
    for split in splits:
        base_ids = {sid for (sp, method, sid) in by_key if sp == split and method == baseline}
        for method in methods:
            ids = sorted(base_ids & {sid for (sp, m, sid) in by_key if sp == split and m == method})
            for metric in metric_keys:
                direction = METRIC_DIRECTIONS.get(metric, "down")
                diffs = []
                wins = 0
                ties = 0
                for sid in ids:
                    b = fval(by_key[(split, baseline, sid)].get(metric))
                    m = fval(by_key[(split, method, sid)].get(metric))
                    if b is None or m is None:
                        continue
                    diff = m - b
                    diffs.append(diff)
                    if abs(diff) < 1e-12:
                        ties += 1
                    elif (direction == "down" and diff < 0) or (direction == "up" and diff > 0):
                        wins += 1
                arr = np.asarray(diffs, dtype=np.float64)
                if arr.size == 0:
                    continue
                ci_lo, ci_hi = bootstrap_ci(arr, rng, n_boot)
                out.append(
                    {
                        "split": split,
                        "method": method,
                        "baseline": baseline,
                        "metric": metric,
                        "direction": direction,
                        "n_pairs": int(arr.size),
                        "mean_delta": float(np.mean(arr)),
                        "median_delta": float(np.median(arr)),
                        "ci95_low": ci_lo,
                        "ci95_high": ci_hi,
                        "win_rate": float(wins / arr.size),
                        "tie_rate": float(ties / arr.size),
                    }
                )
    return out


def write_markdown(path: Path, summary_rows: list[dict], paired_rows: list[dict], metric_keys: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    main_metrics = [
        "mel_motion_l1",
        "mel_curv_l1",
        "boundary_mel_motion_l1",
        "boundary_mel_curv_l1",
        "logf0_delta_l1",
        "energy_delta_l1",
        "wavlm_fsd",
        "speaker_similarity",
        "wer",
        "cer",
    ]
    with path.open("w") as f:
        f.write("# Decoded Speech-Time Trajectory Diagnostics\n\n")
        f.write("This analysis reuses already decoded audio. It does not rerun Flow-SLM inference.\n\n")
        f.write("## Mean Metrics\n\n")
        cols = ["split", "method_label", "n"] + [f"{m}_mean" for m in main_metrics]
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for row in summary_rows:
            vals = []
            for col in cols:
                value = row.get(col, "")
                vals.append(f"{value:.6f}" if isinstance(value, float) else str(value))
            f.write("| " + " | ".join(vals) + " |\n")
        f.write("\n## Paired Delta vs Base Flow-SLM\n\n")
        show = [r for r in paired_rows if r["baseline"] == "base_flow_slm" and r["metric"] in main_metrics]
        cols = ["split", "method", "metric", "direction", "n_pairs", "mean_delta", "ci95_low", "ci95_high", "win_rate"]
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for row in show:
            vals = []
            for col in cols:
                value = row.get(col, "")
                vals.append(f"{value:.6f}" if isinstance(value, float) else str(value))
            f.write("| " + " | ".join(vals) + " |\n")
        f.write("\n## Interpretation Guide\n\n")
        f.write("- Mel-motion and mel-curvature directly test whether decoded spectral evolution follows the reference trajectory.\n")
        f.write("- Boundary-local mel metrics test the prompt-continuation region instead of assuming the boundary should simply be flat.\n")
        f.write("- F0 and energy trajectory metrics provide interpretable prosody-side evidence.\n")
        f.write("- Paired deltas use the same sample IDs. Negative deltas are better for `down` metrics; positive deltas are better for `up` metrics.\n")


def plot_metric_bars(out_dir: Path, summary_rows: list[dict], metrics: list[str]) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for metric in metrics:
        splits = sorted({row["split"] for row in summary_rows})
        methods = ["base_flow_slm", "lora_only_best", "transition_boundary_C1"]
        x = np.arange(len(splits))
        width = 0.24
        fig, ax = plt.subplots(figsize=(8, 4.6))
        for j, method in enumerate(methods):
            vals = []
            for split in splits:
                row = next((r for r in summary_rows if r["split"] == split and r["method"] == method), None)
                vals.append(row.get(f"{metric}_mean", np.nan) if row else np.nan)
            ax.bar(x + (j - 1) * width, vals, width, label=METHOD_LABELS.get(method, method))
        ax.set_xticks(x)
        ax.set_xticklabels(splits)
        ax.set_ylabel(metric)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        ax.set_title(metric.replace("_", " "))
        fig.tight_layout()
        fig.savefig(fig_dir / f"{metric}.png", dpi=180)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", default=["base_flow_slm", "lora_only_best", "transition_boundary_C1"])
    parser.add_argument("--libri-root", type=Path, default=Path("__RAFM_WORK__/cache/torchaudio/LibriSpeech"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_audio_trajectory_20260722"))
    parser.add_argument("--prefix-sec", type=float, default=3.0)
    parser.add_argument("--boundary-window-sec", type=float, default=0.4)
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--n-mels", type=int, default=80)
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--hop-ms", type=float, default=10.0)
    parser.add_argument("--win-ms", type=float, default=25.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    features = FeatureComputer(
        sr=args.sr,
        n_mels=args.n_mels,
        n_fft=args.n_fft,
        hop_length=max(1, int(round(args.sr * args.hop_ms / 1000.0))),
        win_length=max(1, int(round(args.sr * args.win_ms / 1000.0))),
    )

    segment_edges = [0.0, 1.0, 2.0, 3.0, 5.0]
    rows = []
    errors = []
    for method in args.methods:
        method_dir = args.root / method
        csv_path = method_dir / "per_sample_metrics.csv"
        method_rows = read_csv(csv_path)
        if args.limit > 0:
            method_rows = method_rows[: args.limit]
        for idx, row in enumerate(method_rows):
            try:
                rows.append(
                    evaluate_pair(
                        row=row,
                        method_dir=method_dir,
                        libri_root=args.libri_root,
                        features=features,
                        prefix_s=args.prefix_sec,
                        boundary_window_s=args.boundary_window_sec,
                        segment_edges=segment_edges,
                    )
                )
            except Exception as exc:
                errors.append({"method": method, "sample_id": row.get("sample_id", ""), "error": repr(exc)})
            if (idx + 1) % 25 == 0:
                print(f"{method}: {idx + 1}/{len(method_rows)}", flush=True)

    metric_keys = sorted({key for row in rows for key in row if key not in {"sample_id", "prompt_id", "method", "method_label", "split", "wav_path", "reference_path"}})
    summary_rows = summarize(rows, metric_keys)
    paired_base = paired_stats(rows, metric_keys, baseline="base_flow_slm", n_boot=args.n_bootstrap, seed=args.seed)
    paired_lora = paired_stats(rows, metric_keys, baseline="lora_only_best", n_boot=args.n_bootstrap, seed=args.seed + 1)
    paired_rows = paired_base + paired_lora

    write_csv(args.out_dir / "per_sample_audio_trajectory_metrics.csv", rows)
    write_csv(args.out_dir / "summary_audio_trajectory_metrics.csv", summary_rows)
    write_csv(args.out_dir / "paired_audio_trajectory_stats.csv", paired_rows)
    write_csv(args.out_dir / "errors.csv", errors)
    write_markdown(args.out_dir / "README.md", summary_rows, paired_rows, metric_keys)
    plot_metric_bars(
        args.out_dir,
        summary_rows,
        [
            "mel_motion_l1",
            "mel_curv_l1",
            "boundary_mel_motion_l1",
            "boundary_mel_curv_l1",
            "logf0_delta_l1",
            "energy_delta_l1",
            "wavlm_fsd",
            "speaker_similarity",
        ],
    )
    print(json.dumps({"out_dir": str(args.out_dir), "rows": len(rows), "errors": len(errors)}, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
