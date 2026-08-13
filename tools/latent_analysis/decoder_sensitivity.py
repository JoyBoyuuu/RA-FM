#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from transformers import MimiModel, Wav2Vec2Model
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.latent_analysis.latent_io import load_normalization, load_sequences, write_csv, write_json
from tools.latent_analysis.quantization_utils import code_flip_statistics
from tools.latent_analysis.analysis_statistics import bootstrap_ci, normalize_direction


def temporal_weights(pattern: str, radius: int) -> np.ndarray:
    if pattern == "single":
        return np.asarray([1.0])
    if pattern == "three":
        return np.ones(3)
    if pattern == "smooth":
        x = np.arange(-radius, radius + 1, dtype=np.float64)
        weights = np.exp(-0.5 * np.square(x / max(radius / 2, 1.0)))
        return weights / weights.max()
    raise ValueError(pattern)


def apply_pattern(latent: np.ndarray, frame: int, delta: float, direction: np.ndarray, pattern: str, radius: int) -> np.ndarray:
    output = latent.copy()
    weights = temporal_weights(pattern, radius)
    offset = len(weights) // 2
    for index, weight in enumerate(weights):
        position = frame + index - offset
        if 0 <= position < len(output):
            output[position] += delta * weight * direction
    return output


def direction_for_family(
    family: str,
    latent: np.ndarray,
    frame: int,
    rng: np.random.Generator,
    pca_basis: np.ndarray,
    subspace_basis: np.ndarray | None,
    slow: np.ndarray | None,
    fast: np.ndarray | None,
    direction_index: int,
) -> tuple[np.ndarray, int | None]:
    dimension = pca_basis.shape[1]
    pc_index = None
    if family == "top_pca":
        pc_index = direction_index % max(1, dimension // 4)
        direction = pca_basis[:, pc_index]
    elif family == "middle_pca":
        start = dimension // 2 - max(1, dimension // 8)
        pc_index = start + direction_index % max(1, dimension // 4)
        direction = pca_basis[:, pc_index]
    elif family == "low_pca":
        pc_index = dimension - 1 - direction_index % max(1, dimension // 4)
        direction = pca_basis[:, pc_index]
    elif family == "random":
        direction = rng.standard_normal(latent.shape[1])
    elif family == "motion":
        direction = latent[frame] - latent[max(frame - 1, 0)]
    elif family == "curvature":
        direction = latent[min(frame + 1, len(latent) - 1)] - 2 * latent[frame] + latent[max(frame - 1, 0)]
    elif family in {"slow", "fast"}:
        indices = slow if family == "slow" else fast
        if indices is None or subspace_basis is None:
            raise ValueError(f"{family} requires --subspaces")
        direction = subspace_basis[:, indices] @ rng.standard_normal(len(indices))
    else:
        raise ValueError(family)
    return normalize_direction(direction).astype(np.float32), pc_index


@torch.no_grad()
def quantize_decode(model: MimiModel, latent: torch.Tensor, num_quantizers: int) -> tuple[torch.Tensor, torch.Tensor]:
    embeddings = latent.transpose(1, 2)
    codes = model.quantizer.encode(embeddings, num_quantizers).transpose(0, 1)
    waveform = model.decode(codes, return_dict=False)[0].squeeze(1)
    return waveform.float(), codes


class AudioFeatures:
    def __init__(self, sample_rate: int, device: torch.device):
        self.sample_rate = sample_rate
        self.hop = 240
        self.window = 960
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            win_length=self.window,
            hop_length=self.hop,
            n_mels=80,
            power=2.0,
        ).to(device)

    def log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        return torch.log(self.mel(waveform).clamp_min(1e-6)).transpose(-1, -2)

    def energy(self, waveform: torch.Tensor) -> torch.Tensor:
        frames = waveform.unfold(-1, self.window, self.hop)
        return torch.log(frames.square().mean(dim=-1).clamp_min(1e-8))

    def f0(self, waveform: torch.Tensor) -> torch.Tensor:
        return torchaudio.functional.detect_pitch_frequency(
            waveform.float().cpu(), self.sample_rate, frame_time=0.02, win_length=15
        ).to(waveform.device)


def difference_l1(left: torch.Tensor, right: torch.Tensor, order: int = 0) -> float:
    if left.ndim == 1:
        length = min(left.shape[-1], right.shape[-1])
        left, right = left[..., :length], right[..., :length]
        for _ in range(order):
            left, right = torch.diff(left), torch.diff(right)
        return float((left - right).abs().mean().item())
    length = min(left.shape[-2], right.shape[-2])
    left, right = left[..., :length, :], right[..., :length, :]
    for _ in range(order):
        left, right = torch.diff(left, dim=-2), torch.diff(right, dim=-2)
    return float((left - right).abs().mean().item())


def multiresolution_stft(left: torch.Tensor, right: torch.Tensor) -> float:
    length = min(left.numel(), right.numel())
    values = []
    for n_fft, hop in ((256, 64), (512, 128), (1024, 256)):
        window = torch.hann_window(n_fft, device=left.device)
        a = torch.stft(left[:length], n_fft, hop, window=window, return_complex=True).abs()
        b = torch.stft(right[:length], n_fft, hop, window=window, return_complex=True).abs()
        values.append((a - b).abs().mean())
    return float(torch.stack(values).mean().item())


def aggregate_to_length(values: np.ndarray, target_length: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if target_length <= 0:
        return np.asarray([], dtype=np.float64)
    edges = np.linspace(0, len(values), target_length + 1).astype(int)
    output = np.full(target_length, np.nan)
    for index in range(target_length):
        chunk = values[edges[index] : edges[index + 1]]
        finite = chunk[np.isfinite(chunk)]
        if finite.size:
            output[index] = finite.mean()
    return output


def decoded_transition_responses(
    sample_id: str,
    n_latent_frames: int,
    mel: torch.Tensor,
    energy: torch.Tensor,
    f0: torch.Tensor,
) -> list[dict]:
    target_length = max(0, n_latent_frames - 1)
    mel_np = mel.detach().float().cpu().numpy()
    energy_np = energy.detach().float().cpu().numpy()
    f0_np = f0.detach().float().cpu().numpy()
    mel_motion = np.linalg.norm(np.diff(mel_np, axis=0), axis=1)
    mel_curvature = np.linalg.norm(np.diff(mel_np, n=2, axis=0), axis=1)
    energy_movement = np.abs(np.diff(energy_np))
    voiced = f0_np > 1.0
    log_f0 = np.full_like(f0_np, np.nan, dtype=np.float64)
    log_f0[voiced] = np.log(f0_np[voiced])
    f0_movement = np.abs(np.diff(log_f0))
    signals = {
        "decoded_mel_motion": aggregate_to_length(mel_motion, target_length),
        "decoded_mel_curvature": aggregate_to_length(mel_curvature, target_length),
        "decoded_f0_movement": aggregate_to_length(f0_movement, target_length),
        "decoded_energy_movement": aggregate_to_length(energy_movement, target_length),
    }
    return [
        {
            "sample_id": sample_id,
            "frame": frame + 1,
            **{name: float(values[frame]) for name, values in signals.items()},
        }
        for frame in range(target_length)
    ]


@torch.no_grad()
def wavlm_embedding(model, waveform: torch.Tensor, source_sr: int, device: torch.device) -> torch.Tensor | None:
    if model is None:
        return None
    audio = waveform.float().cpu()
    if source_sr != 16000:
        audio = torchaudio.functional.resample(audio, source_sr, 16000)
    hidden = model(audio.unsqueeze(0).to(device), output_hidden_states=False).last_hidden_state
    return hidden.mean(dim=1).squeeze(0).float()


def summarize(rows: list[dict], n_bootstrap: int, seed: int) -> list[dict]:
    metric_keys = [
        "logmel_l1",
        "logmel_motion_l1",
        "logmel_curvature_l1",
        "mrstft_distance",
        "wavlm_distance",
        "speaker_cosine_change",
        "f0_change",
        "voiced_unvoiced_change_rate",
        "energy_change",
        "q0_flip",
        "any_flip",
        "local_q0_flip",
        "local_any_flip",
        "local_changed_codebooks",
        "local_logmel_l1",
        "nonlocal_logmel_l1",
    ]
    output = []
    groups = sorted({(row["direction_family"], row["pattern"], row["alpha"]) for row in rows})
    for group_index, (family, pattern, alpha) in enumerate(groups):
        subset = [row for row in rows if (row["direction_family"], row["pattern"], row["alpha"]) == (family, pattern, alpha)]
        for metric in metric_keys:
            values = np.asarray([float(row[metric]) for row in subset if np.isfinite(float(row[metric]))])
            if values.size == 0:
                continue
            low, high = bootstrap_ci(values, n_bootstrap, seed + group_index)
            count = max(1, int(math.ceil(0.1 * values.size)))
            output.append(
                {
                    "direction_family": family,
                    "pattern": pattern,
                    "alpha": alpha,
                    "metric": metric,
                    "n": int(values.size),
                    "mean": float(values.mean()),
                    "median": float(np.median(values)),
                    "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                    "ci_low": low,
                    "ci_high": high,
                    "q90": float(np.quantile(values, 0.9)),
                    "worst10_mean": float(np.sort(values)[-count:].mean()),
                }
            )
    return output


def plot_outputs(rows: list[dict], output_dir: Path) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    metrics = ("logmel_l1", "wavlm_distance", "speaker_cosine_change", "local_any_flip")
    for metric in metrics:
        available = [row for row in rows if np.isfinite(float(row[metric]))]
        if not available:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        groups = sorted({(row["direction_family"], row["pattern"]) for row in available})
        for family, pattern in groups:
            subset = [row for row in available if row["direction_family"] == family and row["pattern"] == pattern]
            scales = sorted({abs(float(row["alpha"])) for row in subset if float(row["alpha"]) != 0})
            values = [np.mean([float(row[metric]) for row in subset if abs(float(row["alpha"])) == scale]) for scale in scales]
            ax.plot(scales, values, marker="o", label=f"{family}/{pattern}")
        ax.set(xlabel="|alpha| x median natural motion", ylabel=metric.replace("_", " "))
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(figure_dir / f"magnitude_vs_{metric}.png", dpi=180)
        plt.close(fig)

    pca = [row for row in rows if row["pc_index"] not in (None, "")]
    if pca:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter([int(row["pc_index"]) + 1 for row in pca], [float(row["logmel_l1"]) for row in pca], alpha=0.5)
        ax.set(xlabel="PCA index", ylabel="Decoded log-mel sensitivity")
        fig.tight_layout()
        fig.savefig(figure_dir / "pca_index_vs_decoder_sensitivity.png", dpi=180)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(
            [float(row["pc_explained_variance_ratio"]) for row in pca],
            [float(row["logmel_sensitivity_per_delta"]) for row in pca],
            alpha=0.5,
        )
        ax.set(xlabel="PCA explained-variance ratio", ylabel="Log-mel sensitivity per latent delta")
        fig.tight_layout()
        fig.savefig(figure_dir / "explained_variance_vs_decoder_sensitivity.png", dpi=180)
        plt.close(fig)

    family_order = [
        family
        for family in ("top_pca", "middle_pca", "low_pca", "random", "motion", "curvature", "slow", "fast")
        if any(row["direction_family"] == family for row in rows)
    ]
    if family_order:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        logmel = [
            np.mean([float(row["logmel_sensitivity_per_delta"]) for row in rows if row["direction_family"] == family])
            for family in family_order
        ]
        local_effect = [
            np.mean([float(row["local_logmel_l1"]) for row in rows if row["direction_family"] == family])
            for family in family_order
        ]
        nonlocal_effect = [
            np.mean([float(row["nonlocal_logmel_l1"]) for row in rows if row["direction_family"] == family])
            for family in family_order
        ]
        axes[0].bar(family_order, logmel)
        axes[0].set(ylabel="Log-mel sensitivity / latent delta", title="Decoded sensitivity")
        x = np.arange(len(family_order))
        axes[1].bar(x - 0.18, local_effect, width=0.36, label="local")
        axes[1].bar(x + 0.18, nonlocal_effect, width=0.36, label="nonlocal")
        axes[1].set_xticks(x, family_order)
        axes[1].set(ylabel="Decoded log-mel L1", title="Spatial extent")
        axes[1].legend()
        for axis in axes:
            axis.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(figure_dir / "direction_family_sensitivity.png", dpi=180)
        plt.close(fig)

    dynamics = [family for family in ("motion", "curvature", "slow", "fast") if family in family_order]
    if dynamics:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        values = [
            np.mean([float(row["logmel_l1"]) for row in rows if row["direction_family"] == family])
            for family in dynamics
        ]
        ax.bar(dynamics, values)
        ax.set(ylabel="Decoded log-mel L1", title="Temporal-direction perturbations")
        fig.tight_layout()
        fig.savefig(figure_dir / "slow_fast_motion_curvature_sensitivity.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="method=path[:field]")
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--subspaces", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-utterances", type=int, default=16)
    parser.add_argument("--num-quantizers", type=int, default=32)
    parser.add_argument("--direction-families", nargs="+", default=["top_pca", "middle_pca", "low_pca", "random", "motion", "curvature", "slow", "fast"])
    parser.add_argument("--num-directions", type=int, default=4)
    parser.add_argument("--perturbation-scales", type=float, nargs="+", default=[-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--patterns", nargs="+", default=["single", "three", "smooth"])
    parser.add_argument("--smooth-radius", type=int, default=3)
    parser.add_argument("--use-wavlm", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    complete = args.output_dir / "COMPLETE"
    if args.resume and complete.exists():
        print(f"already complete: {args.output_dir}")
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    wavlm = Wav2Vec2Model.from_pretrained("microsoft/wavlm-base-plus").to(device).eval() if args.use_wavlm else None
    features = AudioFeatures(model.config.sampling_rate, device)
    pca = np.load(args.pca)
    pca_basis = pca["eigenvectors"]
    pca_eigenvalues = pca["eigenvalues"]
    pca_variance_ratio = pca_eigenvalues / max(float(pca_eigenvalues.sum()), 1e-12)
    slow = fast = subspace_basis = None
    if args.subspaces:
        subspaces = np.load(args.subspaces)
        slow = subspaces["spectral_slow"]
        fast = subspaces["spectral_fast"]
        _, flow_std = load_normalization(REPO_ROOT)
        subspace_basis = flow_std[:, None] * subspaces["pca_basis"]
    sequences = load_sequences(args.input, REPO_ROOT, "raw_mimi")[: args.max_utterances]
    rng = np.random.default_rng(args.seed)
    rows = []
    decoded_response_rows = []
    for sequence_index, sequence in enumerate(sequences):
        latent = sequence.latent
        if len(latent) < 5:
            continue
        frame = len(latent) // 2
        natural_scale = float(np.median(np.linalg.norm(np.diff(latent, axis=0), axis=1)))
        original_tensor = torch.from_numpy(latent).unsqueeze(0).to(device).float()
        original_wav, original_codes = quantize_decode(model, original_tensor, args.num_quantizers)
        original_wav = original_wav[0]
        original_mel = features.log_mel(original_wav)
        original_energy = features.energy(original_wav)
        original_f0 = features.f0(original_wav)
        decoded_response_rows.extend(
            decoded_transition_responses(
                sequence.sample_id,
                len(latent),
                original_mel,
                original_energy,
                original_f0,
            )
        )
        original_wavlm = wavlm_embedding(wavlm, original_wav, model.config.sampling_rate, device)
        for family in args.direction_families:
            for direction_index in range(args.num_directions):
                direction, pc_index = direction_for_family(
                    family, latent, frame, rng, pca_basis, subspace_basis, slow, fast, direction_index
                )
                for pattern in args.patterns:
                    for alpha in args.perturbation_scales:
                        delta = alpha * natural_scale
                        perturbed = apply_pattern(latent, frame, delta, direction, pattern, args.smooth_radius)
                        perturbed_tensor = torch.from_numpy(perturbed).unsqueeze(0).to(device).float()
                        waveform, codes = quantize_decode(model, perturbed_tensor, args.num_quantizers)
                        waveform = waveform[0]
                        mel = features.log_mel(waveform)
                        energy = features.energy(waveform)
                        f0 = features.f0(waveform)
                        flips = code_flip_statistics(original_codes, codes)
                        pattern_length = len(temporal_weights(pattern, args.smooth_radius))
                        code_start = max(0, frame - pattern_length // 2)
                        code_stop = min(codes.shape[-1], frame + pattern_length // 2 + 1)
                        local_changed = original_codes[:, :, code_start:code_stop].ne(codes[:, :, code_start:code_stop])
                        length = min(len(original_f0), len(f0))
                        voiced_a = original_f0[:length] > 1.0
                        voiced_b = f0[:length] > 1.0
                        both = voiced_a & voiced_b
                        f0_change = float((torch.log(original_f0[:length][both]) - torch.log(f0[:length][both])).abs().mean().item()) if both.any() else float("nan")
                        vu_change = float(voiced_a.ne(voiced_b).float().mean().item()) if length else float("nan")
                        current_wavlm = wavlm_embedding(wavlm, waveform, model.config.sampling_rate, device)
                        if original_wavlm is not None and current_wavlm is not None:
                            wavlm_distance = float(torch.linalg.vector_norm(original_wavlm - current_wavlm).item())
                            speaker_change = float((1.0 - F.cosine_similarity(original_wavlm[None], current_wavlm[None])).item())
                        else:
                            wavlm_distance = speaker_change = float("nan")
                        mel_frame = int(round((frame / model.config.frame_rate) * model.config.sampling_rate / features.hop))
                        radius = int(round(0.3 * model.config.sampling_rate / features.hop))
                        start, stop = max(0, mel_frame - radius), min(len(mel), mel_frame + radius + 1)
                        local = float((mel[start:stop] - original_mel[start:stop]).abs().mean().item())
                        outside = torch.cat([mel[:start] - original_mel[:start], mel[stop:] - original_mel[stop:]], dim=0)
                        nonlocal_value = float(outside.abs().mean().item()) if outside.numel() else 0.0
                        magnitude = max(abs(delta), 1e-12)
                        rows.append(
                            {
                                "sample_id": sequence.sample_id,
                                "split": sequence.split,
                                "direction_family": family,
                                "direction_index": direction_index,
                                "pc_index": pc_index,
                                "pc_explained_variance_ratio": float(pca_variance_ratio[pc_index]) if pc_index is not None else float("nan"),
                                "pattern": pattern,
                                "alpha": alpha,
                                "delta_l2": abs(delta),
                                "natural_motion_scale": natural_scale,
                                "logmel_l1": difference_l1(mel, original_mel, 0),
                                "logmel_motion_l1": difference_l1(mel, original_mel, 1),
                                "logmel_curvature_l1": difference_l1(mel, original_mel, 2),
                                "mrstft_distance": multiresolution_stft(waveform, original_wav),
                                "wavlm_distance": wavlm_distance,
                                "speaker_cosine_change": speaker_change,
                                "f0_change": f0_change,
                                "voiced_unvoiced_change_rate": vu_change,
                                "energy_change": difference_l1(energy, original_energy, 0),
                                "q0_flip": float(flips["q0_flip"].item()),
                                "any_flip": float(flips["any_flip"].item()),
                                "changed_codebooks_mean": float(flips["changed_codebooks_mean"].item()),
                                "local_q0_flip": float(local_changed[:, 0].float().mean().item()),
                                "local_any_flip": float(local_changed.any(dim=1).float().mean().item()),
                                "local_changed_codebooks": float(local_changed.float().sum(dim=1).mean().item()),
                                "local_logmel_l1": local,
                                "nonlocal_logmel_l1": nonlocal_value,
                                "logmel_sensitivity_per_delta": difference_l1(mel, original_mel, 0) / magnitude,
                                "wavlm_sensitivity_per_delta": wavlm_distance / magnitude if np.isfinite(wavlm_distance) else float("nan"),
                            }
                        )
        print(f"processed {sequence_index + 1}/{len(sequences)}: {sequence.sample_id}", flush=True)

    summary = summarize(rows, args.n_bootstrap, args.seed)
    pca_rows = [row for row in rows if row["pc_index"] not in (None, "")]
    by_pc = {}
    for row in pca_rows:
        by_pc.setdefault(int(row["pc_index"]), []).append(row)
    variance_sensitivity_rows = []
    for pc_index, items in sorted(by_pc.items()):
        variance_sensitivity_rows.append(
            {
                "pc_index": pc_index,
                "explained_variance_ratio": float(items[0]["pc_explained_variance_ratio"]),
                "logmel_sensitivity_per_delta_mean": float(np.mean([item["logmel_sensitivity_per_delta"] for item in items])),
                "n_observations": len(items),
            }
        )
    if len(variance_sensitivity_rows) >= 3:
        x = np.asarray([row["explained_variance_ratio"] for row in variance_sensitivity_rows])
        y = np.asarray([row["logmel_sensitivity_per_delta_mean"] for row in variance_sensitivity_rows])
        correlation_rows = [
            {
                "comparison": "PCA explained variance vs decoded log-mel sensitivity",
                "n_pcs": len(x),
                "pearson": float(pearsonr(x, y).statistic),
                "spearman": float(spearmanr(x, y).statistic),
            }
        ]
    else:
        correlation_rows = []
    asymmetry_rows = []
    for family in sorted({row["direction_family"] for row in rows}):
        for pattern in sorted({row["pattern"] for row in rows}):
            for magnitude in sorted({abs(float(row["alpha"])) for row in rows if float(row["alpha"]) != 0}):
                positive = [row for row in rows if row["direction_family"] == family and row["pattern"] == pattern and np.isclose(float(row["alpha"]), magnitude)]
                negative = [row for row in rows if row["direction_family"] == family and row["pattern"] == pattern and np.isclose(float(row["alpha"]), -magnitude)]
                if positive and negative:
                    asymmetry_rows.append(
                        {
                            "direction_family": family,
                            "pattern": pattern,
                            "alpha_magnitude": magnitude,
                            "positive_minus_negative_logmel": float(np.mean([row["logmel_l1"] for row in positive]) - np.mean([row["logmel_l1"] for row in negative])),
                            "positive_minus_negative_local_flip": float(np.mean([row["local_any_flip"] for row in positive]) - np.mean([row["local_any_flip"] for row in negative])),
                        }
                    )
    write_csv(args.output_dir / "per_sample.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "pca_variance_sensitivity.csv", variance_sensitivity_rows)
    write_csv(args.output_dir / "variance_sensitivity_correlation.csv", correlation_rows)
    write_csv(args.output_dir / "positive_negative_asymmetry.csv", asymmetry_rows)
    write_csv(args.output_dir / "decoded_transition_responses.csv", decoded_response_rows)
    plot_outputs(rows, args.output_dir)
    write_json(
        args.output_dir / "metadata.json",
        {
            "input": args.input,
            "pca": args.pca,
            "subspaces": args.subspaces,
            "num_quantizers": args.num_quantizers,
            "direction_families": args.direction_families,
            "num_directions": args.num_directions,
            "perturbation_scales": args.perturbation_scales,
            "patterns": args.patterns,
            "seed": args.seed,
            "sample_rate": model.config.sampling_rate,
            "frame_rate": model.config.frame_rate,
            "decode_path": "raw latent -> Mimi split RVQ encode -> MimiModel.decode",
            "wavlm_enabled": args.use_wavlm,
        },
    )
    complete.touch()


if __name__ == "__main__":
    main()
