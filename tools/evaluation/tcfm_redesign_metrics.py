"""Pure metric helpers shared by the TCFM redesign evaluation scripts."""

import math

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF


def load_audio(path, target_sr, start_sec=0.0, duration_sec=None):
    waveform, sample_rate = torchaudio.load(path)
    waveform = waveform.mean(dim=0, keepdim=True).float()
    if sample_rate != target_sr:
        waveform = AF.resample(waveform, sample_rate, target_sr)
    start = int(round(start_sec * target_sr))
    end = waveform.shape[-1] if duration_sec is None else start + int(round(duration_sec * target_sr))
    return waveform[:, start:end]


def cosine_distance(left, right):
    return float((1.0 - torch.nn.functional.cosine_similarity(left.float(), right.float(), dim=-1)).item())


def frame_log_energy(waveform, frame_length=400, hop_length=160):
    audio = waveform.mean(dim=0)
    if audio.numel() < frame_length:
        audio = torch.nn.functional.pad(audio, (0, frame_length - audio.numel()))
    frames = audio.unfold(0, frame_length, hop_length)
    return frames.square().mean(dim=-1).clamp_min(1e-10).log()


def frame_pitch(waveform, sample_rate):
    try:
        f0 = AF.detect_pitch_frequency(waveform.float(), sample_rate).squeeze(0)
    except Exception:
        return torch.empty(0), torch.empty(0, dtype=torch.bool)
    if not f0.numel():
        return f0, torch.empty(0, dtype=torch.bool)
    energy = frame_log_energy(waveform)
    energy = torch.nn.functional.interpolate(
        energy.reshape(1, 1, -1), size=f0.numel(), mode="linear", align_corners=False
    ).reshape(-1)
    voiced = (f0 > 0) & (energy > energy.max() + math.log(0.01)) & (energy > math.log(1e-4))
    return f0, voiced


def log_mel(waveform, sample_rate, n_mels=80):
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=1024,
        win_length=1024,
        hop_length=240,
        n_mels=n_mels,
        power=2.0,
    )
    return transform(waveform).clamp_min(1e-7).log().squeeze(0).transpose(0, 1)


def spectral_centroid(waveform, sample_rate):
    return torchaudio.transforms.SpectralCentroid(sample_rate=sample_rate, n_fft=1024)(waveform).squeeze(0)


def longest_run(mask):
    longest = current = 0
    for value in mask.tolist():
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def scalar_trajectory_stats(values, prefix):
    values = values.float().reshape(-1)
    if values.numel() < 2:
        return {}
    velocity = values[1:] - values[:-1]
    acceleration = velocity[1:] - velocity[:-1] if velocity.numel() > 1 else velocity.new_empty(0)
    scale = velocity.abs().median().clamp_min(1e-8)
    output = {
        f"{prefix}_velocity_mean_abs": float(velocity.abs().mean().item()),
        f"{prefix}_velocity_p95_abs": float(torch.quantile(velocity.abs(), 0.95).item()),
        f"{prefix}_velocity_max_abs": float(velocity.abs().max().item()),
        f"{prefix}_outlier_jump_rate": float((velocity.abs() > 5.0 * scale).float().mean().item()),
        f"{prefix}_flat_rate": float((velocity.abs() < 0.05 * scale).float().mean().item()),
    }
    if acceleration.numel():
        output.update(
            {
                f"{prefix}_acceleration_mean_abs": float(acceleration.abs().mean().item()),
                f"{prefix}_acceleration_p95_abs": float(torch.quantile(acceleration.abs(), 0.95).item()),
            }
        )
    return output


def feature_trajectory_stats(features, prefix="wavlm"):
    features = features.float().squeeze(0)
    if features.shape[0] < 2:
        return {}
    velocity = torch.linalg.vector_norm(features[1:] - features[:-1], dim=-1)
    acceleration = (
        torch.linalg.vector_norm(features[2:] - 2 * features[1:-1] + features[:-2], dim=-1)
        if features.shape[0] >= 3
        else velocity.new_empty(0)
    )
    output = {
        f"{prefix}_velocity_mean": float(velocity.mean().item()),
        f"{prefix}_velocity_p95": float(torch.quantile(velocity, 0.95).item()),
        f"{prefix}_velocity_max": float(velocity.max().item()),
    }
    if acceleration.numel():
        output.update(
            {
                f"{prefix}_acceleration_mean": float(acceleration.mean().item()),
                f"{prefix}_acceleration_p95": float(torch.quantile(acceleration, 0.95).item()),
                f"{prefix}_acceleration_max": float(acceleration.max().item()),
            }
        )
    return output


def silence_statistics(waveform, sample_rate):
    energy = frame_log_energy(waveform)
    silence = energy < math.log(1e-5)
    hop_sec = 160 / sample_rate
    low_energy = energy < math.log(1e-4)
    mel = log_mel(waveform, sample_rate)
    if mel.shape[0] > 1:
        adjacent = torch.nn.functional.cosine_similarity(mel[1:], mel[:-1], dim=-1)
        repeated = adjacent > 0.999
    else:
        repeated = torch.zeros(0, dtype=torch.bool)
    return {
        "silence_ratio": float(silence.float().mean().item()),
        "longest_silence_sec": float(longest_run(silence) * hop_sec),
        "low_energy_ratio": float(low_energy.float().mean().item()),
        "repeated_acoustic_pattern_rate": float(repeated.float().mean().item()) if repeated.numel() else 0.0,
        "premature_termination": bool(longest_run(silence) * hop_sec >= 1.0 and silence[-1]),
        "generation_collapse": bool(low_energy.float().mean() > 0.8 or (repeated.numel() and repeated.float().mean() > 0.8)),
    }


def boundary_signal_metrics(prefix_waveform, continuation, sample_rate, window_sec):
    samples = int(round(window_sec * sample_rate))
    before = prefix_waveform[:, -samples:]
    after = continuation[:, :samples]
    before_energy = frame_log_energy(before)
    after_energy = frame_log_energy(after)
    before_mel = log_mel(before, sample_rate)
    after_mel = log_mel(after, sample_rate)
    before_f0, before_voiced = frame_pitch(before, sample_rate)
    after_f0, after_voiced = frame_pitch(after, sample_rate)
    valid_f0 = bool(before_voiced.sum() >= 2 and after_voiced.sum() >= 2)
    f0_jump = log_f0_jump = None
    if valid_f0:
        left = before_f0[before_voiced]
        right = after_f0[after_voiced]
        f0_jump = float((left.median() - right.median()).abs().item())
        log_f0_jump = float((left.log().median() - right.log().median()).abs().item())
    if before_voiced.float().mean() > 0.5 and after_voiced.float().mean() > 0.5:
        voicing_transition = "voiced_to_voiced"
    elif before_voiced.float().mean() > 0.5:
        voicing_transition = "voiced_to_unvoiced"
    elif after_voiced.float().mean() > 0.5:
        voicing_transition = "unvoiced_to_voiced"
    else:
        voicing_transition = "unvoiced_to_unvoiced"
    immediate_mel = float(torch.linalg.vector_norm(before_mel[-1] - after_mel[0]).item())
    window_mel = float(torch.linalg.vector_norm(before_mel.mean(0) - after_mel.mean(0)).item())
    prefix = f"boundary_{int(round(window_sec * 1000))}ms"
    return {
        f"{prefix}_energy_immediate_jump": float((before_energy[-1] - after_energy[0]).abs().item()),
        f"{prefix}_energy_mean_jump": float((before_energy.mean() - after_energy.mean()).abs().item()),
        f"{prefix}_energy_median_jump": float((before_energy.median() - after_energy.median()).abs().item()),
        f"{prefix}_f0_valid": valid_f0,
        f"{prefix}_f0_jump_hz": f0_jump,
        f"{prefix}_log_f0_jump": log_f0_jump,
        f"{prefix}_voicing_transition": voicing_transition,
        f"{prefix}_logmel_immediate_l2": immediate_mel,
        f"{prefix}_logmel_window_l2": window_mel,
    }


def frechet_distance(generated, reference, eps=1e-6):
    generated = np.asarray(generated, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if generated.ndim != 2 or reference.ndim != 2:
        raise ValueError("FSD inputs must be [samples, dimensions]")
    if generated.shape[1] != reference.shape[1]:
        raise ValueError("FSD feature dimensions must match")
    if len(generated) < 2 or len(reference) < 2:
        raise ValueError("FSD requires at least two samples per distribution")
    mean_g, mean_r = generated.mean(0), reference.mean(0)
    centered_g = (generated - mean_g).T / np.sqrt(len(generated) - 1)
    centered_r = (reference - mean_r).T / np.sqrt(len(reference) - 1)
    trace_g = float(np.square(centered_g).sum())
    trace_r = float(np.square(centered_r).sum())
    feature_dim = generated.shape[1]
    if len(generated) * len(reference) <= feature_dim * feature_dim:
        # For C_g=A A^T and C_r=B B^T, the Bures cross term is
        # tr((C_g^1/2 C_r C_g^1/2)^1/2) = ||A^T B||_*.
        cross_trace = float(np.linalg.svd(centered_g.T @ centered_r, compute_uv=False).sum())
    else:
        from scipy.linalg import sqrtm

        cov_g = centered_g @ centered_g.T
        cov_r = centered_r @ centered_r.T
        covariance_mean, _ = sqrtm(
            (cov_g + np.eye(feature_dim) * eps)
            @ (cov_r + np.eye(feature_dim) * eps),
            disp=False,
        )
        cross_trace = float(np.trace(np.real(covariance_mean)))
    value = float(np.square(mean_g - mean_r).sum() + trace_g + trace_r - 2 * cross_trace)
    return max(value, 0.0)
