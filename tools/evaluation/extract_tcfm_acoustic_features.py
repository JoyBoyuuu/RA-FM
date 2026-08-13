"""Extract independent acoustic features and per-sample TCFM diagnostics.

This is a GPU job. Each completed sample is persisted independently so a
preempted Slurm task can resume without reprocessing successful samples.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
from transformers import AutoFeatureExtractor, WavLMForXVector

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.evaluation.tcfm_redesign_metrics import (
    boundary_signal_metrics,
    cosine_distance,
    feature_trajectory_stats,
    frame_log_energy,
    frame_pitch,
    load_audio,
    scalar_trajectory_stats,
    silence_statistics,
    spectral_centroid,
)


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def manifest_index(path):
    index = {}
    for row in read_csv(path):
        normalized = row["path"].replace("/", "_").replace(".flac", "").replace(".wav", "")
        index[normalized] = row
        if row.get("utt_id"):
            index[row["utt_id"]] = row
    return index


class WavLMEncoder:
    def __init__(self, device):
        self.model = torchaudio.pipelines.WAVLM_BASE.get_model().to(device).eval()
        self.sample_rate = torchaudio.pipelines.WAVLM_BASE.sample_rate
        self.device = device

    @torch.no_grad()
    def frames(self, waveform, sample_rate):
        waveform = waveform.mean(dim=0, keepdim=True).float()
        if sample_rate != self.sample_rate:
            waveform = AF.resample(waveform, sample_rate, self.sample_rate)
        features, _ = self.model.extract_features(waveform.to(self.device))
        return features[-1].float().cpu()


class SpeakerEncoder:
    def __init__(self, model_name, device, local_files_only=False):
        self.extractor = AutoFeatureExtractor.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = WavLMForXVector.from_pretrained(
            model_name, local_files_only=local_files_only
        ).to(device).eval()
        self.device = device
        self.sample_rate = int(self.extractor.sampling_rate)

    @torch.no_grad()
    def embedding(self, waveform, sample_rate):
        waveform = waveform.mean(dim=0).float()
        if sample_rate != self.sample_rate:
            waveform = AF.resample(waveform, sample_rate, self.sample_rate)
        inputs = self.extractor(
            waveform.numpy(), sampling_rate=self.sample_rate, return_tensors="pt"
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        embedding = self.model(**inputs).embeddings.squeeze(0).float().cpu()
        return torch.nn.functional.normalize(embedding, dim=0)


def wavlm_boundary(encoder, before, after, sample_rate, window_sec, prefix):
    samples = int(round(window_sec * sample_rate))
    left = encoder.frames(before[:, -samples:], sample_rate).squeeze(0)
    right = encoder.frames(after[:, :samples], sample_rate).squeeze(0)
    left_mean, right_mean = left.mean(0), right.mean(0)
    difference = left_mean - right_mean
    return {
        f"{prefix}_wavlm_cosine_distance": cosine_distance(left_mean, right_mean),
        f"{prefix}_wavlm_l1": float(difference.abs().mean().item()),
        f"{prefix}_wavlm_l2": float(torch.linalg.vector_norm(difference).item()),
    }


def paired_wavlm_metrics(generated, natural):
    """Paired future-feature errors against the recorded oracle continuation."""
    generated = generated.squeeze(0).float()
    natural = natural.squeeze(0).float()
    length = min(generated.shape[0], natural.shape[0])
    if length < 1:
        raise ValueError("empty WavLM trajectory")
    generated = generated[:length]
    natural = natural[:length]
    difference = generated - natural
    output = {
        "wavlm_future_feature_l1": float(difference.abs().mean().item()),
        "wavlm_future_feature_rmse": float(difference.square().mean().sqrt().item()),
        "wavlm_future_feature_cosine_distance": float(
            (
                1.0
                - torch.nn.functional.cosine_similarity(
                    generated, natural, dim=-1
                )
            ).mean().item()
        ),
        "wavlm_future_embedding_cosine_distance": cosine_distance(
            generated.mean(0), natural.mean(0)
        ),
    }
    if length >= 2:
        generated_motion = generated[1:] - generated[:-1]
        natural_motion = natural[1:] - natural[:-1]
        output["wavlm_future_motion_l1"] = float(
            (generated_motion - natural_motion).abs().mean().item()
        )
    if length >= 3:
        generated_shape = generated[2:] - 2 * generated[1:-1] + generated[:-2]
        natural_shape = natural[2:] - 2 * natural[1:-1] + natural[:-2]
        output["wavlm_future_curvature_l1"] = float(
            (generated_shape - natural_shape).abs().mean().item()
        )
    return output


def paired_wavlm_boundary_transition(
    encoder,
    generated_prompt,
    generated_future,
    natural_prompt,
    natural_future,
    sample_rate,
    window_sec,
):
    samples = int(round(window_sec * sample_rate))
    generated_left = encoder.frames(generated_prompt[:, -samples:], sample_rate).squeeze(0).mean(0)
    generated_right = encoder.frames(generated_future[:, :samples], sample_rate).squeeze(0).mean(0)
    natural_left = encoder.frames(natural_prompt[:, -samples:], sample_rate).squeeze(0).mean(0)
    natural_right = encoder.frames(natural_future[:, :samples], sample_rate).squeeze(0).mean(0)
    error = (generated_right - generated_left) - (natural_right - natural_left)
    prefix = f"boundary_{int(round(window_sec * 1000))}ms"
    return {
        f"{prefix}_wavlm_transition_l1_error": float(error.abs().mean().item()),
        f"{prefix}_wavlm_transition_l2_error": float(torch.linalg.vector_norm(error).item()),
    }


def speaker_drift(encoder, prompt_embedding, continuation, sample_rate, window_sizes, hop_sec):
    rows = []
    for window_sec in window_sizes:
        window = int(round(window_sec * sample_rate))
        hop = int(round(hop_sec * sample_rate))
        if continuation.shape[-1] < window:
            continue
        for start in range(0, continuation.shape[-1] - window + 1, hop):
            embedding = encoder.embedding(continuation[:, start : start + window], sample_rate)
            rows.append(
                {
                    "window_sec": window_sec,
                    "start_sec": start / sample_rate,
                    "center_sec": (start + window / 2) / sample_rate,
                    "speaker_similarity": float(torch.dot(prompt_embedding, embedding).item()),
                }
            )
    return rows


def drift_summary(rows):
    output = {}
    for window_sec in sorted({row["window_sec"] for row in rows}):
        selected = [row for row in rows if row["window_sec"] == window_sec]
        times = np.asarray([row["center_sec"] for row in selected])
        values = np.asarray([row["speaker_similarity"] for row in selected])
        label = str(window_sec).replace(".", "p")
        slope = float(np.polyfit(times, values, 1)[0]) if len(values) >= 2 else 0.0
        output.update(
            {
                f"speaker_{label}s_initial": float(values[0]),
                f"speaker_{label}s_final": float(values[-1]),
                f"speaker_{label}s_slope": slope,
                f"speaker_{label}s_auc": float(np.trapezoid(values, times) / max(times[-1] - times[0], 1e-8)) if len(values) >= 2 else float(values[0]),
                f"speaker_{label}s_max_drift": float(1.0 - values.min()),
                f"speaker_{label}s_final_minus_initial": float(values[-1] - values[0]),
            }
        )
    return output


def process_sample(row, reference_row, args, wavlm, speaker):
    generated = load_audio(row["wav_path"], args.sample_rate)
    prompt_samples = int(round(args.prefix_sec * args.sample_rate))
    future_samples = int(round(args.future_sec * args.sample_rate))
    generated_prompt = generated[:, :prompt_samples]
    generated_future = generated[:, prompt_samples : prompt_samples + future_samples]
    reference_path = Path(args.audio_root) / reference_row["path"]
    reference = load_audio(reference_path, args.sample_rate, duration_sec=args.prefix_sec + args.future_sec)
    real_prompt = reference[:, :prompt_samples]
    natural_future = reference[:, prompt_samples : prompt_samples + future_samples]

    generated_wavlm = wavlm.frames(generated_future, args.sample_rate)
    natural_wavlm = wavlm.frames(natural_future, args.sample_rate)
    prompt_speaker = speaker.embedding(real_prompt, args.sample_rate)
    generated_speaker = speaker.embedding(generated_future, args.sample_rate)
    natural_speaker = speaker.embedding(natural_future, args.sample_rate)
    output = {
        "sample_id": row["sample_id"],
        "prompt_id": row["prompt_id"],
        "method": row["method"],
        "training_seed": row.get("training_seed", 0),
        "inference_seed": row.get("inference_seed", row.get("seed")),
        "split": args.split,
        "wav_path": row["wav_path"],
        "speaker_similarity": float(torch.dot(prompt_speaker, generated_speaker).item()),
        "natural_speaker_similarity": float(torch.dot(prompt_speaker, natural_speaker).item()),
        **feature_trajectory_stats(generated_wavlm, "wavlm"),
        **silence_statistics(generated_future, args.sample_rate),
        **paired_wavlm_metrics(generated_wavlm, natural_wavlm),
    }
    output.update(
        {
            f"natural_{key}": value
            for key, value in feature_trajectory_stats(natural_wavlm, "wavlm").items()
        }
    )

    generated_energy = frame_log_energy(generated_future)
    natural_energy = frame_log_energy(natural_future)
    generated_f0, generated_voiced = frame_pitch(generated_future, args.sample_rate)
    output.update(scalar_trajectory_stats(generated_energy, "log_energy"))
    output.update(
        {
            f"natural_{key}": value
            for key, value in scalar_trajectory_stats(natural_energy, "log_energy").items()
        }
    )
    if generated_voiced.any():
        output.update(scalar_trajectory_stats(generated_f0[generated_voiced].log(), "log_f0_voiced"))
    output.update(scalar_trajectory_stats(spectral_centroid(generated_future, args.sample_rate), "spectral_centroid"))
    output["voiced_ratio"] = float(generated_voiced.float().mean().item()) if generated_voiced.numel() else 0.0

    for window_sec in args.boundary_windows:
        label = f"boundary_{int(round(window_sec * 1000))}ms"
        output.update(boundary_signal_metrics(generated_prompt, generated_future, args.sample_rate, window_sec))
        output.update(wavlm_boundary(wavlm, generated_prompt, generated_future, args.sample_rate, window_sec, label))
        output.update(
            {
                f"natural_{key}": value
                for key, value in boundary_signal_metrics(real_prompt, natural_future, args.sample_rate, window_sec).items()
            }
        )
        output.update(
            paired_wavlm_boundary_transition(
                wavlm,
                generated_prompt,
                generated_future,
                real_prompt,
                natural_future,
                args.sample_rate,
                window_sec,
            )
        )
        output.update(
            {
                f"natural_{key}": value
                for key, value in wavlm_boundary(wavlm, real_prompt, natural_future, args.sample_rate, window_sec, label).items()
            }
        )
        try:
            samples = int(round(window_sec * args.sample_rate))
            left = speaker.embedding(generated_prompt[:, -samples:], args.sample_rate)
            right = speaker.embedding(generated_future[:, :samples], args.sample_rate)
            output[f"{label}_speaker_cosine_distance"] = cosine_distance(left, right)
        except (RuntimeError, ValueError) as error:
            output[f"{label}_speaker_cosine_distance"] = None
            output[f"{label}_speaker_error"] = str(error)

    drift_rows = speaker_drift(
        speaker,
        prompt_speaker,
        generated_future,
        args.sample_rate,
        args.speaker_windows,
        args.speaker_hop,
    )
    output.update(drift_summary(drift_rows))
    arrays = {
        "generated_wavlm_embedding": generated_wavlm.mean(1).squeeze(0).numpy(),
        "natural_wavlm_embedding": natural_wavlm.mean(1).squeeze(0).numpy(),
        "prompt_speaker_embedding": prompt_speaker.numpy(),
        "generated_speaker_embedding": generated_speaker.numpy(),
        "natural_speaker_embedding": natural_speaker.numpy(),
    }
    return output, drift_rows, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated_csv", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample_rate", type=int, default=24000)
    parser.add_argument("--prefix_sec", type=float, default=3.0)
    parser.add_argument("--future_sec", type=float, default=5.0)
    parser.add_argument("--boundary_windows", type=float, nargs="+", default=[0.2, 0.5])
    parser.add_argument("--speaker_windows", type=float, nargs="+", default=[1.0, 2.0])
    parser.add_argument("--speaker_hop", type=float, default=0.5)
    parser.add_argument("--speaker_model", default="microsoft/wavlm-base-plus-sv")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("feature extraction must run in a Slurm GPU allocation")
    device = torch.device("cuda")
    output_dir = Path(args.output_dir)
    sample_dir = output_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    generated_rows = read_csv(args.generated_csv)[args.offset :]
    if args.limit > 0:
        generated_rows = generated_rows[: args.limit]
    references = manifest_index(args.manifest)
    wavlm = WavLMEncoder(device)
    speaker = SpeakerEncoder(args.speaker_model, device, args.local_files_only)
    failures = []

    for row in generated_rows:
        sample_id = row["sample_id"]
        json_path = sample_dir / f"{sample_id}.json"
        npz_path = sample_dir / f"{sample_id}.npz"
        windows_path = sample_dir / f"{sample_id}_speaker_windows.csv"
        if json_path.is_file() and npz_path.is_file() and windows_path.is_file():
            continue
        reference_row = references.get(row["prompt_id"])
        if reference_row is None:
            failures.append({"sample_id": sample_id, "error": "prompt not found in manifest"})
            continue
        try:
            metrics, windows, arrays = process_sample(row, reference_row, args, wavlm, speaker)
            temporary = json_path.with_suffix(".tmp")
            with open(temporary, "w") as handle:
                json.dump(metrics, handle, indent=2, sort_keys=True)
            temporary.replace(json_path)
            np.savez_compressed(npz_path, **arrays)
            write_csv(windows_path, [{"sample_id": sample_id, **window} for window in windows])
            print(f"completed={sample_id}", flush=True)
        except Exception as error:
            failures.append({"sample_id": sample_id, "error": repr(error)})
            print(f"failed={sample_id} error={error!r}", flush=True)

    metrics_rows = []
    window_rows = []
    for row in generated_rows:
        sample_id = row["sample_id"]
        json_path = sample_dir / f"{sample_id}.json"
        windows_path = sample_dir / f"{sample_id}_speaker_windows.csv"
        if json_path.is_file():
            with open(json_path) as handle:
                metrics_rows.append(json.load(handle))
        if windows_path.is_file():
            window_rows.extend(read_csv(windows_path))
    write_csv(output_dir / "per_sample_acoustic_metrics.csv", metrics_rows)
    write_csv(output_dir / "speaker_drift_windows.csv", window_rows)
    write_csv(output_dir / "retry_manifest.csv", failures)
    with open(output_dir / "run_config.json", "w") as handle:
        json.dump(vars(args), handle, indent=2, sort_keys=True)
    if failures:
        raise RuntimeError(f"{len(failures)} samples failed; see retry_manifest.csv")


if __name__ == "__main__":
    main()
