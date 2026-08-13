"""Append emotion2vec utterance embeddings to acoustic feature archives.

Run this script in the isolated ``flow-eval`` environment because FunASR and
ModelScope are not dependencies of the original Flow-SLM environment.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF

from funasr import AutoModel

from tcfm_redesign_metrics import load_audio


def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, values):
    fields = []
    for row in values:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def index_manifest(path):
    output = {}
    for row in rows(path):
        key = row["path"].replace("/", "_").replace(".flac", "").replace(".wav", "")
        output[key] = row
        output[row.get("utt_id", key)] = row
    return output


def embedding(model, waveform, sample_rate):
    if sample_rate != 16000:
        waveform = AF.resample(waveform, sample_rate, 16000)
    result = model.generate(
        input=waveform.squeeze(0).numpy(),
        fs=16000,
        granularity="utterance",
        extract_embedding=True,
        disable_pbar=True,
    )
    return np.asarray(result[0]["feats"], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated_csv", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--feature_dir", required=True)
    parser.add_argument("--model_name", default="emotion2vec/emotion2vec_plus_seed")
    parser.add_argument("--source", choices=["hf", "modelscope", "ms"], default="hf")
    parser.add_argument("--sample_rate", type=int, default=24000)
    parser.add_argument("--prefix_sec", type=float, default=3.0)
    parser.add_argument("--future_sec", type=float, default=5.0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("emotion2vec extraction must run in a Slurm GPU allocation")

    model = AutoModel(
        model=args.model_name,
        hub=args.source,
        device="cuda",
        disable_update=True,
        disable_pbar=True,
    )
    generated_rows = rows(args.generated_csv)[args.offset :]
    if args.limit > 0:
        generated_rows = generated_rows[: args.limit]
    manifest = index_manifest(args.manifest)
    feature_root = Path(args.feature_dir)
    feature_dir = feature_root / "samples"
    prompt_samples = int(round(args.prefix_sec * args.sample_rate))
    for row in generated_rows:
        archive_path = feature_dir / f"{row['sample_id']}.npz"
        if not archive_path.is_file():
            raise FileNotFoundError(f"run acoustic extraction first: {archive_path}")
        archive = dict(np.load(archive_path))
        reference_row = manifest.get(row["prompt_id"])
        if reference_row is None:
            raise KeyError(f"missing prompt {row['prompt_id']} in manifest")
        generated = load_audio(row["wav_path"], args.sample_rate)
        generated_future = generated[
            :, prompt_samples : prompt_samples + int(round(args.future_sec * args.sample_rate))
        ]
        natural_future = load_audio(
            Path(args.audio_root) / reference_row["path"],
            args.sample_rate,
            start_sec=args.prefix_sec,
            duration_sec=args.future_sec,
        )
        if "generated_emotion2vec_embedding" not in archive:
            archive["generated_emotion2vec_embedding"] = embedding(
                model, generated_future, args.sample_rate
            )
            archive["natural_emotion2vec_embedding"] = embedding(
                model, natural_future, args.sample_rate
            )
        generated_embedding = archive["generated_emotion2vec_embedding"].reshape(-1)
        natural_embedding = archive["natural_emotion2vec_embedding"].reshape(-1)
        difference = generated_embedding - natural_embedding
        cosine = 1.0 - float(
            np.dot(generated_embedding, natural_embedding)
            / max(np.linalg.norm(generated_embedding) * np.linalg.norm(natural_embedding), 1e-12)
        )
        temporary = archive_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **archive)
        temporary.replace(archive_path)
        metrics_path = feature_dir / f"{row['sample_id']}.json"
        if not metrics_path.is_file():
            raise FileNotFoundError(metrics_path)
        with open(metrics_path) as handle:
            metrics = json.load(handle)
        metrics["emotion2vec_future_cosine_distance"] = cosine
        metrics["emotion2vec_future_rmse"] = float(np.sqrt(np.mean(np.square(difference))))
        temporary_metrics = metrics_path.with_suffix(".tmp")
        with open(temporary_metrics, "w") as handle:
            json.dump(metrics, handle, indent=2, sort_keys=True)
        temporary_metrics.replace(metrics_path)
        print(f"completed={row['sample_id']}", flush=True)
    metrics_rows = []
    for row in generated_rows:
        metrics_path = feature_dir / f"{row['sample_id']}.json"
        if not metrics_path.is_file():
            raise FileNotFoundError(metrics_path)
        with open(metrics_path) as handle:
            metrics_rows.append(json.load(handle))
    write_rows(feature_root / "per_sample_acoustic_metrics.csv", metrics_rows)


if __name__ == "__main__":
    main()
