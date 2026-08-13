"""Resumable fixed-ASR transcription for already generated continuations."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.evaluation.eval_tcfm_decoded import load_whisper, transcribe
from tools.evaluation.tcfm_redesign_metrics import load_audio


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--whisper_model", default="large-v3-turbo")
    parser.add_argument("--whisper_cache", required=True)
    parser.add_argument("--sample_rate", type=int, default=24000)
    parser.add_argument("--prefix_sec", type=float, default=3.0)
    parser.add_argument("--future_sec", type=float, default=5.0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("ASR transcription must run in a Slurm GPU allocation")
    device = torch.device("cuda")
    model = load_whisper(args.whisper_model, args.whisper_cache, device)
    output_dir = Path(args.output_dir)
    record_dir = output_dir / "records"
    record_dir.mkdir(parents=True, exist_ok=True)
    output = []
    for row in read_rows(args.input_csv):
        record_path = record_dir / f"{row['sample_id']}.json"
        if record_path.is_file():
            with open(record_path) as handle:
                output.append(json.load(handle))
            continue
        continuation = load_audio(
            row["wav_path"],
            args.sample_rate,
            start_sec=args.prefix_sec,
            duration_sec=args.future_sec,
        )
        transcription = {
            "sample_id": row["sample_id"],
            "prompt_id": row.get("prompt_id"),
            "method": row.get("method"),
            "training_seed": row.get("training_seed", 0),
            "inference_seed": row.get("inference_seed", row.get("seed")),
            **transcribe(model, continuation, args.sample_rate, device),
        }
        temporary = record_path.with_suffix(f".{os.getpid()}.tmp")
        with open(temporary, "w") as handle:
            json.dump(transcription, handle, indent=2, sort_keys=True)
        os.replace(temporary, record_path)
        output.append(transcription)
    fields = []
    for row in output:
        fields.extend(key for key in row if key not in fields)
    with open(output_dir / "transcripts.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
