"""Force-align LibriSpeech transcripts and cache the true 3--8 s future text."""

import argparse
import csv
import json
import os
import re
from pathlib import Path

import torch
import torchaudio
import torchaudio.functional as AF


def normalized_words(text):
    return re.findall(r"[a-z']+", (text or "").lower())


def sample_id(row):
    return row["path"].replace("/", "_").replace(".flac", "").replace(".wav", "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prefix_sec", type=float, default=3.0)
    parser.add_argument("--future_sec", type=float, default=5.0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("forced alignment must run in a Slurm GPU allocation")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, newline="") as handle:
        rows = list(csv.DictReader(handle))[args.offset :]
    if args.limit > 0:
        rows = rows[: args.limit]

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model().to("cuda").eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    failures = []
    for row in rows:
        identifier = sample_id(row)
        output_path = output_dir / f"{identifier}.json"
        if output_path.is_file():
            continue
        try:
            waveform, sample_rate = torchaudio.load(Path(args.audio_root) / row["path"])
            waveform = waveform.mean(dim=0, keepdim=True)
            if sample_rate != bundle.sample_rate:
                waveform = AF.resample(waveform, sample_rate, bundle.sample_rate)
            words = normalized_words(row["transcript"])
            tokens = tokenizer(words)
            with torch.inference_mode():
                emission, _ = model(waveform.to("cuda"))
            spans = aligner(emission[0].cpu(), tokens)
            frame_sec = waveform.shape[-1] / bundle.sample_rate / emission.shape[1]
            aligned = []
            for word, word_spans in zip(words, spans):
                start = word_spans[0].start * frame_sec
                end = word_spans[-1].end * frame_sec
                aligned.append({"word": word, "start": start, "end": end})
            future_end = args.prefix_sec + args.future_sec
            future_words = [
                item["word"]
                for item in aligned
                if (item["start"] + item["end"]) / 2 >= args.prefix_sec
                and (item["start"] + item["end"]) / 2 < future_end
            ]
            payload = {
                "sample_id": identifier,
                "text": " ".join(future_words),
                "source": "librispeech_manual_transcript_mms_forced_alignment",
                "prefix_sec": args.prefix_sec,
                "future_sec": args.future_sec,
                "aligned_words": aligned,
            }
            temporary = output_path.with_suffix(f".{os.getpid()}.tmp")
            with open(temporary, "w") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            os.replace(temporary, output_path)
            print(f"completed={identifier} future_words={len(future_words)}", flush=True)
        except Exception as error:
            failures.append({"sample_id": identifier, "error": repr(error)})
            print(f"failed={identifier} error={error!r}", flush=True)
    with open(output_dir / "retry_manifest.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "error"])
        writer.writeheader()
        writer.writerows(failures)
    if failures:
        raise RuntimeError(f"{len(failures)} alignments failed")


if __name__ == "__main__":
    main()
