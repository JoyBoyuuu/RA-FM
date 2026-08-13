"""Download, export, and validate the official SALMon dataset for offline scoring."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, DatasetDict, load_dataset, load_from_disk


REQUIRED_COLUMNS = {"task", "ind", "positive_audio", "negative_audio"}


def safe_id(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def audio_array(item):
    if not isinstance(item, dict):
        raise TypeError(f"audio value must be a dictionary, got {type(item)!r}")
    if item.get("array") is not None and item.get("sampling_rate"):
        return np.asarray(item["array"], dtype=np.float32), int(item["sampling_rate"])
    if item.get("bytes") is not None:
        value, sample_rate = sf.read(
            io.BytesIO(item["bytes"]), dtype="float32", always_2d=False
        )
        return np.asarray(value, dtype=np.float32), int(sample_rate)
    if item.get("path"):
        value, sample_rate = sf.read(item["path"], dtype="float32", always_2d=False)
        return np.asarray(value, dtype=np.float32), int(sample_rate)
    raise ValueError("audio value has neither decoded array nor readable path")


def write_manifest(path, rows):
    fields = list(rows[0]) if rows else ["pair_id"]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dataset_splits(dataset):
    if isinstance(dataset, DatasetDict):
        return dataset.items()
    return [("all", dataset)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--dataset_name", default="slprl/SALMon")
    parser.add_argument("--config", default="all")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    root = Path(args.output_root)
    disk_path = root / "hf_all"
    audio_root = root / "audio"
    root.mkdir(parents=True, exist_ok=True)
    audio_root.mkdir(parents=True, exist_ok=True)
    if args.download:
        dataset = load_dataset(args.dataset_name, args.config)
        if not disk_path.exists():
            dataset.save_to_disk(str(disk_path))
    if not disk_path.is_dir():
        raise FileNotFoundError(f"official SALMon save_to_disk dataset missing: {disk_path}")
    dataset = load_from_disk(str(disk_path))

    pair_rows = []
    audio_rows = []
    pair_ids = set()
    audio_ids = set()
    task_counts = {}
    split_fingerprints = {}
    sample_rate_counts = {}
    processed = 0
    for split, part in dataset_splits(dataset):
        missing = REQUIRED_COLUMNS - set(part.column_names)
        if missing:
            raise ValueError(f"SALMon split {split} missing columns: {sorted(missing)}")
        split_fingerprints[split] = getattr(part, "_fingerprint", None)
        # Avoid the optional torchcodec dependency and decode the official embedded
        # audio bytes through the same soundfile path for both pair members.
        part = part.cast_column("positive_audio", Audio(decode=False))
        part = part.cast_column("negative_audio", Audio(decode=False))
        for row in part:
            if args.limit and processed >= args.limit:
                break
            task = safe_id(row["task"])
            pair_id = f"{task}__{safe_id(row['ind'])}"
            if pair_id in pair_ids:
                raise ValueError(f"duplicate SALMon pair ID: {pair_id}")
            pair_ids.add(pair_id)
            paths = {}
            sample_rates = {}
            for polarity, field in (("positive", "positive_audio"), ("negative", "negative_audio")):
                audio_id = f"{pair_id}__{polarity}"
                if audio_id in audio_ids:
                    raise ValueError(f"duplicate SALMon audio ID: {audio_id}")
                audio_ids.add(audio_id)
                value, sample_rate = audio_array(row[field])
                if value.ndim == 2:
                    value = value.mean(axis=1)
                if value.ndim != 1 or not len(value) or not np.isfinite(value).all():
                    raise ValueError(f"invalid waveform for {audio_id}")
                relative = Path(task) / f"{audio_id}.wav"
                destination = audio_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.is_file():
                    sf.write(destination, value, sample_rate, subtype="PCM_16")
                paths[polarity] = relative.as_posix()
                sample_rates[polarity] = sample_rate
                rate_key = str(sample_rate)
                sample_rate_counts[rate_key] = sample_rate_counts.get(rate_key, 0) + 1
                audio_rows.append(
                    {
                        "audio_id": audio_id,
                        "path": relative.as_posix(),
                        "benchmark": "salmon",
                        "task": row["task"],
                        "pair_id": pair_id,
                        "polarity": polarity,
                        "sample_rate": sample_rate,
                    }
                )
            pair_rows.append(
                {
                    "pair_id": pair_id,
                    "task": row["task"],
                    "index": row["ind"],
                    "split": split,
                    "positive_audio_id": f"{pair_id}__positive",
                    "negative_audio_id": f"{pair_id}__negative",
                    "positive_path": paths["positive"],
                    "negative_path": paths["negative"],
                    "positive_sample_rate": sample_rates["positive"],
                    "negative_sample_rate": sample_rates["negative"],
                }
            )
            task_counts[row["task"]] = task_counts.get(row["task"], 0) + 1
            processed += 1
        if args.limit and processed >= args.limit:
            break
    if not pair_rows:
        raise RuntimeError("SALMon dataset contains no pairs")
    write_manifest(root / "pairs.csv", pair_rows)
    write_manifest(root / "audio_manifest.csv", audio_rows)
    digest = hashlib.sha256((root / "pairs.csv").read_bytes()).hexdigest()
    ready = {
        "status": "data_ready",
        "dataset": args.dataset_name,
        "config": args.config,
        "license": "CC BY-NC 4.0",
        "save_to_disk": str(disk_path.resolve()),
        "audio_root": str(audio_root.resolve()),
        "pairs": len(pair_rows),
        "audio_files": len(audio_rows),
        "tasks": task_counts,
        "split_fingerprints": split_fingerprints,
        "sample_rate_counts": sample_rate_counts,
        "pairs_sha256": digest,
    }
    with open(root / "READY.json", "w") as handle:
        json.dump(ready, handle, indent=2, sort_keys=True)
    print(json.dumps(ready, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
