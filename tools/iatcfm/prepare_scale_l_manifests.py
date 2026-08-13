#!/usr/bin/env python3
"""Freeze task-eligible train-clean-100 and formal test manifests for Scale L."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-source", type=Path, required=True)
    parser.add_argument("--test-clean-source", type=Path, required=True)
    parser.add_argument("--test-other-source", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sources = {
        "train": args.train_source,
        "test_clean": args.test_clean_source,
        "test_other": args.test_other_source,
    }
    expected = {"train": 24682, "test_clean": 859, "test_other": 784}
    rows = {name: read_csv(path) for name, path in sources.items()}
    for name, values in rows.items():
        if len(values) != expected[name]:
            raise ValueError(f"{name}: expected {expected[name]} rows, found {len(values)}")
        if len({row["utt_id"] for row in values}) != len(values):
            raise ValueError(f"{name}: duplicate utterance IDs")
        missing = [row["path"] for row in values if not (args.audio_root / row["path"]).is_file()]
        if missing:
            raise FileNotFoundError(f"{name}: {len(missing)} files missing; first={missing[0]}")
        if any(float(row["duration_sec"]) < 8.0 for row in values):
            raise ValueError(f"{name}: contains an utterance shorter than the 3s+5s task")
    id_sets = {name: {row["utt_id"] for row in values} for name, values in rows.items()}
    for left, right in (("train", "test_clean"), ("train", "test_other"), ("test_clean", "test_other")):
        if id_sets[left] & id_sets[right]:
            raise ValueError(f"{left}/{right} utterance overlap")

    paths = {
        name: args.output_dir / f"iatcfm_scale_l_{name}.jsonl" for name in rows
    }
    for name, values in rows.items():
        write_jsonl(paths[name], values)
    metadata = {
        "status": "frozen",
        "scale": "L",
        "task": "3-second prefix plus 5-second continuation",
        "train_scope": "all task-eligible train-clean-100 utterances",
        "counts": expected,
        "missing_audio": 0,
        "cross_split_utterance_overlap": 0,
        "sources": {
            name: {"path": str(path.resolve()), "sha256": sha256(path)}
            for name, path in sources.items()
        },
        "manifests": {
            name: {"path": str(path.resolve()), "sha256": sha256(path)}
            for name, path in paths.items()
        },
        "immutable_after_test_evaluation": True,
    }
    metadata_path = args.output_dir / "iatcfm_scale_l_metadata.json"
    temporary = metadata_path.with_name(f".{metadata_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, metadata_path)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
