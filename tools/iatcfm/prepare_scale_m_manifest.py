#!/usr/bin/env python3
"""Freeze the 4,096-example Scale-M training manifest and its provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--dev-select", type=Path, required=True)
    parser.add_argument("--dev-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    with args.source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 4096:
        raise ValueError(f"expected 4096 source rows, found {len(rows)}")
    required = {"path", "utt_id", "speaker_id", "duration_sec"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"source is missing columns: {sorted(required - set(rows[0]))}")
    utterances = [row["utt_id"] for row in rows]
    if len(set(utterances)) != len(utterances):
        raise ValueError("Scale-M training utterances are not unique")
    missing = [row["path"] for row in rows if not (args.audio_root / row["path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} Scale-M audio files are missing; first={missing[0]}")
    dev = read_jsonl(args.dev_select) + read_jsonl(args.dev_audit)
    if set(utterances) & {row["utt_id"] for row in dev}:
        raise ValueError("training and development utterances overlap")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    payload = {
        "status": "frozen",
        "scale": "M",
        "selection_rule": "all rows from the pre-existing audited train_4096 source, original order",
        "source": str(args.source.resolve()),
        "source_sha256": sha256(args.source),
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
        "examples": len(rows),
        "speakers": len({row["speaker_id"] for row in rows}),
        "duration_hours": sum(float(row["duration_sec"]) for row in rows) / 3600.0,
        "missing_audio": 0,
        "dev_utterance_overlap": 0,
        "immutable_after_training": True,
    }
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    meta_tmp = args.metadata.with_name(f".{args.metadata.name}.{os.getpid()}.tmp")
    meta_tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(meta_tmp, args.metadata)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
