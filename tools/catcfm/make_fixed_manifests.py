#!/usr/bin/env python3
"""Create immutable CA-TCFM Scale-S manifests.

The two development splits contain whole speakers only.  The exact subset is
chosen deterministically by a subset-sum over speaker utterance counts; no
model metric or test result participates in the split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def choose_speakers(rows: list[dict[str, str]], target: int) -> set[str]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["speaker_id"]].append(row)
    # dp[count] is the lexicographically first tuple of speakers making count.
    dp: dict[int, tuple[str, ...]] = {0: ()}
    for speaker in sorted(grouped, key=lambda value: (int(value), value)):
        size = len(grouped[speaker])
        for count, selected in sorted(list(dp.items()), reverse=True):
            new_count = count + size
            if new_count <= target and new_count not in dp:
                dp[new_count] = selected + (speaker,)
    if target not in dp:
        counts = {speaker: len(items) for speaker, items in grouped.items()}
        raise RuntimeError(f"cannot make an exact {target}-utterance speaker split: {counts}")
    return set(dp[target])


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-csv", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--dev-size", type=int, default=128)
    parser.add_argument("--train-size", type=int, default=512)
    args = parser.parse_args()

    dev = read_csv(args.dev_csv)
    if len(dev) != 2 * args.dev_size:
        raise ValueError(f"expected exactly {2 * args.dev_size} dev rows, got {len(dev)}")
    select_speakers = choose_speakers(dev, args.dev_size)
    select = [row for row in dev if row["speaker_id"] in select_speakers]
    audit = [row for row in dev if row["speaker_id"] not in select_speakers]
    if len(select) != args.dev_size or len(audit) != args.dev_size:
        raise AssertionError("development split sizes are not exact")
    if {row["speaker_id"] for row in select} & {row["speaker_id"] for row in audit}:
        raise AssertionError("development speakers overlap")
    if {row["utt_id"] for row in select} & {row["utt_id"] for row in audit}:
        raise AssertionError("development utterances overlap")

    train = read_csv(args.train_csv)[: args.train_size]
    if len(train) != args.train_size:
        raise ValueError(f"expected at least {args.train_size} training rows")
    paths = {
        "train": args.output_dir / "catcfm_train_512.jsonl",
        "dev_select": args.output_dir / "catcfm_dev_select.jsonl",
        "dev_audit": args.output_dir / "catcfm_dev_audit.jsonl",
    }
    hashes = {
        "train": write_jsonl(paths["train"], train),
        "dev_select": write_jsonl(paths["dev_select"], select),
        "dev_audit": write_jsonl(paths["dev_audit"], audit),
    }
    metadata = {
        "format_version": 1,
        "selection_rule": "lexicographically-first exact speaker subset by source-manifest order",
        "source": {
            "dev": str(args.dev_csv.resolve()),
            "dev_sha256": hashlib.sha256(args.dev_csv.read_bytes()).hexdigest(),
            "train": str(args.train_csv.resolve()),
            "train_sha256": hashlib.sha256(args.train_csv.read_bytes()).hexdigest(),
        },
        "counts": {"train": len(train), "dev_select": len(select), "dev_audit": len(audit)},
        "speakers": {
            "dev_select": sorted({row["speaker_id"] for row in select}, key=int),
            "dev_audit": sorted({row["speaker_id"] for row in audit}, key=int),
        },
        "manifest_sha256": hashes,
    }
    metadata_path = args.output_dir / "catcfm_split_metadata.json"
    temporary = metadata_path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    os.replace(temporary, metadata_path)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
