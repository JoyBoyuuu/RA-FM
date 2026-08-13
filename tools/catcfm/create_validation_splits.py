#!/usr/bin/env python3
"""Create immutable, exactly sized, speaker-disjoint CA-TCFM dev splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_speakers(rows: list[dict], target: int) -> set[str]:
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker_id"]].append(row)
    # Exact subset-sum with deterministic lexicographic tie breaking.  Among
    # exact solutions, prefer duration balance to reduce obvious split skew.
    total_duration = sum(float(row["duration_sec"]) for row in rows)
    states: dict[int, tuple[tuple[str, ...], float]] = {0: ((), 0.0)}
    for speaker in sorted(by_speaker, key=lambda value: int(value)):
        count = len(by_speaker[speaker])
        duration = sum(float(row["duration_sec"]) for row in by_speaker[speaker])
        updated = dict(states)
        for size, (chosen, chosen_duration) in states.items():
            new_size = size + count
            if new_size > target:
                continue
            candidate = (chosen + (speaker,), chosen_duration + duration)
            current = updated.get(new_size)
            if current is None:
                updated[new_size] = candidate
            elif new_size == target:
                desired = total_duration * target / len(rows)
                if (abs(candidate[1] - desired), candidate[0]) < (abs(current[1] - desired), current[0]):
                    updated[new_size] = candidate
        states = updated
    if target not in states:
        raise RuntimeError(f"no speaker-disjoint subset contains exactly {target} examples")
    return set(states[target][0])


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--select", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--target", type=int, default=128)
    args = parser.parse_args()
    with args.source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 2 * args.target:
        raise ValueError(f"expected {2*args.target} rows, found {len(rows)}")
    selected_speakers = choose_speakers(rows, args.target)
    select = [row for row in rows if row["speaker_id"] in selected_speakers]
    audit = [row for row in rows if row["speaker_id"] not in selected_speakers]
    if len(select) != args.target or len(audit) != args.target:
        raise AssertionError("split size contract failed")
    if {r["speaker_id"] for r in select} & {r["speaker_id"] for r in audit}:
        raise AssertionError("speaker overlap detected")
    write_jsonl_atomic(args.select, select)
    write_jsonl_atomic(args.audit, audit)
    metadata = {
        "source": str(args.source.resolve()),
        "source_sha256": sha256(args.source),
        "selection_algorithm": "exact subset-sum; duration-balanced deterministic tie break",
        "immutable_after_first_evaluation": True,
        "select": {
            "path": str(args.select.resolve()), "sha256": sha256(args.select),
            "examples": len(select), "speakers": sorted(selected_speakers, key=int),
            "duration_sec": sum(float(r["duration_sec"]) for r in select),
        },
        "audit": {
            "path": str(args.audit.resolve()), "sha256": sha256(args.audit),
            "examples": len(audit),
            "speakers": sorted({r["speaker_id"] for r in audit}, key=int),
            "duration_sec": sum(float(r["duration_sec"]) for r in audit),
        },
    }
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
