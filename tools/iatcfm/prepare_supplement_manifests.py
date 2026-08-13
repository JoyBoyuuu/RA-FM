#!/usr/bin/env python3
"""Freeze deterministic subsets used by the final IA-TCFM supplement."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def deterministic_sample(rows: list[dict], count: int, seed: int) -> list[dict]:
    values = list(rows)
    random.Random(seed).shuffle(values)
    return sorted(values[:count], key=lambda row: row["utt_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    args = parser.parse_args()
    sources = {
        "test_clean": args.project / "results_matched_tcfm_v2_20260724/data_audit/selected/test_clean_all_valid.csv",
        "test_other": args.project / "results_matched_tcfm_v2_20260724/data_audit/selected/test_other_all_valid.csv",
    }
    metadata = {"status": "frozen", "seed": 20260805, "subsets": {}}
    for index, (split, source) in enumerate(sources.items()):
        all_rows = read_rows(source)
        short_source = args.project / "data/manifests" / f"iatcfm_scale_l_{split}.jsonl"
        extra_rows = deterministic_sample(read_rows(short_source), 256, 20260805 + index)
        long_eligible = [row for row in all_rows if float(row["duration_sec"]) >= 13.0]
        if len(long_eligible) < 128:
            raise ValueError(f"{split}: only {len(long_eligible)} utterances support 3s+10s")
        long_rows = deterministic_sample(long_eligible, 128, 20260815 + index)
        for label, rows, minimum in (
            ("extra_draws", extra_rows, 8.0),
            ("long_10s", long_rows, 13.0),
        ):
            missing = [row["path"] for row in rows if not (args.audio_root / row["path"]).is_file()]
            if missing:
                raise FileNotFoundError(f"{label}/{split}: missing {missing[0]}")
            if any(float(row["duration_sec"]) < minimum for row in rows):
                raise ValueError(f"{label}/{split}: duration contract violated")
            output = args.output_dir / f"iatcfm_{label}_{split}.jsonl"
            write_jsonl(output, rows)
            metadata["subsets"][f"{label}_{split}"] = {
                "count": len(rows), "path": str(output.resolve()), "sha256": digest(output)
            }
    output = args.output_dir / "iatcfm_supplement_metadata.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
