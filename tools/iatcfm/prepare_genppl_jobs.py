#!/usr/bin/env python3
"""Merge decoded chunks and create one efficient genPPL task per system/seed/split/protocol."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path


PRIMARY = {"C0_FULL_CFM", "C1_FULL_TCFM", "R1_IA2", "R2_IA4", "R3_IA8"}


def protocol(row):
    return "oracle_semantic" if row["conditioning_protocol"] == "fixed_future_semantics" else "open_ended"


def split(row):
    value = row.get("dataset_split", "")
    if "test_clean" in value:
        return "test_clean"
    if "test_other" in value:
        return "test_other"
    raise ValueError(f"unknown split {value}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    args = parser.parse_args()
    groups = defaultdict(list)
    for root in args.input_root:
        for path in sorted(root.rglob("per_sample_metrics.csv")):
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    if row["method"] in PRIMARY and float(row.get("continuation_duration_sec", 5)) == 5.0:
                        groups[(protocol(row), row["method"], int(row["training_seed"]), split(row))].append(row)
    jobs = []
    expected = {"test_clean": 859, "test_other": 784}
    for key, rows in sorted(groups.items()):
        proto, system, seed, data_split = key
        unique = {row["sample_id"]: row for row in rows}
        if len(unique) != expected[data_split]:
            raise ValueError(f"{key}: expected {expected[data_split]}, found {len(unique)}")
        target = args.output_root / proto / system / f"seed_{seed}" / data_split
        target.mkdir(parents=True, exist_ok=True)
        input_csv = target / "decoded_transcripts.csv"
        ordered = list(unique.values())
        fields = []
        for row in ordered:
            for field in row:
                if field not in fields:
                    fields.append(field)
        temporary = input_csv.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader(); writer.writerows(ordered)
        os.replace(temporary, input_csv)
        jobs.append({"task_id": len(jobs), "input_csv": input_csv.resolve(), "output_dir": target.resolve()})
    if len(jobs) != 60:
        raise ValueError(f"expected 60 genPPL groups, found {len(jobs)}")
    args.matrix.parent.mkdir(parents=True, exist_ok=True)
    with args.matrix.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(jobs[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader(); writer.writerows(jobs)
    args.matrix.with_suffix(".json").write_text(json.dumps({"status": "ready", "tasks": len(jobs)}, indent=2) + "\n")
    print(json.dumps({"status": "ready", "tasks": len(jobs)}))


if __name__ == "__main__":
    main()
