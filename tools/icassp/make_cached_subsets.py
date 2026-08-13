#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def save_subset(source: Path, destination: Path, count: int) -> dict:
    payload = torch.load(source, map_location="cpu", weights_only=False)
    records = payload["records"]
    if len(records) < count:
        raise ValueError(f"{source} has {len(records)} records, fewer than {count}")
    selected = records[:count]
    ids = [str(record["utt_id"]) for record in selected]
    metadata = dict(payload.get("meta", {}))
    metadata.update(
        {
            "subset_source": str(source.resolve()),
            "subset_policy": "first_n_preserve_source_order",
            "subset_count": count,
            "subset_id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        }
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"records": selected, "meta": metadata}, temporary)
    os.replace(temporary, destination)
    return {"path": str(destination), "records": len(selected), "id_sha256": metadata["subset_id_sha256"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-source", type=Path, required=True)
    parser.add_argument("--valid-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--extra-train-count", type=int, action="append", default=[])
    parser.add_argument("--only-extra", action="store_true")
    args = parser.parse_args()
    outputs = [] if args.only_extra else [
        save_subset(args.train_source, args.output_dir / "train_32.pt", 32),
        save_subset(args.train_source, args.output_dir / "train_512.pt", 512),
        save_subset(args.valid_source, args.output_dir / "valid_16.pt", 16),
        save_subset(args.valid_source, args.output_dir / "valid_128.pt", 128),
    ]
    for count in args.extra_train_count:
        if count <= 0:
            raise ValueError("extra train subset counts must be positive")
        outputs.append(save_subset(args.train_source, args.output_dir / f"train_{count}.pt", count))
    completion = {"status": "completed", "outputs": outputs, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    marker = args.output_dir / "completed.json"
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(completion, indent=2, sort_keys=True))
    os.replace(temporary, marker)
    print(json.dumps(completion, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
