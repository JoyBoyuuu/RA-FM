#!/usr/bin/env python3
"""Create the frozen formal Scale-L oracle/open-ended decoded job matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()
    systems = ("C0_FULL_CFM", "C1_FULL_TCFM", "R1_IA2", "R3_IA8")
    seeds = (42, 1234, 2026)
    splits = (("test_clean", 859), ("test_other", 784))
    protocols = ("oracle_semantic", "open_ended")
    rows = []
    for protocol in protocols:
        for system in systems:
            for seed in seeds:
                checkpoint = args.project / "outputs/iatcfm/scale_l" / system / f"seed_{seed}/checkpoints/step_020000.pt"
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
                for split, count in splits:
                    manifest = args.project / "data/manifests" / f"iatcfm_scale_l_{split}.jsonl"
                    for offset in range(0, count, args.chunk_size):
                        rows.append({
                            "task_id": len(rows), "protocol": protocol, "system": system,
                            "training_seed": seed, "split": split,
                            "manifest": str(manifest.resolve()),
                            "checkpoint": str(checkpoint.resolve()), "offset": offset,
                            "limit": min(args.chunk_size, count - offset),
                        })
    fields = (
        "task_id", "protocol", "system", "training_seed", "split", "manifest",
        "checkpoint", "offset", "limit",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tsv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(args.output)
    metadata = {
        "status": "ready", "tasks": len(rows), "chunk_size": args.chunk_size,
        "systems": list(systems), "seeds": list(seeds),
        "splits": dict(splits), "protocols": list(protocols),
        "checkpoint_rule": "fixed 20,000 updates for every system and seed",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
