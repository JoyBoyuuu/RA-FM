#!/usr/bin/env python3
"""Create matched, chunked decoded-audit jobs after the rollout gate."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-summary", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument(
        "--training-root", type=Path, default=Path("outputs/iatcfm/scale_s")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()
    audit = json.loads(args.audit_summary.read_text())
    selection = json.loads(args.selection.read_text())
    candidates = list(audit["decoded_candidates"])
    selected_steps = {
        (item["system"], int(item["seed"])): int(item["selected_step"])
        for item in selection["selections"]
    }
    rows = []
    for comparison in candidates:
        for seed in (42, 1234, 2026):
            step = selected_steps[(comparison, seed)]
            step_tag = f"{step:06d}"
            checkpoints = {
                "control": args.project / args.training_root / "C1_FULL_TCFM" /
                    f"seed_{seed}/checkpoints/step_{step_tag}.pt",
                "candidate": args.project / args.training_root / comparison /
                    f"seed_{seed}/checkpoints/step_{step_tag}.pt",
            }
            for role, checkpoint in checkpoints.items():
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
                for offset in range(0, 128, args.chunk_size):
                    rows.append({
                        "task_id": len(rows),
                        "comparison": comparison,
                        "role": role,
                        "training_seed": seed,
                        "step": step,
                        "checkpoint": str(checkpoint.resolve()),
                        "offset": offset,
                        "limit": min(args.chunk_size, 128 - offset),
                    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tsv.tmp")
    fields = (
        "task_id", "comparison", "role", "training_seed", "step",
        "checkpoint", "offset", "limit",
    )
    with temporary.open("w", newline="") as handle:
        # The manifest is consumed by bash. Force LF so the final numeric
        # field never carries a trailing carriage return.
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(args.output)
    metadata = {
        "status": "ready" if rows else "stopped_at_rollout_gate",
        "decoded_candidates": candidates,
        "tasks": len(rows),
        "chunk_size": args.chunk_size,
        "protocol": "oracle semantic, Euler-32, temperature 0.8, CFG 0.3",
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True)
    )
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
