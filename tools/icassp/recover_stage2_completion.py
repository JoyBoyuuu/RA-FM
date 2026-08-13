#!/usr/bin/env python3
"""Recover completion markers only after exhaustive Stage-2 artifact validation."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-job", required=True)
    parser.add_argument("--expected-step", type=int, default=300)
    args = parser.parse_args()

    runs = sorted(path.parent.parent for path in args.root.glob("*/*/seed_*/checkpoints/last.pt"))
    if len(runs) != 24:
        raise RuntimeError(f"expected 24 Stage-2 runs, found {len(runs)}")
    recovered = []
    validated = []
    for run in runs:
        checkpoint_dir = run / "checkpoints"
        last = torch.load(checkpoint_dir / "last.pt", map_location="cpu", weights_only=False)
        best = torch.load(
            checkpoint_dir / "best_valid_total.pt", map_location="cpu", weights_only=False
        )
        summary = json.loads((checkpoint_dir / "summary.json").read_text())
        history = summary.get("history", [])
        if int(last.get("step", -1)) != args.expected_step:
            raise RuntimeError(f"{run}: last checkpoint is not step {args.expected_step}")
        if best.get("inference_only") is not True or not best.get("trainable_state"):
            raise RuntimeError(f"{run}: invalid inference checkpoint")
        if not history or int(history[-1].get("step", -1)) != args.expected_step:
            raise RuntimeError(f"{run}: summary does not end at step {args.expected_step}")
        numeric = [
            float(value)
            for value in history[-1].values()
            if isinstance(value, (int, float))
        ]
        if not numeric or not all(math.isfinite(value) for value in numeric):
            raise RuntimeError(f"{run}: final metrics contain a non-finite value")
        relative = str(run.relative_to(args.root))
        validated.append(relative)
        marker = run / "completed.json"
        if not marker.exists():
            payload = {
                "status": "recovered_completed",
                "source_job_id": str(args.source_job),
                "steps": args.expected_step,
                "reason": "Slurm WaitTime terminated slower ranks after another rank exited; checkpoint and summary were independently validated.",
            }
            atomic_json(marker, payload)
            recovered.append(relative)
    audit = {
        "status": "completed",
        "source_job_id": str(args.source_job),
        "validated_runs": validated,
        "recovered_runs": recovered,
        "validated_count": len(validated),
        "recovered_count": len(recovered),
    }
    atomic_json(args.root / "recovery_audit.json", audit)
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
