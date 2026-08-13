#!/usr/bin/env python3
"""Check Scale-M CFM/semantic stability at locked checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def row_at(history_path: Path, step: int) -> dict:
    rows = json.loads(history_path.read_text())
    matches = [row for row in rows if int(row["step"]) == step]
    if len(matches) != 1:
        raise ValueError(f"expected one step={step} row in {history_path}")
    if not all(
        math.isfinite(float(value))
        for key, value in matches[0].items()
        if key.startswith(("train_", "valid_", "grad_norm_"))
    ):
        raise ValueError(f"non-finite training value in {history_path} step={step}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cfm-relative-degradation", type=float, default=0.10)
    parser.add_argument("--max-semantic-ce-degradation", type=float, default=0.05)
    args = parser.parse_args()
    selections = json.loads(args.selection.read_text())["selections"]
    selected_steps = {
        (item["system"], int(item["seed"])): int(item["selected_step"])
        for item in selections
    }
    systems = {}
    base_hashes = set()
    for system_dir in sorted(args.training_root.iterdir()):
        for seed_dir in sorted(system_dir.glob("seed_*")):
            metadata = json.loads((seed_dir / "training_metadata.json").read_text())
            base_hashes.add(metadata["base_checkpoint_sha256"])
            if metadata["dataset"]["train"] != 4096 or not metadata["architecture"]["mimi_frozen"]:
                raise ValueError(f"wrong Scale-M data/freeze contract in {seed_dir}")
    if len(base_hashes) != 1:
        raise ValueError("Scale-M runs do not share one base checkpoint")

    for system in ("R1_IA2", "R3_IA8"):
        seeds = {}
        for seed in (42, 1234, 2026):
            step = selected_steps[(system, seed)]
            candidate = row_at(args.training_root / system / f"seed_{seed}/history.json", step)
            control = row_at(
                args.training_root / "C1_FULL_TCFM" / f"seed_{seed}/history.json", step
            )
            cfm_relative = candidate["valid_cfm"] / control["valid_cfm"] - 1.0
            semantic_delta = candidate["valid_semantic_ce"] - control["valid_semantic_ce"]
            seeds[str(seed)] = {
                "step": step,
                "valid_cfm_relative_delta": cfm_relative,
                "valid_semantic_ce_delta": semantic_delta,
                "cfm_stable": cfm_relative <= args.max_cfm_relative_degradation,
                "semantic_stable": semantic_delta <= args.max_semantic_ce_degradation,
            }
        systems[system] = {
            "seeds": seeds,
            "training_guardrail_pass": all(
                item["cfm_stable"] and item["semantic_stable"] for item in seeds.values()
            ),
        }
    payload = {
        "status": "completed",
        "base_checkpoint_sha256": next(iter(base_hashes)),
        "thresholds": {
            "max_cfm_relative_degradation": args.max_cfm_relative_degradation,
            "max_semantic_ce_degradation": args.max_semantic_ce_degradation,
        },
        "systems": systems,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(args.output)
    print(json.dumps(systems, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
