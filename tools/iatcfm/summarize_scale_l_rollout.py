#!/usr/bin/env python3
"""Aggregate fixed-20k Scale-L rollout outcomes on both formal test splits."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


PRIMARY = ("rollout_trajectory", "rollout_endpoint_mse", "rollout_boundary", "rollout_long_range_drift")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.input_root.rglob("summary.json"))
    if len(paths) != 18:
        raise ValueError(f"expected 18 Scale-L rollout summaries, found {len(paths)}")
    groups = defaultdict(list)
    for path in paths:
        payload = json.loads(path.read_text())
        split = path.relative_to(args.input_root).parts[0]
        row = {"seed": int(payload["seed"]), "examples": int(payload["examples"]), "continuous": {}, "quantized": {}}
        for metric in PRIMARY:
            row["continuous"][metric] = 100.0 * (payload["candidate"][metric] / payload["control"][metric] - 1.0)
            row["quantized"][metric] = 100.0 * (
                payload["candidate_quantized"][metric] / payload["control_quantized"][metric] - 1.0
            )
        groups[(split, payload["system"])].append(row)
    if len(groups) != 6 or any(len(rows) != 3 for rows in groups.values()):
        raise ValueError("incomplete Scale-L split/system/seed rollout grid")
    expected_examples = {"test_clean": 859, "test_other": 784}
    output = {}
    for (split, system), rows in sorted(groups.items()):
        if any(row["examples"] != expected_examples[split] for row in rows):
            raise ValueError(f"incomplete {split}/{system} rollout examples")
        output.setdefault(split, {})[system] = {
            kind: {
                metric: {
                    "median_delta_percent": statistics.median(row[kind][metric] for row in rows),
                    "all_seeds_improve": all(row[kind][metric] < 0 for row in rows),
                    "per_seed_delta_percent": {str(row["seed"]): row[kind][metric] for row in rows},
                }
                for metric in PRIMARY
            }
            for kind in ("continuous", "quantized")
        }
    payload = {
        "status": "completed", "checkpoint_step": 20000,
        "protocol": "Euler-32, oracle-semantic teacher-forced causal context, matched noise",
        "splits": output,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(args.output)
    print(json.dumps({"status": "completed"}))


if __name__ == "__main__":
    main()
