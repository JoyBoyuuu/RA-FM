#!/usr/bin/env python3
"""Aggregate completed robustness outputs without changing confirmatory families."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--decoded-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rollout = []
    for path in sorted(args.rollout_root.rglob("summary.json")):
        payload = json.loads(path.read_text())
        if payload.get("status") == "completed":
            rollout.append({"path": str(path), "system": payload["system"], "seed": payload["seed"],
                            "step": payload["step"], "examples": payload["examples"],
                            "protocol": payload["protocol"], "relative_delta_percent": payload["relative_delta_percent"]})
    groups = defaultdict(list)
    for path in args.decoded_root.rglob("per_sample_metrics.csv"):
        checkpoint_step = next(
            (int(part.removeprefix("step_")) for part in path.parts if part.startswith("step_")),
            20000,
        )
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["conditioning_protocol"], row["method"], int(row["training_seed"]),
                       checkpoint_step, int(float(row["ode_steps"])), row["dataset_split"],
                       float(row["continuation_duration_sec"]))
                groups[key].append(row)
    decoded = []
    metrics = ("future_mel_motion_error", "future_mel_curvature_error", "future_energy_movement_error",
               "boundary_mel_motion_error", "boundary_mfcc_jump", "wavlm_cosine_similarity", "wer", "cer")
    for key, rows in sorted(groups.items()):
        summary = {"protocol": key[0], "system": key[1], "seed": key[2],
                   "checkpoint_step": key[3], "ode_steps": key[4],
                   "split": key[5], "future_sec": key[6], "n": len(rows)}
        for metric in metrics:
            values = [float(row[metric]) for row in rows if row.get(metric, "") not in ("", None)]
            values = [value for value in values if math.isfinite(value)]
            summary[metric] = float(np.mean(values)) if values else None
        decoded.append(summary)
    if not rollout or not decoded:
        raise RuntimeError("robustness results are empty")
    payload = {"status": "completed", "exploratory_only": True,
               "rollout_evaluations": len(rollout), "decoded_groups": len(decoded),
               "rollout": rollout, "decoded": decoded}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": "completed", "rollout": len(rollout), "decoded": len(decoded)}))


if __name__ == "__main__":
    main()
