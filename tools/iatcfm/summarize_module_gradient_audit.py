#!/usr/bin/env python3
"""Aggregate the six formal Scale-L IA-TCFM module-gradient audits."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np


EXPECTED = {
    "R1_IA2": (2, (42, 1234, 2026)),
    "R3_IA8": (8, (42, 1234, 2026)),
}


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for system, (steps, seeds) in EXPECTED.items():
        for seed in seeds:
            path = args.input_root / system / f"seed_{seed}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            payload = json.loads(path.read_text())
            if payload.get("status") != "completed":
                raise ValueError(f"incomplete audit: {path}")
            if payload["system"] != system or payload["seed"] != seed:
                raise ValueError(f"identity mismatch: {path}")
            if payload["rollout_steps"] != steps:
                raise ValueError(f"rollout-depth mismatch: {path}")
            if not payload["calibration_reproduction"]["pass"]:
                raise ValueError(f"calibration reproduction failed: {path}")
            runs.append(payload)

    systems = {}
    for system, (steps, seeds) in EXPECTED.items():
        selected = [run for run in runs if run["system"] == system]
        group_names = selected[0]["module_summary"].keys()
        modules = {}
        for group in group_names:
            raw = [
                run["module_summary"][group]["median_raw_rollout_to_cfm_ratio"]
                for run in selected
            ]
            weighted = [
                run["module_summary"][group]["median_weighted_rollout_to_cfm_ratio"]
                for run in selected
            ]
            cosines = [
                run["module_summary"][group]["median_gradient_cosine"]
                for run in selected
            ]
            modules[group] = {
                "raw_ratio_by_seed": dict(zip(map(str, seeds), raw)),
                "weighted_ratio_by_seed": dict(zip(map(str, seeds), weighted)),
                "gradient_cosine_by_seed": dict(zip(map(str, seeds), cosines)),
                "median_weighted_ratio_over_seeds": (
                    float(np.median([value for value in weighted if value is not None]))
                    if any(value is not None for value in weighted) else None
                ),
            }
        systems[system] = {
            "rollout_steps": steps,
            "lambda_rollout_by_seed": {
                str(run["seed"]): run["rollout_weight"] for run in selected
            },
            "modules": modules,
        }

    payload = {
        "status": "completed",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "claim_boundary": (
            "The 0.1 target is FlowHead-referenced and is not a global full-model gradient ratio."
        ),
        "method_classification": (
            "full-model rollout objective jointly adapting the acoustic vector field and upstream conditioning"
        ),
        "systems": systems,
    }
    atomic_json(args.output, payload)
    print(json.dumps({"status": "completed", "runs": len(runs)}, sort_keys=True))


if __name__ == "__main__":
    main()
