#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


VARIANTS = (
    "dist_meanvar",
    "dist_covariance",
    "dist_energy",
    "dist_swd",
    "combined_meanvar",
    "combined_covariance",
    "combined_energy",
    "combined_swd",
    "flow_energy",
    "flow_swd",
)
SEEDS = (42, 1234, 2026)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    variants = {}
    for variant in VARIANTS:
        seed_rows = []
        for seed in SEEDS:
            run = args.root / variant / f"seed_{seed}"
            if not (run / "completed.json").is_file():
                seed_rows.append({"seed": seed, "status": "missing"})
                continue
            history = json.loads((run / "checkpoints/summary.json").read_text())["history"]
            values = [
                float(row["overfit_disttcfm_distribution"])
                + float(row["overfit_disttcfm_flow_distribution"])
                for row in history
            ]
            cfm = [float(row["overfit_cfm"]) for row in history]
            improvement = (values[0] - min(values)) / max(abs(values[0]), 1e-12)
            cfm_change = (cfm[-1] - cfm[0]) / max(abs(cfm[0]), 1e-12)
            finite = all(math.isfinite(value) for row in history for value in row.values() if isinstance(value, (int, float)))
            passed = finite and improvement >= 0.005 and cfm_change <= 0.05
            seed_rows.append(
                {
                    "seed": seed,
                    "status": "completed",
                    "mechanism_improvement": improvement,
                    "cfm_relative_change": cfm_change,
                    "passed": passed,
                }
            )
        pass_count = sum(row.get("passed", False) for row in seed_rows)
        variants[variant] = {"eligible": pass_count >= 2, "passing_seeds": pass_count, "seeds": seed_rows}
    result = {
        "status": "completed",
        "criterion": "tiny-overfit training split: at least 0.5% distribution-loss improvement, <=5% CFM degradation, finite metrics on at least two seeds; held-out generalization is deferred to broad screening",
        "variants": variants,
        "eligible": [name for name, value in variants.items() if value["eligible"]],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True))
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
