#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from tools.disttcfm.select_tiny import SEEDS, VARIANTS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"status": "completed", "variants": {}}
    for variant in VARIANTS:
        seeds = []
        for seed in SEEDS:
            run = args.root / variant / f"seed_{seed}"
            if not (run / "completed.json").is_file():
                seeds.append({"seed": seed, "status": "missing", "passed": False})
                continue
            history = json.loads((run / "checkpoints/summary.json").read_text())["history"]
            mechanism = [
                float(row["valid_disttcfm_distribution"])
                + float(row["valid_disttcfm_flow_distribution"])
                for row in history
            ]
            cfm = [float(row["valid_cfm"]) for row in history]
            improvement = (mechanism[0] - min(mechanism)) / max(abs(mechanism[0]), 1e-12)
            cfm_change = (cfm[-1] - cfm[0]) / max(abs(cfm[0]), 1e-12)
            finite = all(math.isfinite(v) for row in history for v in row.values() if isinstance(v, (int, float)))
            seeds.append(
                {
                    "seed": seed,
                    "status": "completed",
                    "heldout_mechanism_improvement": improvement,
                    "cfm_relative_change": cfm_change,
                    "passed": finite and improvement >= 0.002 and cfm_change <= 0.03,
                }
            )
        passing = sum(row["passed"] for row in seeds)
        result["variants"][variant] = {"eligible": passing >= 2, "passing_seeds": passing, "seeds": seeds}
    result["eligible"] = [name for name, value in result["variants"].items() if value["eligible"]]
    result["criterion"] = "held-out distribution improvement >=0.2%, CFM degradation <=3%, finite metrics on at least two seeds"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True))
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
