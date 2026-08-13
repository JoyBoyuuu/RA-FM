#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


METRICS = {
    "qefm": "overfit_qefm_qce",
    "btcfm": "overfit_btcfm_endpoint",
    "eafm": "overfit_eafm_weighted",
    "ccfm": "overfit_ccfm_boundary",
}
SEEDS = (42, 1234, 2026)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"status": "completed", "families": {}, "rule": "checkpoint complete and fixed cached-train mechanism metric improves by >=0.5% from first to best evaluation on >=2/3 seeds"}
    for family, metric in METRICS.items():
        rows = []
        for seed in SEEDS:
            run = args.root / family / f"seed_{seed}"
            summary_path = run / "checkpoints" / "summary.json"
            complete = (run / "completed.json").is_file() and summary_path.is_file()
            initial = final = best = math.nan
            passed = False
            if complete:
                history = json.loads(summary_path.read_text())["history"]
                values = [float(row[metric]) for row in history]
                totals = [float(row["valid_total"]) for row in history]
                initial, final, best = values[0], values[-1], min(values)
                passed = all(math.isfinite(value) for value in values + totals) and best <= initial * 0.995
            rows.append({"seed": seed, "complete": complete, "metric": metric, "initial": initial, "final": final, "best": best, "passed": passed})
        pass_count = sum(row["passed"] for row in rows)
        result["families"][family] = {"eligible": pass_count >= 2, "pass_count": pass_count, "seeds": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True))
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
