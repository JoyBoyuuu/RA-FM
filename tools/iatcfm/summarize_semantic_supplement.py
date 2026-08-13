#!/usr/bin/env python3
"""Collect official sWUGGY/sBLIMP, SALMon and genPPL results into final tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    semantic = []
    for path in sorted((args.root / "zerospeech").glob("*/seed_*/submission/official_summary.json")):
        payload = json.loads(path.read_text())
        seed_dir = path.parents[1]
        semantic.append({"system": seed_dir.parent.name, "training_seed": int(seed_dir.name.removeprefix("seed_")),
                         **{key: payload[key]["accuracy"] for key in ("swuggy_dev", "swuggy_test", "sblimp_dev", "sblimp_test")}})
    salmon = []
    for path in sorted((args.root / "salmon").glob("*/seed_*/salmon_metrics/summary.json")):
        payload = json.loads(path.read_text()); seed_dir = path.parents[1]
        salmon.append({"system": seed_dir.parent.name, "training_seed": int(seed_dir.name.removeprefix("seed_")),
                       **{key: payload[key] for key in ("all_consistency", "sentiment_alignment", "background_alignment", "macro_average")}})
    genppl = []
    for path in sorted((args.root / "genppl").glob("*/*/seed_*/*/summary.json")):
        payload = json.loads(path.read_text())
        relative = path.relative_to(args.root / "genppl").parts
        genppl.append({"protocol": relative[0], "system": relative[1],
                       "training_seed": int(relative[2].removeprefix("seed_")), "split": relative[3],
                       "n": payload["n"], "mean_genppl": payload["mean"], "median_genppl": payload["median"]})
    if len(semantic) != 15 or len(salmon) != 15 or len(genppl) != 60:
        raise ValueError(f"incomplete semantic outputs zerospeech={len(semantic)} salmon={len(salmon)} genppl={len(genppl)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("zerospeech.csv", semantic), ("salmon.csv", salmon), ("genppl.csv", genppl)):
        with (args.output_dir / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload = {"status": "completed", "zerospeech_rows": len(semantic), "salmon_rows": len(salmon),
               "genppl_rows": len(genppl), "interpretation": "Semantic preservation/diagnostics only; not evidence of acoustic improvement."}
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
