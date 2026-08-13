#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path


VARIANTS = {
    "qefm": ("margin", "margin_transition"),
    "btcfm": ("endpoint", "endpoint_transition"),
    "eafm": ("q0_r1_a2", "q0_r2_a4"),
    "ccfm": ("chunk_1s", "chunk_0p5s"),
}
SEEDS = (42, 1234, 2026)
MECHANISM = {
    "qefm": "valid_qefm_margin",
    "btcfm": "valid_btcfm_endpoint",
    "eafm": "valid_eafm_weighted",
    "ccfm": "valid_ccfm_boundary",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    rows = []
    failures = []
    for family, variants in VARIANTS.items():
        eligible = bool(selection["families"][family]["eligible"])
        for variant in variants:
            for seed in SEEDS:
                run = args.root / family / variant / f"seed_{seed}"
                complete = (run / "completed.json").is_file()
                status = "completed" if complete else ("skipped_ineligible" if not eligible else "missing_or_failed")
                row = {"family": family, "variant": variant, "seed": seed, "eligible": eligible, "status": status}
                summary_path = run / "checkpoints" / "summary.json"
                if summary_path.is_file():
                    history = json.loads(summary_path.read_text())["history"]
                    metric = MECHANISM[family]
                    values = [float(item[metric]) for item in history]
                    totals = [float(item["valid_total"]) for item in history]
                    cfm = [float(item["valid_cfm"]) for item in history]
                    row.update(
                        {
                            "mechanism_metric": metric,
                            "mechanism_initial": values[0],
                            "mechanism_final": values[-1],
                            "mechanism_best": min(values),
                            "valid_total_best": min(totals),
                            "valid_cfm_at_end": cfm[-1],
                        }
                    )
                rows.append(row)
                if eligible and not complete:
                    failures.append(str(run))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "unified_smoke_table.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "status": "completed_with_failures" if failures else "completed",
        "completed_runs": sum(row["status"] == "completed" for row in rows),
        "skipped_runs": sum(row["status"] == "skipped_ineligible" for row in rows),
        "failures": failures,
        "note": "Stage-2 training metrics are screening evidence only; decoded generation has not yet been run.",
    }
    temporary = args.output_dir / "stage2_status.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True))
    os.replace(temporary, args.output_dir / "stage2_status.json")
    report = ["# Stage-2 Broad Smoke Results", "", f"Completed runs: {result['completed_runs']}/24.", "", "This table is a mechanism/training screen, not decoded-speech evidence.", "", f"Machine-readable table: `{csv_path}`."]
    if failures:
        report.extend(["", "## Missing or failed eligible runs", "", *[f"- `{path}`" for path in failures]])
    (args.output_dir / "STAGE2_REPORT.md").write_text("\n".join(report) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
