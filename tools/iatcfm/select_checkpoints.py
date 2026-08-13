#!/usr/bin/env python3
"""Lock IA-TCFM checkpoints using actual-rollout dev-select metrics only."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


PRIMARY = (
    "rollout_trajectory",
    "rollout_boundary",
    "rollout_endpoint_mse",
    "rollout_long_range_drift",
)


def flatten(path):
    value = json.loads(path.read_text())
    candidate = value["candidate"]
    control = value["control"]
    quantized_candidate = value["candidate_quantized"]
    quantized_control = value["control_quantized"]
    deltas = {
        key: 100.0 * (candidate[key] / control[key] - 1.0)
        for key in PRIMARY
    }
    admissible = all(deltas[key] < 0 for key in PRIMARY)
    return {
        "system": value["system"],
        "seed": int(value["seed"]),
        "step": int(value["step"]),
        "admissible": admissible,
        **{f"delta_{key}_pct": result for key, result in deltas.items()},
        **{f"candidate_{key}": candidate[key] for key in PRIMARY},
        **{
            f"delta_quantized_{key}_pct": 100.0 * (
                quantized_candidate[key] / quantized_control[key] - 1.0
            )
            for key in PRIMARY
        },
        "candidate_code_agreement": value["hard_target_mediator"]["candidate"]["code"]["target_agreement"],
        "control_code_agreement": value["hard_target_mediator"]["control"]["code"]["target_agreement"],
        "candidate_transition_agreement": value["hard_target_mediator"]["candidate"]["transition"]["target_agreement"],
        "control_transition_agreement": value["hard_target_mediator"]["control"]["transition"]["target_agreement"],
        "summary_path": str(path.resolve()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-systems", type=int, default=6)
    parser.add_argument(
        "--milestones", default="200,400,600,800,1000,1200,1400,1600,1800,2000"
    )
    args = parser.parse_args()
    milestones = tuple(int(value) for value in args.milestones.split(","))
    if not milestones or sorted(set(milestones)) != list(milestones):
        raise ValueError("milestones must be unique and increasing")
    rows = [flatten(path) for path in sorted(args.input_root.rglob("summary.json"))]
    expected = args.expected_systems * 3 * len(milestones)
    if len(rows) != expected:
        raise ValueError(f"expected {expected} summaries, found {len(rows)}")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["system"], row["seed"])].append(row)
    if len(groups) != args.expected_systems * 3 or any(
        len(values) != len(milestones) for values in groups.values()
    ):
        raise ValueError("incomplete system/seed/milestone grid")
    selections = []
    for (system, seed), values in sorted(groups.items()):
        admissible = [row for row in values if row["admissible"]]
        pool = admissible or values
        selected = min(
            pool,
            key=lambda row: (
                row["candidate_rollout_trajectory"] + row["candidate_rollout_boundary"],
                row["step"],
            ),
        )
        if {row["step"] for row in values} != set(milestones):
            raise ValueError(f"wrong milestone set for {system} seed={seed}")
        final = next(row for row in values if row["step"] == milestones[-1])
        selections.append({
            "system": system,
            "seed": seed,
            "selection_status": "rollout_admissible" if admissible else "no_admissible_use_primary",
            "selected_step": selected["step"],
            "selected": selected,
            "final": final,
        })
    systems = {}
    for system in sorted({row["system"] for row in rows}):
        entries = [entry for entry in selections if entry["system"] == system]
        systems[system] = {
            "selected_all_seeds_admissible": all(entry["selected"]["admissible"] for entry in entries),
            "final_all_seeds_admissible": all(entry["final"]["admissible"] for entry in entries),
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "milestones.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    payload = {
        "status": "locked",
        "selection_split": "dev-select",
        "primary_metrics": list(PRIMARY),
        "selection_rule": (
            "minimum rollout trajectory+boundary among milestones improving trajectory, "
            "boundary, endpoint MSE, and long-range drift; otherwise primary minimum marked failed"
        ),
        "selections": selections,
        "systems": systems,
    }
    (args.output_dir / "selection.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    )
    print(json.dumps(systems, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
