#!/usr/bin/env python3
"""Lock Family-A checkpoints using dev-select continuous and matched hard-RVQ metrics."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def flatten_summary(path: Path) -> dict:
    value = json.loads(path.read_text())
    continuous = value["continuous"]
    code = value["code"]
    boundary = value["code_boundary"]
    transition = value["transition"]
    common = (
        continuous["candidate_cfm"]
        + continuous["candidate_semantic_ce"]
        + 0.1 * continuous["candidate_trajectory"]
        + 0.1 * continuous["candidate_boundary"]
    )
    hard_score = (
        code["net_useful_rate"]
        + boundary["net_useful_rate"]
        + transition["net_useful_rate"]
    )
    admissible = (
        code["net_useful"] > 0
        and transition["net_useful"] >= 0
        and boundary["net_useful"] >= 0
    )
    return {
        "system": value["system"],
        "seed": int(value["seed"]),
        "step": int(value["step"]),
        "common_score": common,
        "hard_score": hard_score,
        "hard_admissible": admissible,
        "code_net_useful": code["net_useful"],
        "code_net_useful_rate": code["net_useful_rate"],
        "code_precision": code["precision"],
        "code_recall": code["recall"],
        "boundary_net_useful": boundary["net_useful"],
        "boundary_net_useful_rate": boundary["net_useful_rate"],
        "transition_net_useful": transition["net_useful"],
        "transition_net_useful_rate": transition["net_useful_rate"],
        **continuous,
        "summary_path": str(path.resolve()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-systems", type=int, default=4)
    args = parser.parse_args()

    rows = [flatten_summary(path) for path in sorted(args.input_root.rglob("summary.json"))]
    expected_rows = args.expected_systems * 3 * 10
    if len(rows) != expected_rows:
        raise ValueError(
            f"expected exactly {expected_rows} dev-select summaries, found {len(rows)}"
        )
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["system"], row["seed"])].append(row)
    if (
        len(grouped) != args.expected_systems * 3
        or any(len(values) != 10 for values in grouped.values())
    ):
        raise ValueError("incomplete system/seed/milestone grid")

    selections = []
    for (system, seed), values in sorted(grouped.items()):
        best_common = min(values, key=lambda row: (row["common_score"], row["step"]))
        best_hard = max(values, key=lambda row: (row["hard_score"], -row["step"]))
        admissible = [row for row in values if row["hard_admissible"]]
        if admissible:
            selected = min(admissible, key=lambda row: (row["common_score"], row["step"]))
            status = "hard_admissible"
        else:
            # Do not optimize a failed hard endpoint by searching noise.  Keep
            # the preregistered common checkpoint and mark the gate failure.
            selected = best_common
            status = "no_hard_admissible_use_common"
        final = next(row for row in values if row["step"] == 1000)
        selections.append({
            "system": system,
            "seed": seed,
            "selection_status": status,
            "selected_step": selected["step"],
            "selected": selected,
            "best_common_step": best_common["step"],
            "best_hard_step": best_hard["step"],
            "final": final,
        })

    systems = {}
    for system in sorted({row["system"] for row in rows}):
        chosen = [entry for entry in selections if entry["system"] == system]
        systems[system] = {
            "all_seeds_have_admissible_selected": all(
                entry["selection_status"] == "hard_admissible" for entry in chosen
            ),
            "selected_all_code_positive": all(
                entry["selected"]["code_net_useful"] > 0 for entry in chosen
            ),
            "selected_all_transition_nonnegative": all(
                entry["selected"]["transition_net_useful"] >= 0 for entry in chosen
            ),
            "selected_all_boundary_nonnegative": all(
                entry["selected"]["boundary_net_useful"] >= 0 for entry in chosen
            ),
            "final_all_code_positive": all(
                entry["final"]["code_net_useful"] > 0 for entry in chosen
            ),
            "final_all_transition_nonnegative": all(
                entry["final"]["transition_net_useful"] >= 0 for entry in chosen
            ),
            "final_all_boundary_nonnegative": all(
                entry["final"]["boundary_net_useful"] >= 0 for entry in chosen
            ),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "milestones.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "status": "locked",
        "selection_split": "dev-select",
        "selection_rule": (
            "minimum fixed continuous common score among checkpoints with positive code, "
            "nonnegative transition, and nonnegative boundary NetUseful; if none, retain "
            "best common checkpoint and mark hard failure"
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
