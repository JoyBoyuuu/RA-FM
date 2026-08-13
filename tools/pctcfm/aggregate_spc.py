#!/usr/bin/env python3
"""Aggregate preregistered SPC-TCFM hard-outcome gates across seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path


SYSTEMS = ("C1", "P0", "Q0", "T0", "S1", "S2", "S3", "S4", "S5", "S6")
SEEDS = (42, 1234, 2026)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for system in SYSTEMS:
        for seed in SEEDS:
            run = args.root / system / f"seed_{seed}"
            training = json.loads((run / "checkpoints/summary.json").read_text())
            hard = json.loads((run / "hard_eval/hard_summary.json").read_text())
            history = training["history"]
            if len(history) != 30 or [row["step"] for row in history] != list(range(25, 751, 25)):
                raise RuntimeError(f"incomplete checkpoint evaluation history: {system} seed={seed}")
            for checkpoint in history:
                if not all(math.isfinite(float(value)) for key, value in checkpoint.items()
                           if key != "step"):
                    raise RuntimeError(f"non-finite metric: {system} seed={seed} step={checkpoint['step']}")
            selected = hard["code"]
            transition = hard["transition"]
            final = history[-1]
            rows.append({
                "system": system,
                "seed": seed,
                "selected_net_flip": selected["net_useful_rate"],
                "selected_flip_precision": selected["precision"],
                "selected_flip_recall": selected["recall"],
                "selected_corrected": selected["incorrect_corrected"],
                "selected_corrupted": selected["correct_corrupted"],
                "selected_net_transition": transition["net_useful_rate"],
                "selected_transition_corrected": transition["incorrect_corrected"],
                "selected_transition_corrupted": transition["correct_corrupted"],
                "final_valid_net_flip": final["valid_spctcfm_net_useful_flip"],
                "final_valid_net_transition": final["valid_spctcfm_net_useful_transition"],
                "final_train_net_flip": final.get("overfit_spctcfm_net_useful_flip", 0.0),
                "final_train_net_transition": final.get("overfit_spctcfm_net_useful_transition", 0.0),
                "final_common_energy": final["valid_common_energy"],
                "final_common_boundary": final["valid_common_boundary"],
                "evaluated_checkpoints": len(history),
            })

    systems = {}
    for system in SYSTEMS:
        group = [row for row in rows if row["system"] == system]
        mean = lambda key: sum(float(row[key]) for row in group) / len(group)
        systems[system] = {
            "seeds": len(group),
            "mean_selected_net_flip": mean("selected_net_flip"),
            "mean_selected_net_transition": mean("selected_net_transition"),
            "mean_selected_flip_precision": mean("selected_flip_precision"),
            "mean_selected_flip_recall": mean("selected_flip_recall"),
            "positive_net_flip_seeds": sum(row["selected_net_flip"] > 0 for row in group),
            "nonnegative_net_transition_seeds": sum(
                row["selected_net_transition"] >= 0 for row in group
            ),
            "gate": (
                mean("selected_net_flip") > 0
                and mean("selected_net_transition") >= 0
                and sum(row["selected_net_flip"] > 0 for row in group) >= 2
                and sum(row["selected_net_transition"] >= 0 for row in group) >= 2
            ) if system != "C1" else True,
        }
    payload = {
        "protocol": {
            "train_records": 256,
            "valid_records": 128,
            "steps": 750,
            "checkpoint_interval": 25,
            "selection": "best valid (net useful flip + net useful transition), frozen matched C1",
            "primary_gate": "mean flip > 0, mean transition >= 0, and same signs in at least 2/3 seeds",
        },
        "systems": systems,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(temporary, args.output)
    csv_path = args.output.with_suffix(".csv")
    temporary_csv = csv_path.with_suffix(f".{os.getpid()}.tmp")
    with temporary_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_csv, csv_path)
    print(json.dumps(payload["systems"], indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
