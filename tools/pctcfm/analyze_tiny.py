#!/usr/bin/env python3
import argparse
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for summary_path in sorted(args.root.glob("*/checkpoints/summary.json")):
        variant = summary_path.parents[1].name
        payload = json.loads(summary_path.read_text())
        history = payload["history"]
        first, last = history[0], history[-1]
        configured = payload["args"]
        calibration = json.loads((summary_path.parent / "gradient_calibration.json").read_text())
        if configured["pc_projected_loss"] != "none":
            objective = "overfit_pctcfm_projected"
        elif configured["pc_transition_loss"] != "none":
            objective = "overfit_pctcfm_transition_distribution"
        elif configured["pc_continuous_loss"] != "none":
            objective = "overfit_pctcfm_continuous_distribution"
        else:
            objective = "overfit_pctcfm_margin"
        hard_keys = ("overfit_pctcfm_hard_disagreement", "overfit_pctcfm_hard_transition_mismatch")
        row = {
            "variant": variant,
            "steps": len(history),
            "objective": objective,
            "objective_start": first[objective], "objective_end": last[objective],
            "objective_decreased": last[objective] < first[objective],
            "hard_disagreement_gain": first[hard_keys[0]] - last[hard_keys[0]],
            "hard_transition_gain": first[hard_keys[1]] - last[hard_keys[1]],
            "hard_behavior_changed": any(abs(last[key] - first[key]) > 1e-8 for key in hard_keys),
            "valid_hard_disagreement_gain": first["valid_pctcfm_hard_disagreement"] - last["valid_pctcfm_hard_disagreement"],
            "valid_hard_transition_gain": first["valid_pctcfm_hard_transition_mismatch"] - last["valid_pctcfm_hard_transition_mismatch"],
            "finite": all(value == value and abs(value) != float("inf") for entry in history for value in entry.values() if isinstance(value, (int, float))),
            "target_gradient_ratio": calibration["target_total_auxiliary_ratio"],
            "median_realized_gradient_ratio": statistics.median(
                entry["train_pctcfm_to_cfm_grad_ratio"] for entry in history
            ),
        }
        row["realized_to_target_ratio"] = row["median_realized_gradient_ratio"] / row["target_gradient_ratio"]
        row["mechanism_gate"] = row["objective_decreased"] and row["hard_behavior_changed"] and row["finite"]
        row["validation_hard_improved"] = (
            row["valid_hard_disagreement_gain"] + row["valid_hard_transition_gain"] > 0
        )
        row["preliminary_gate"] = row["mechanism_gate"]
        rows.append(row)
    result = {
        "status": "completed",
        "variants": rows,
        "all_preliminary_gates_pass": bool(rows) and all(row["mechanism_gate"] for row in rows),
        "all_mechanism_gates_pass": bool(rows) and all(row["mechanism_gate"] for row in rows),
        "all_validation_hard_gates_pass": bool(rows) and all(row["validation_hard_improved"] for row in rows),
        "interpretation": "mechanism gate tests train-32 controllability; valid-16 hard behavior is reported separately and is not a Stage-3 success claim",
    }
    (args.root / "tiny_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
