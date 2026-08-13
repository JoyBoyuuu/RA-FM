import argparse
import csv
import json
import math
from pathlib import Path


TRAJECTORY_METRICS = (
    "valid_motion",
    "valid_curvature",
    "valid_direction",
    "valid_boundary",
)


def load_summary(path):
    with open(path) as handle:
        return json.load(handle)


def indexed_history(payload):
    return {int(row["step"]): row for row in payload["history"]}


def mean(values):
    return sum(values) / len(values)


def standard_deviation(values):
    center = mean(values)
    return math.sqrt(mean([(value - center) ** 2 for value in values]))


def relative_improvement(earlier, later):
    return (earlier - later) / max(abs(earlier), 1e-12)


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--cfm_tolerance", type=float, default=0.005)
    parser.add_argument("--budget_threshold", type=float, default=0.01)
    args = parser.parse_args()

    cfm_payload = load_summary(args.training_root / "cfm" / "summary.json")
    cfm_history = indexed_history(cfm_payload)
    candidate_histories = {}
    sampling_trace_matches = {}
    comparison_runs = [args.training_root / "cfm_drift"] + sorted(
        args.training_root.glob("tcfm_scale_*")
    )
    for directory in comparison_runs:
        payload = load_summary(directory / "summary.json")
        sampling_trace_matches[directory.name] = (
            payload.get("sampling_trace") == cfm_payload.get("sampling_trace")
        )
    if not all(sampling_trace_matches.values()):
        mismatches = [name for name, matched in sampling_trace_matches.items() if not matched]
        raise RuntimeError(f"matched stochastic traces failed for: {mismatches}")
    for directory in sorted(args.training_root.glob("tcfm_scale_*")):
        candidate_histories[directory.name] = indexed_history(
            load_summary(directory / "summary.json")
        )
    if not candidate_histories:
        raise ValueError(f"no TCFM scale runs found under {args.training_root}")

    rows = []
    for run_name, history in candidate_histories.items():
        scale = float(run_name.removeprefix("tcfm_scale_").replace("p", "."))
        for step, row in sorted(history.items()):
            if step not in cfm_history:
                raise ValueError(f"CFM is missing matched step {step}")
            cfm_reference = float(cfm_history[step]["valid_cfm"])
            candidate_cfm = float(row["valid_cfm"])
            cfm_relative_change = (candidate_cfm - cfm_reference) / max(abs(cfm_reference), 1e-12)
            rows.append(
                {
                    "run_name": run_name,
                    "scale": scale,
                    "step": step,
                    "checkpoint": str(args.training_root / run_name / f"step_{step:06d}.pt"),
                    "matched_cfm": cfm_reference,
                    "valid_cfm": candidate_cfm,
                    "cfm_relative_change": cfm_relative_change,
                    "cfm_constraint_pass": cfm_relative_change <= args.cfm_tolerance,
                    **{metric: float(row[metric]) for metric in TRAJECTORY_METRICS},
                }
            )

    normalization = {}
    for metric in TRAJECTORY_METRICS:
        values = [row[metric] for row in rows]
        normalization[metric] = {
            "mean": mean(values),
            "std": standard_deviation(values),
        }
    for row in rows:
        score = 0.0
        for metric in TRAJECTORY_METRICS:
            stats = normalization[metric]
            z_value = (row[metric] - stats["mean"]) / max(stats["std"], 1e-12)
            row[f"z_{metric.removeprefix('valid_')}"] = z_value
            score += z_value
        row["trajectory_z_sum"] = score

    eligible = [row for row in rows if row["cfm_constraint_pass"]]
    if not eligible:
        raise RuntimeError("no TCFM checkpoint satisfies the pre-registered CFM constraint")
    eligible.sort(key=lambda row: (round(row["trajectory_z_sum"], 4), row["scale"], row["step"]))
    selected = eligible[0]

    selected_history = candidate_histories[selected["run_name"]]
    required_steps = (800, 1000)
    budget_available = all(step in cfm_history and step in selected_history for step in required_steps)
    budget = {"available": budget_available, "extend_to_2000": False}
    if budget_available:
        cfm_improvement = relative_improvement(
            float(cfm_history[800]["valid_cfm"]),
            float(cfm_history[1000]["valid_cfm"]),
        )
        trajectory_800 = sum(float(selected_history[800][metric]) for metric in TRAJECTORY_METRICS)
        trajectory_1000 = sum(float(selected_history[1000][metric]) for metric in TRAJECTORY_METRICS)
        trajectory_improvement = relative_improvement(trajectory_800, trajectory_1000)
        budget.update(
            {
                "cfm_improvement_800_to_1000": cfm_improvement,
                "trajectory_improvement_800_to_1000": trajectory_improvement,
                "extend_to_2000": (
                    cfm_improvement > args.budget_threshold
                    and trajectory_improvement > args.budget_threshold
                ),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "pilot_candidates.csv", rows)
    result = {
        "selection_rule": "minimum equal-weight trajectory z-sum subject to matched CFM <= +0.5%",
        "sampling_trace_matches": sampling_trace_matches,
        "normalization": normalization,
        "selected": selected,
        "budget_decision": budget,
    }
    with open(args.output_dir / "pilot_selection.json", "w") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)

    with open(args.output_dir / "PILOT_SELECTION.md", "w") as handle:
        handle.write("# TCFM v2 Dev-Only Pilot Selection\n\n")
        handle.write("No test-set metric was read by this selector.\n\n")
        handle.write(f"- Matched stochastic traces: `{all(sampling_trace_matches.values())}`\n")
        handle.write(f"- Selected scale: `{selected['scale']}`\n")
        handle.write(f"- Selected step: `{selected['step']}`\n")
        handle.write(f"- Checkpoint: `{selected['checkpoint']}`\n")
        handle.write(f"- Dev CFM relative change: `{selected['cfm_relative_change']:.6%}`\n")
        handle.write(f"- Trajectory z-score sum: `{selected['trajectory_z_sum']:.6f}`\n")
        if budget_available:
            handle.write(
                f"- CFM improvement, 800 to 1000: `{budget['cfm_improvement_800_to_1000']:.6%}`\n"
            )
            handle.write(
                f"- Trajectory improvement, 800 to 1000: `{budget['trajectory_improvement_800_to_1000']:.6%}`\n"
            )
            handle.write(f"- Extend all methods to 2000: `{budget['extend_to_2000']}`\n")

    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
