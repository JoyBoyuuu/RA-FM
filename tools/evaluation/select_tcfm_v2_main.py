import argparse
import csv
import json
import math
from pathlib import Path


SEEDS = (42, 1234, 2026)
TRAJECTORY_METRICS = (
    "valid_motion",
    "valid_curvature",
    "valid_direction",
    "valid_boundary",
)


def load(path):
    with open(path) as handle:
        return json.load(handle)


def history(payload):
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

    payloads = {}
    histories = {}
    max_steps = set()
    trace_checks = {}
    for seed in SEEDS:
        seed_root = args.training_root / f"seed_{seed}"
        for method in ("cfm", "cfm_drift", "tcfm"):
            payload = load(seed_root / method / "summary.json")
            payloads[(seed, method)] = payload
            histories[(seed, method)] = history(payload)
            max_steps.add(max(histories[(seed, method)]))
        cfm_trace = payloads[(seed, "cfm")].get("sampling_trace")
        for method in ("cfm_drift", "tcfm"):
            trace_checks[f"seed_{seed}_{method}"] = (
                payloads[(seed, method)].get("sampling_trace") == cfm_trace
            )
    if len(max_steps) != 1:
        raise RuntimeError(f"methods do not share one training budget: {sorted(max_steps)}")
    if not all(trace_checks.values()):
        raise RuntimeError(f"matched stochastic trace failure: {trace_checks}")
    final_step = max_steps.pop()

    tcfm_rows = []
    for seed in SEEDS:
        cfm = histories[(seed, "cfm")]
        for step, row in sorted(histories[(seed, "tcfm")].items()):
            matched_cfm = float(cfm[step]["valid_cfm"])
            candidate_cfm = float(row["valid_cfm"])
            relative = (candidate_cfm - matched_cfm) / max(abs(matched_cfm), 1e-12)
            tcfm_rows.append(
                {
                    "seed": seed,
                    "method": "tcfm",
                    "step": step,
                    "checkpoint": str(
                        args.training_root / f"seed_{seed}" / "tcfm" / f"step_{step:06d}.pt"
                    ),
                    "matched_cfm": matched_cfm,
                    "valid_cfm": candidate_cfm,
                    "cfm_relative_change": relative,
                    "cfm_constraint_pass": relative <= args.cfm_tolerance,
                    **{metric: float(row[metric]) for metric in TRAJECTORY_METRICS},
                }
            )

    normalization = {}
    for metric in TRAJECTORY_METRICS:
        values = [row[metric] for row in tcfm_rows]
        normalization[metric] = {
            "mean": mean(values),
            "std": standard_deviation(values),
        }
    for row in tcfm_rows:
        score = 0.0
        for metric in TRAJECTORY_METRICS:
            stats = normalization[metric]
            z_value = (row[metric] - stats["mean"]) / max(stats["std"], 1e-12)
            row[f"z_{metric.removeprefix('valid_')}"] = z_value
            score += z_value
        row["trajectory_z_sum"] = score

    selections = []
    top_three = []
    for seed in SEEDS:
        seed_root = args.training_root / f"seed_{seed}"
        for method in ("cfm", "cfm_drift"):
            candidates = list(histories[(seed, method)].values())
            candidates.sort(key=lambda row: (float(row["valid_cfm"]), int(row["step"])))
            for rank, row in enumerate(candidates[:3], start=1):
                record = {
                    "seed": seed,
                    "method": method,
                    "rank": rank,
                    "step": int(row["step"]),
                    "checkpoint": str(seed_root / method / f"step_{int(row['step']):06d}.pt"),
                    "selection_score": float(row["valid_cfm"]),
                    "final_step": final_step,
                }
                top_three.append(record)
                if rank == 1:
                    selections.append(record.copy())

        candidates = [
            row for row in tcfm_rows if row["seed"] == seed and row["cfm_constraint_pass"]
        ]
        if not candidates:
            raise RuntimeError(f"seed {seed} has no eligible TCFM checkpoint")
        candidates.sort(key=lambda row: (round(row["trajectory_z_sum"], 4), row["step"]))
        for rank, row in enumerate(candidates[:3], start=1):
            record = {
                "seed": seed,
                "method": "tcfm",
                "rank": rank,
                "step": row["step"],
                "checkpoint": row["checkpoint"],
                "selection_score": row["trajectory_z_sum"],
                "cfm_relative_change": row["cfm_relative_change"],
                "final_step": final_step,
            }
            top_three.append(record)
            if rank == 1:
                selections.append(record.copy())

    budget = {"current_budget": final_step, "extend_to_3000": False, "available": final_step >= 2000}
    if final_step >= 2000:
        cfm = histories[(42, "cfm")]
        tcfm = histories[(42, "tcfm")]
        cfm_improvement = relative_improvement(
            float(cfm[1600]["valid_cfm"]), float(cfm[2000]["valid_cfm"])
        )
        trajectory_1600 = sum(float(tcfm[1600][metric]) for metric in TRAJECTORY_METRICS)
        trajectory_2000 = sum(float(tcfm[2000][metric]) for metric in TRAJECTORY_METRICS)
        trajectory_improvement = relative_improvement(trajectory_1600, trajectory_2000)
        budget.update(
            {
                "cfm_improvement_1600_to_2000": cfm_improvement,
                "trajectory_improvement_1600_to_2000": trajectory_improvement,
                "extend_to_3000": (
                    cfm_improvement > args.budget_threshold
                    and trajectory_improvement > args.budget_threshold
                ),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "tcfm_checkpoint_candidates.csv", tcfm_rows)
    write_csv(args.output_dir / "top_three_checkpoints.csv", top_three)
    write_csv(args.output_dir / "selected_checkpoints.csv", selections)
    result = {
        "training_budget": final_step,
        "trace_checks": trace_checks,
        "normalization": normalization,
        "selected": selections,
        "top_three": top_three,
        "budget_decision": budget,
    }
    with open(args.output_dir / "selected_checkpoints.json", "w") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)

    with open(args.output_dir / "MAIN_CHECKPOINT_SELECTION.md", "w") as handle:
        handle.write("# TCFM v2 Main Checkpoint Selection\n\n")
        handle.write("No test metric was read by this selector.\n\n")
        handle.write(f"- Common training budget: `{final_step}` updates\n")
        handle.write(f"- Matched stochastic traces: `{all(trace_checks.values())}`\n")
        handle.write(f"- Extend to 3000 updates: `{budget['extend_to_3000']}`\n\n")
        handle.write("| Seed | Method | Selected step | Score |\n")
        handle.write("|---:|---|---:|---:|\n")
        for row in selections:
            handle.write(
                f"| {row['seed']} | {row['method']} | {row['step']} | {row['selection_score']:.6f} |\n"
            )

    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
