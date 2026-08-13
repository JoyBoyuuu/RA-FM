#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch


SYSTEMS = (
    "C0_cfm",
    "C1_tcfm",
    "M1_meanvar_1pct",
    "M2_meanvar_5pct",
    "M3_meanvar_10pct",
    "E1_energy_1pct",
    "E2_energy_5pct",
    "E3_energy_10pct",
    "V1_covariance_5pct",
    "S1_swd_5pct",
    "F1_flow_energy_5pct",
)
SEEDS = (42, 1234, 2026)
PRIMARY = ("common_energy", "common_variance", "common_boundary")
INDEPENDENT_METRICS = (
    "common_mean",
    "common_variance",
    "common_covariance",
    "common_energy",
    "common_swd",
    "common_quantile",
    "common_boundary",
    "common_local",
)
GUARDRAILS = {"cfm": 0.001, "motion": 0.002, "curvature": 0.002}


def read_history(root: Path, system: str, seed: int) -> list[dict]:
    run = root / system / f"seed_{seed}"
    if not (run / "completed.json").is_file():
        raise FileNotFoundError(f"incomplete run: {run}")
    history = json.loads((run / "checkpoints/summary.json").read_text())["history"]
    if len(history) != 40 or history[-1]["step"] != 1000:
        raise ValueError(f"unexpected evaluation history: {run}")
    if not all(
        math.isfinite(value)
        for row in history
        for value in row.values()
        if isinstance(value, (int, float))
    ):
        raise ValueError(f"non-finite metric: {run}")
    return history


def relative_change(candidate: float, baseline: float) -> float:
    return (candidate - baseline) / max(abs(baseline), 1e-12)


def save_selected_checkpoint(source: Path, destination: Path, selection: dict) -> None:
    payload = torch.load(source, map_location="cpu", weights_only=False)
    for key in (
        "optimizer_state",
        "scheduler_state",
        "batch_stream_state",
        "flow_generator_state",
        "rng_state",
    ):
        payload.pop(key, None)
    payload["inference_only"] = True
    payload["common_selection"] = selection
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    histories = {
        (system, seed): read_history(args.root, system, seed)
        for system in SYSTEMS
        for seed in SEEDS
    }
    baseline_by_step = {
        seed: {row["step"]: row for row in histories[("C1_tcfm", seed)]} for seed in SEEDS
    }
    baseline_values = {
        metric: np.asarray(
            [row[f"valid_{metric}"] for seed in SEEDS for row in histories[("C1_tcfm", seed)]],
            dtype=np.float64,
        )
        for metric in PRIMARY
    }
    normalization = {
        metric: {
            "mean": float(values.mean()),
            "std": float(max(values.std(), 1e-12)),
        }
        for metric, values in baseline_values.items()
    }

    runs: dict[str, dict[str, dict]] = {system: {} for system in SYSTEMS}
    for system in SYSTEMS:
        for seed in SEEDS:
            candidates = []
            for row in histories[(system, seed)]:
                baseline = baseline_by_step[seed][row["step"]]
                score = float(
                    np.mean(
                        [
                            (row[f"valid_{metric}"] - normalization[metric]["mean"])
                            / normalization[metric]["std"]
                            for metric in PRIMARY
                        ]
                    )
                )
                deltas = {
                    metric: relative_change(row[f"valid_{metric}"], baseline[f"valid_{metric}"])
                    for metric in GUARDRAILS
                }
                admissible = system in {"C0_cfm", "C1_tcfm"} or all(
                    deltas[name] <= threshold for name, threshold in GUARDRAILS.items()
                )
                candidates.append(
                    {
                        "step": int(row["step"]),
                        "common_score": score,
                        "admissible": admissible,
                        "guardrail_relative_changes": deltas,
                        "metrics": {
                            key: float(row[f"valid_{key}"])
                            for key in (*INDEPENDENT_METRICS, "common_global", "cfm", "motion", "curvature")
                        },
                    }
                )
            admissible_rows = [row for row in candidates if row["admissible"]]
            selected = min(admissible_rows or candidates, key=lambda row: row["common_score"])
            selected = {**selected, "selection_admissible": bool(admissible_rows)}
            checkpoint_dir = args.root / system / f"seed_{seed}" / "checkpoints"
            save_selected_checkpoint(
                checkpoint_dir / f"step_{selected['step']:06d}.pt",
                checkpoint_dir / "best_valid_common_score.pt",
                selected,
            )
            selection_path = checkpoint_dir / "common_selection.json"
            temporary = selection_path.with_name(f".{selection_path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(selected, indent=2, sort_keys=True))
            os.replace(temporary, selection_path)
            runs[system][str(seed)] = selected

    go_no_go = {}
    for system in SYSTEMS[2:]:
        seed_rows = []
        all_metric_directions = {metric: [] for metric in INDEPENDENT_METRICS}
        for seed in SEEDS:
            selection = runs[system][str(seed)]
            baseline = baseline_by_step[seed][selection["step"]]
            history = histories[(system, seed)]
            ratios = [row.get("train_distribution_to_cfm_grad_ratio", 0.0) for row in history]
            nonzero_fraction = sum(ratio > 1e-12 for ratio in ratios) / len(ratios)
            calibration = json.loads(
                (
                    args.root
                    / system
                    / f"seed_{seed}"
                    / "checkpoints/gradient_calibration.json"
                ).read_text()
            )
            target = float(calibration["target_gradient_ratio"])
            realized = float(np.median(ratios))
            baseline_score = float(
                np.mean(
                    [
                        (baseline[f"valid_{metric}"] - normalization[metric]["mean"])
                        / normalization[metric]["std"]
                        for metric in PRIMARY
                    ]
                )
            )
            for metric in INDEPENDENT_METRICS:
                all_metric_directions[metric].append(
                    selection["metrics"][metric] < baseline[f"valid_{metric}"]
                )
            seed_rows.append(
                {
                    "seed": seed,
                    "selected_step": selection["step"],
                    "common_score": selection["common_score"],
                    "matched_tcfm_common_score": baseline_score,
                    "common_score_improved": selection["common_score"] < baseline_score,
                    "selection_admissible": selection["selection_admissible"],
                    "nonzero_aux_gradient_fraction": nonzero_fraction,
                    "target_gradient_ratio": target,
                    "median_realized_gradient_ratio": realized,
                    "realized_to_target": realized / target,
                }
            )
        improved_metrics = [
            metric for metric, directions in all_metric_directions.items() if all(directions)
        ]
        common_direction = all(row["common_score_improved"] for row in seed_rows)
        passed = (
            all(row["selection_admissible"] for row in seed_rows)
            and all(row["nonzero_aux_gradient_fraction"] > 0.95 for row in seed_rows)
            and all(0.5 <= row["realized_to_target"] <= 2.0 for row in seed_rows)
            and common_direction
            and len(improved_metrics) >= 2
        )
        go_no_go[system] = {
            "passed": passed,
            "same_direction_all_seeds": common_direction,
            "metrics_improved_all_seeds": improved_metrics,
            "seed_results": seed_rows,
        }

    family_best = {}
    for family, members in {
        "meanvar": ("M1_meanvar_1pct", "M2_meanvar_5pct", "M3_meanvar_10pct"),
        "energy": ("E1_energy_1pct", "E2_energy_5pct", "E3_energy_10pct"),
    }.items():
        family_best[family] = min(
            members,
            key=lambda system: np.mean(
                [runs[system][str(seed)]["common_score"] for seed in SEEDS]
            ),
        )
    flow_better_than_energy = np.mean(
        [runs["F1_flow_energy_5pct"][str(seed)]["common_score"] for seed in SEEDS]
    ) < np.mean([runs[family_best["energy"]][str(seed)]["common_score"] for seed in SEEDS])
    decoded_candidates = ["C0_cfm", "C1_tcfm", family_best["meanvar"], family_best["energy"]]
    if flow_better_than_energy:
        decoded_candidates.append("F1_flow_energy_5pct")

    report = {
        "status": "completed",
        "protocol": {
            "primary_metrics": list(PRIMARY),
            "score": "mean z-score using Pointwise TCFM validation trajectories",
            "guardrail_max_relative_degradation": GUARDRAILS,
            "go_no_go": ">95% nonzero aux gradients; realized/target in [0.5,2]; all seeds same common-score direction; >=2 independent metrics improve for all seeds; all selected checkpoints pass guardrails",
        },
        "normalization": normalization,
        "runs": runs,
        "go_no_go": go_no_go,
        "family_best": family_best,
        "flow_better_than_best_energy": bool(flow_better_than_energy),
        "decoded_candidates": decoded_candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True))
    os.replace(temporary, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
