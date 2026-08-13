#!/usr/bin/env python3
"""Summarize the locked IA-TCFM dev-audit mechanism gate."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


PRIMARY = (
    "rollout_trajectory",
    "rollout_boundary",
    "rollout_endpoint_mse",
    "rollout_long_range_drift",
)


def delta(candidate: float, control: float) -> float:
    return 100.0 * (candidate / control - 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-systems", type=int, default=6)
    parser.add_argument("--require-quantized-primary", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.input_root.rglob("summary.json"))
    expected = args.expected_systems * 3 * 2
    if len(paths) != expected:
        raise ValueError(f"expected {expected} audit summaries, found {len(paths)}")

    rows = []
    for path in paths:
        payload = json.loads(path.read_text())
        kind = path.parent.name
        row = {
            "system": payload["system"],
            "seed": int(payload["seed"]),
            "kind": kind,
            "step": int(payload["step"]),
            "examples": int(payload["examples"]),
            "continuous": {
                key: delta(payload["candidate"][key], payload["control"][key])
                for key in PRIMARY
            },
            "quantized": {
                key: delta(
                    payload["candidate_quantized"][key],
                    payload["control_quantized"][key],
                )
                for key in PRIMARY
            },
            "code_agreement_delta": (
                payload["hard_target_mediator"]["candidate"]["code"]["target_agreement"]
                - payload["hard_target_mediator"]["control"]["code"]["target_agreement"]
            ),
            "transition_agreement_delta": (
                payload["hard_target_mediator"]["candidate"]["transition"]["target_agreement"]
                - payload["hard_target_mediator"]["control"]["transition"]["target_agreement"]
            ),
            "summary_path": str(path.resolve()),
        }
        if row["examples"] != 128:
            raise ValueError(f"audit is not complete: {path} has {row['examples']} examples")
        values = [*row["continuous"].values(), *row["quantized"].values()]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"non-finite audit metric in {path}")
        rows.append(row)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["system"], row["kind"])].append(row)
    if len(groups) != args.expected_systems * 2 or any(
        len(values) != 3 for values in groups.values()
    ):
        raise ValueError("incomplete system/kind/seed grid")

    systems = {}
    for (system, kind), values in sorted(groups.items()):
        continuous_all_seed = {
            metric: all(row["continuous"][metric] < 0 for row in values)
            for metric in PRIMARY
        }
        quantized_all_seed = {
            metric: all(row["quantized"][metric] < 0 for row in values)
            for metric in PRIMARY
        }
        systems.setdefault(system, {})[kind] = {
            "steps": {str(row["seed"]): row["step"] for row in values},
            "continuous_delta_percent_median": {
                metric: statistics.median(row["continuous"][metric] for row in values)
                for metric in PRIMARY
            },
            "quantized_delta_percent_median": {
                metric: statistics.median(row["quantized"][metric] for row in values)
                for metric in PRIMARY
            },
            "continuous_all_seeds_improve": continuous_all_seed,
            "quantized_all_seeds_improve": quantized_all_seed,
            "mechanism_gate_pass": all(continuous_all_seed.values()),
            "quantized_support": any(quantized_all_seed.values()),
        }

    ia_systems = [system for system in systems if system.startswith("R")]
    decoded_candidates = [
        system for system in ia_systems
        if systems[system]["selected"]["mechanism_gate_pass"]
        and (
            not args.require_quantized_primary
            or (
                systems[system]["selected"]["quantized_all_seeds_improve"]["rollout_trajectory"]
                and systems[system]["selected"]["quantized_all_seeds_improve"]["rollout_endpoint_mse"]
            )
        )
    ]
    payload = {
        "status": "completed",
        "split": "speaker-disjoint dev-audit",
        "examples_per_evaluation": 128,
        "primary_metrics": list(PRIMARY),
        "gate_rule": "all four actual-rollout metrics improve in all three seeds",
        "quantized_primary_required": args.require_quantized_primary,
        "hard_rvq_role": "mediator only; exact target-code agreement is not a gate",
        "systems": systems,
        "decoded_candidates": decoded_candidates,
        "decoded_stage_recommended": bool(decoded_candidates),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(args.output)
    print(json.dumps({"decoded_candidates": decoded_candidates}, indent=2))


if __name__ == "__main__":
    main()
