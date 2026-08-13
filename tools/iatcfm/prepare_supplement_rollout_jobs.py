#!/usr/bin/env python3
"""Create actual-rollout matrices for core, solver, learning and long-horizon tests."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from tools.iatcfm.prepare_supplement_decoded_jobs import checkpoint


SEEDS = (42, 1234, 2026)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--suite", choices=("core", "robustness"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p = args.project.resolve()
    rows = []

    def add(suite, system, seed, manifest, output, control, candidate, *,
            limit=0, solver="euler", ode_steps=32, prefix=3.0, future=5.0, step=20000):
        rows.append({
            "task_id": len(rows), "suite": suite, "system": system, "seed": seed,
            "checkpoint_step": step, "manifest": str(manifest.resolve()),
            "control": str(control), "candidate": str(candidate),
            "output_dir": str(output.resolve()), "limit": limit,
            "solver": solver, "ode_steps": ode_steps,
            "prefix_sec": prefix, "future_sec": future,
        })

    if args.suite == "core":
        for system in ("R2_IA4", "R1_IA2_SHARED", "R3_IA8_SHARED"):
            for seed in SEEDS:
                for split in ("test_clean", "test_other"):
                    add(
                        "core", system, seed,
                        p / f"data/manifests/iatcfm_scale_l_{split}.jsonl",
                        p / f"outputs/iatcfm/supplement_rollout/core/{split}/{system}/seed_{seed}",
                        checkpoint(p, "C1_FULL_TCFM", seed), checkpoint(p, system, seed),
                    )
    else:
        systems = ("C1_FULL_TCFM", "R1_IA2", "R2_IA4", "R3_IA8")
        for system in systems:
            for seed in SEEDS:
                control_system = "C0_FULL_CFM" if system == "C1_FULL_TCFM" else "C1_FULL_TCFM"
                for solver, ode_steps in (("euler", 16), ("euler", 64), ("midpoint", 32), ("heun", 32)):
                    label = f"{solver}_{ode_steps}"
                    add(
                        "solver", system, seed, p / "data/manifests/catcfm_dev_audit.jsonl",
                        p / f"outputs/iatcfm/supplement_rollout/solver/{label}/{system}/seed_{seed}",
                        checkpoint(p, control_system, seed), checkpoint(p, system, seed),
                        limit=128, solver=solver, ode_steps=ode_steps,
                    )
                for step in (1000, 2000, 5000, 10000, 20000):
                    add(
                        "learning_curve", system, seed, p / "data/manifests/catcfm_dev_audit.jsonl",
                        p / f"outputs/iatcfm/supplement_rollout/learning_curve/step_{step}/{system}/seed_{seed}",
                        checkpoint(p, control_system, seed, step), checkpoint(p, system, seed, step),
                        limit=128, step=step,
                    )
                for split in ("test_clean", "test_other"):
                    add(
                        "long_10s", system, seed, p / f"data/manifests/iatcfm_long_10s_{split}.jsonl",
                        p / f"outputs/iatcfm/supplement_rollout/long_10s/{split}/{system}/seed_{seed}",
                        checkpoint(p, control_system, seed), checkpoint(p, system, seed),
                        limit=128, prefix=3.0, future=10.0,
                    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tsv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    os.replace(temporary, args.output)
    metadata = {"status": "ready", "suite": args.suite, "tasks": len(rows)}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
