#!/usr/bin/env python3
"""Create final IA-TCFM decoded core and robustness matrices."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path


SEEDS = (42, 1234, 2026)
COUNTS = {"test_clean": 859, "test_other": 784}


def checkpoint(project: Path, system: str, seed: int, step: int = 20000) -> Path:
    old = {"C0_FULL_CFM", "C1_FULL_TCFM", "R1_IA2", "R3_IA8"}
    root = project / "outputs/iatcfm" / ("scale_l" if system in old else "supplement_scale_l")
    path = root / system / f"seed_{seed}/checkpoints/step_{step:06d}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def add_chunks(rows, *, suite, protocol, system, seed, split, manifest, ckpt,
               output_root, count, chunk_size, samples=1, inference_seed=1729,
               prefix=3.0, future=5.0, solver="euler", ode_steps=32, step=20000):
    for offset in range(0, count, chunk_size):
        rows.append({
            "task_id": len(rows), "suite": suite, "protocol": protocol,
            "system": system, "training_seed": seed, "checkpoint_step": step,
            "split": split, "manifest": str(manifest.resolve()), "checkpoint": str(ckpt),
            "output_root": str(output_root.resolve()), "offset": offset,
            "limit": min(chunk_size, count - offset), "samples_per_prompt": samples,
            "inference_seed": inference_seed, "prefix_sec": prefix, "future_sec": future,
            "solver": solver, "ode_steps": ode_steps,
        })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--suite", choices=("core", "robustness"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()
    p = args.project.resolve()
    rows = []
    if args.suite == "core":
        for protocol in ("oracle_semantic", "open_ended"):
            for system in ("R2_IA4", "R1_IA2_SHARED", "R3_IA8_SHARED"):
                for seed in SEEDS:
                    for split, count in COUNTS.items():
                        add_chunks(
                            rows, suite="core", protocol=protocol, system=system, seed=seed,
                            split=split, manifest=p / f"data/manifests/iatcfm_scale_l_{split}.jsonl",
                            ckpt=checkpoint(p, system, seed),
                            output_root=p / "outputs/iatcfm/supplement_decoded/core",
                            count=count, chunk_size=args.chunk_size,
                        )
    else:
        systems = ("C1_FULL_TCFM", "R1_IA2", "R2_IA4", "R3_IA8")
        for system in systems:
            for seed in SEEDS:
                for split in COUNTS:
                    add_chunks(
                        rows, suite="extra_draws", protocol="open_ended", system=system,
                        seed=seed, split=split,
                        manifest=p / f"data/manifests/iatcfm_extra_draws_{split}.jsonl",
                        ckpt=checkpoint(p, system, seed),
                        output_root=p / "outputs/iatcfm/supplement_decoded/extra_draws",
                        count=256, chunk_size=args.chunk_size, samples=2,
                        inference_seed=9187,
                    )
                for split in COUNTS:
                    add_chunks(
                        rows, suite="long_10s", protocol="open_ended", system=system,
                        seed=seed, split=split,
                        manifest=p / f"data/manifests/iatcfm_long_10s_{split}.jsonl",
                        ckpt=checkpoint(p, system, seed),
                        output_root=p / "outputs/iatcfm/supplement_decoded/long_10s",
                        count=128, chunk_size=args.chunk_size, inference_seed=1729,
                        prefix=3.0, future=10.0,
                    )
                for step in (1000, 2000, 5000, 10000, 20000):
                    add_chunks(
                        rows, suite="learning_curve", protocol="oracle_semantic", system=system,
                        seed=seed, split="dev_audit",
                        manifest=p / "data/manifests/catcfm_dev_audit.jsonl",
                        ckpt=checkpoint(p, system, seed, step),
                        output_root=p / "outputs/iatcfm/supplement_decoded/learning_curve",
                        count=128, chunk_size=args.chunk_size, step=step,
                    )
    if not rows:
        raise RuntimeError("empty decoded job matrix")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tsv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    os.replace(temporary, args.output)
    metadata = {"status": "ready", "suite": args.suite, "tasks": len(rows),
                "expected_generations": sum(int(row["limit"]) * int(row["samples_per_prompt"]) for row in rows)}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
