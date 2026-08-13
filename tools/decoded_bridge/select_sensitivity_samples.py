#!/usr/bin/env python3
"""Select a deterministic difficulty-stratified decoder-sensitivity subset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def robust_z(values: np.ndarray) -> np.ndarray:
    median = np.median(values)
    scale = np.median(np.abs(values - median)) * 1.4826
    if scale <= 1e-12:
        scale = values.std() or 1.0
    return (values - median) / scale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    with args.input.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    metrics = (
        "wavlm_embedding_distance",
        "boundary_mfcc_transition_error",
        "boundary_mel_motion_error",
    )
    values = np.asarray([[float(row[metric]) for metric in metrics] for row in rows])
    score = np.mean(np.column_stack([robust_z(values[:, index]) for index in range(values.shape[1])]), axis=1)
    order = np.argsort(score)
    quartiles = np.array_split(order, 4)
    rng = np.random.default_rng(args.seed)
    base = args.count // 4
    remainder = args.count % 4
    selected = []
    for quartile, indices in enumerate(quartiles):
        take = base + (1 if quartile < remainder else 0)
        chosen = np.sort(rng.choice(indices, size=min(take, len(indices)), replace=False))
        for index in chosen:
            selected.append(
                {
                    "sample_id": rows[index]["prompt_id"],
                    "source_sample_id": rows[index]["sample_id"],
                    "difficulty_score": float(score[index]),
                    "difficulty_quartile": quartile + 1,
                    **{metric: float(rows[index][metric]) for metric in metrics},
                }
            )
    selected.sort(key=lambda row: row["sample_id"])
    payload = {
        "source": str(args.input.resolve()),
        "count": len(selected),
        "seed": args.seed,
        "stratification_metrics": list(metrics),
        "records": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps({"output": str(args.output), "count": len(selected)}, indent=2))


if __name__ == "__main__":
    main()
