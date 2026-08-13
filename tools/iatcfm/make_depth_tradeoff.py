#!/usr/bin/env python3
"""Build the K=0/2/4/8 operating-point table and publication-ready figure."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEPTH = {"C1_FULL_TCFM": 0, "R1_IA2": 2, "R2_IA4": 4, "R3_IA8": 8}
METRICS = ("future_mel_motion_error", "future_mel_curvature_error", "future_energy_movement_error",
           "boundary_mel_motion_error", "boundary_mfcc_jump", "wavlm_cosine_similarity", "wer", "cer")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    p = args.project
    rollout = defaultdict(dict)
    for root in (p / "outputs/iatcfm/scale_l_rollout", p / "outputs/iatcfm/supplement_rollout/core"):
        for path in root.rglob("summary.json"):
            payload = json.loads(path.read_text())
            system = payload.get("system")
            if system not in DEPTH:
                continue
            data_split = "test_clean" if "test_clean" in path.parts else "test_other"
            rollout[(data_split, system, int(payload["seed"]))] = {
                "continuous_rollout_trajectory": payload["candidate"]["rollout_trajectory"],
                "quantized_rollout_trajectory": payload["candidate_quantized"]["rollout_trajectory"],
            }
    decoded = defaultdict(list)
    for root in (p / "outputs/iatcfm/scale_l_decoded", p / "outputs/iatcfm/supplement_decoded/core"):
        for path in root.rglob("per_sample_metrics.csv"):
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    if row["method"] not in DEPTH:
                        continue
                    proto = "oracle_semantic" if row["conditioning_protocol"] == "fixed_future_semantics" else "open_ended"
                    data_split = "test_clean" if "test_clean" in row["dataset_split"] else "test_other"
                    decoded[(proto, data_split, row["method"], int(row["training_seed"]))].append(row)
    rows = []
    for proto in ("oracle_semantic", "open_ended"):
        for data_split in ("test_clean", "test_other"):
            raw = {}
            for system, depth in DEPTH.items():
                seed_metrics = []
                for seed in (42, 1234, 2026):
                    values = decoded[(proto, data_split, system, seed)]
                    if not values:
                        raise ValueError(f"missing decoded {proto}/{data_split}/{system}/{seed}")
                    item = {metric: float(np.mean([float(row[metric]) for row in values if row.get(metric, "")])) for metric in METRICS}
                    item.update(rollout[(data_split, system, seed)])
                    seed_metrics.append(item)
                raw[system] = {metric: float(np.mean([item[metric] for item in seed_metrics])) for metric in seed_metrics[0]}
            base = raw["C1_FULL_TCFM"]
            for system, depth in sorted(DEPTH.items(), key=lambda item: item[1]):
                row = {"protocol": proto, "split": data_split, "system": system, "K": depth}
                for metric, value in raw[system].items():
                    row[metric] = value
                    row[f"{metric}_relative_to_K0_percent"] = 100 * (value / base[metric] - 1) if base[metric] else None
                rows.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "depth_tradeoff.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for axis, proto, data_split in zip(axes.flat, ("oracle_semantic", "oracle_semantic", "open_ended", "open_ended"),
                                        ("test_clean", "test_other", "test_clean", "test_other")):
        selected = [row for row in rows if row["protocol"] == proto and row["split"] == data_split]
        x = [row["K"] for row in selected]
        for metric, label in (("continuous_rollout_trajectory", "continuous rollout"),
                              ("quantized_rollout_trajectory", "quantized rollout"),
                              ("future_mel_motion_error", "decoded mel motion"),
                              ("future_energy_movement_error", "decoded energy")):
            axis.plot(x, [row[f"{metric}_relative_to_K0_percent"] for row in selected], marker="o", label=label)
        axis.axhline(0, color="black", linewidth=0.7); axis.set_title(f"{proto} / {data_split}")
        axis.set_ylabel("change vs K=0 (%) — lower is better"); axis.set_xticks(x)
    axes[-1, 0].set_xlabel("rollout depth K"); axes[-1, 1].set_xlabel("rollout depth K")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4); fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(args.output_dir / "depth_tradeoff.png", dpi=200)
    payload = {"status": "completed", "rows": len(rows), "systems": DEPTH,
               "note": "K=4 is a prespecified depth ablation; K=2 remains the primary method."}
    (args.output_dir / "depth_tradeoff.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
