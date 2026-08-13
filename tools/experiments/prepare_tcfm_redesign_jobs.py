"""Create deterministic Slurm evaluation manifests for the TCFM redesign."""

import argparse
import csv
import math
from pathlib import Path

import yaml


SYSTEMS = [
    "base",
    "cfm_full_flowhead",
    "tcfm_adapter",
    "tcfm_full_flowhead",
    "tcfm_last1",
    "tcfm_last2",
    "tcfm_last2_ce_only",
    "tcfm_last4",
    "tcfm_full_transformer",
]


def row_count(path):
    with open(path, newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["smoke", "main", "full"], required=True)
    parser.add_argument("--preset_config", required=True)
    parser.add_argument("--selected_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk_size", type=int, default=50)
    args = parser.parse_args()
    with open(args.preset_config) as handle:
        preset = yaml.safe_load(handle)[args.preset]
    seeds = preset["training_seeds"]
    inference_seeds = preset["inference_seeds"]
    requested = preset["eval_prompts_per_split"]
    selected_root = Path(args.selected_root)
    split_manifests = {
        "test_clean": selected_root / "test_clean_all_valid.csv",
        "test_other": selected_root / "test_other_all_valid.csv",
    }
    rows = []
    for protocol in ("open_ended", "oracle_semantic"):
        for system in SYSTEMS:
            training_seeds = [0] if system == "base" else seeds
            for training_seed in training_seeds:
                for inference_seed in inference_seeds:
                    for split, manifest in split_manifests.items():
                        total = row_count(manifest) if requested == "all" else min(int(requested), row_count(manifest))
                        for offset in range(0, total, args.chunk_size):
                            rows.append(
                                {
                                    "task_id": len(rows),
                                    "protocol": protocol,
                                    "system": system,
                                    "training_seed": training_seed,
                                    "inference_seed": inference_seed,
                                    "split": split,
                                    "manifest": str(manifest),
                                    "offset": offset,
                                    "limit": min(args.chunk_size, total - offset),
                                }
                            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"jobs={len(rows)} output={output}")


if __name__ == "__main__":
    main()
