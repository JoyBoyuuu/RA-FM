"""Create deterministic formal SALMon scoring and hash job matrices."""

import argparse
import csv
import math
from pathlib import Path


CAPACITY_SYSTEMS = (
    "tcfm_last1",
    "tcfm_last2",
    "tcfm_last2_ce_only",
    "tcfm_last4",
    "tcfm_full_transformer",
)
FLOWHEAD_SYSTEMS = ("cfm_full_flowhead", "tcfm_adapter", "tcfm_full_flowhead")
SEEDS = (42, 1234, 2026)


def count_rows(path):
    with open(path, newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("base", "main", "full"), required=True)
    parser.add_argument("--mode", choices=("score", "hash"), required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--experiment_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk_size", type=int, default=1600)
    args = parser.parse_args()
    experiment = Path(args.experiment_dir).resolve()
    runs = experiment / f"runs_{args.preset}"
    benchmark_root = experiment / "external_benchmarks" / args.preset
    if args.preset == "base":
        benchmark_root = experiment / "external_benchmarks" / "official"
    rows = []
    if args.mode == "score":
        total = count_rows(args.manifest)
        chunks = math.ceil(total / args.chunk_size)
        systems_and_seeds = (
            (("base", 0),)
            if args.preset == "base"
            else tuple((system, seed) for system in CAPACITY_SYSTEMS for seed in SEEDS)
        )
        for system, seed in systems_and_seeds:
            checkpoint = runs / system / f"seed_{seed}" / "checkpoints/best_valid_total.pt"
            output_root = benchmark_root / "salmon" / system / f"seed_{seed}"
            for chunk in range(chunks):
                rows.append(
                    {
                        "mode": "score",
                        "system": system,
                        "seed": seed,
                        "checkpoint": checkpoint,
                        "manifest": Path(args.manifest).resolve(),
                        "audio_root": Path(args.audio_root).resolve(),
                        "output_dir": output_root / "chunks" / f"chunk_{chunk}",
                        "offset": chunk * args.chunk_size,
                        "limit": args.chunk_size,
                    }
                )
    else:
        if args.preset == "base":
            raise ValueError("base SALMon preparation only supports score mode")
        for system in FLOWHEAD_SYSTEMS:
            for seed in SEEDS:
                checkpoint = runs / system / f"seed_{seed}" / "checkpoints/best_valid_total.pt"
                output_dir = benchmark_root / "hashes" / system / f"seed_{seed}"
                rows.append(
                    {
                        "mode": "hash",
                        "system": system,
                        "seed": seed,
                        "checkpoint": checkpoint,
                        "manifest": "-",
                        "audio_root": "-",
                        "output_dir": output_dir,
                        "offset": 0,
                        "limit": 0,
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
    print(f"wrote {len(rows)} {args.mode} tasks to {output}")


if __name__ == "__main__":
    main()
