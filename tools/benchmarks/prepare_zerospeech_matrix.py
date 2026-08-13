"""Create ZeroSpeech q0 score and official-finalization job matrices."""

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
SEEDS = (42, 1234, 2026)
SUBSETS = ("lexical_dev", "lexical_test", "syntactic_dev", "syntactic_test")


def count_rows(path):
    with open(path, newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def write_tsv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("base", "main", "full"), required=True)
    parser.add_argument("--manifest_dir", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--experiment_dir", required=True)
    parser.add_argument("--score_output", required=True)
    parser.add_argument("--finalize_output", required=True)
    parser.add_argument("--chunk_size", type=int, default=2000)
    args = parser.parse_args()
    experiment = Path(args.experiment_dir).resolve()
    if args.scope == "base":
        systems = (("base", 0, "-"),)
        root = experiment / "external_benchmarks/official/zerospeech"
    else:
        systems = []
        runs = experiment / f"runs_{args.scope}"
        for system in CAPACITY_SYSTEMS:
            for seed in SEEDS:
                checkpoint = runs / system / f"seed_{seed}/checkpoints/best_valid_total.pt"
                systems.append((system, seed, checkpoint))
        root = experiment / "external_benchmarks" / args.scope / "zerospeech"
    score_rows = []
    finalize_rows = []
    for system, seed, checkpoint in systems:
        score_root = root / system / f"seed_{seed}"
        for subset in SUBSETS:
            manifest = Path(args.manifest_dir) / f"{subset}.csv"
            total = count_rows(manifest)
            for chunk in range(math.ceil(total / args.chunk_size)):
                score_rows.append(
                    {
                        "mode": "score",
                        "system": system,
                        "seed": seed,
                        "checkpoint": checkpoint,
                        "manifest": manifest.resolve(),
                        "audio_root": Path(args.audio_root).resolve(),
                        "output_dir": score_root / subset / "chunks" / f"chunk_{chunk}",
                        "offset": chunk * args.chunk_size,
                        "limit": args.chunk_size,
                    }
                )
        finalize_rows.append(
            {
                "system": system,
                "seed": seed,
                "score_root": score_root,
                "submission_dir": score_root / "submission",
            }
        )
    write_tsv(args.score_output, score_rows)
    write_tsv(args.finalize_output, finalize_rows)
    print(f"wrote score_tasks={len(score_rows)} finalize_tasks={len(finalize_rows)}")


if __name__ == "__main__":
    main()
