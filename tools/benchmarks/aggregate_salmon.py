"""Aggregate official SALMon positive/negative semantic likelihood pairs."""

import argparse
import csv
import json
import math
from pathlib import Path


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def accuracy(rows):
    valid = [row for row in rows if row["valid"]]
    return sum(row["correct"] for row in valid) / len(valid) if valid else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    duplicates = set()
    for row in read_csv(args.scores):
        audio_id = row["audio_id"]
        if audio_id in scores:
            duplicates.add(audio_id)
        try:
            scores[audio_id] = float(row["semantic_log_likelihood"])
        except ValueError:
            scores[audio_id] = float("nan")
    if duplicates:
        raise ValueError(f"duplicate score IDs: {sorted(duplicates)[:5]}")

    rows = []
    failures = []
    for pair in read_csv(args.pairs):
        positive = scores.get(pair["positive_audio_id"])
        negative = scores.get(pair["negative_audio_id"])
        valid = positive is not None and negative is not None and math.isfinite(positive) and math.isfinite(negative)
        if not valid:
            failures.append({"pair_id": pair["pair_id"], "error": "missing or non-finite score"})
            margin = None
            tie = False
            correct = False
        else:
            margin = positive - negative
            tie = margin == 0.0
            correct = margin > 0.0
        rows.append(
            {
                **pair,
                "positive_score": positive,
                "negative_score": negative,
                "margin": margin,
                "valid": valid,
                "tie": tie,
                "correct": correct,
            }
        )
    fields = list(rows[0])
    with open(output_dir / "per_pair.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open(output_dir / "retry_manifest.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair_id", "error"])
        writer.writeheader()
        writer.writerows(failures)

    tasks = sorted(set(row["task"] for row in rows))
    task_rows = []
    for task in tasks:
        selected = [row for row in rows if row["task"] == task]
        task_rows.append(
            {
                "task": task,
                "accuracy": accuracy(selected),
                "pairs": len(selected),
                "valid_pairs": sum(row["valid"] for row in selected),
                "ties": sum(row["tie"] for row in selected),
                "failures": sum(not row["valid"] for row in selected),
            }
        )
    with open(output_dir / "per_task.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(task_rows[0]))
        writer.writeheader()
        writer.writerows(task_rows)
    consistency = [row for row in rows if row["task"].endswith("_consistency")]
    sentiment = [row for row in rows if row["task"] == "sentiment_alignment"]
    background = [row for row in rows if row["task"] == "bg_alignment"]
    task_accuracies = [row["accuracy"] for row in task_rows if row["accuracy"] is not None]
    summary = {
        "pairs": len(rows),
        "valid_pairs": sum(row["valid"] for row in rows),
        "ties": sum(row["tie"] for row in rows),
        "failures": len(failures),
        "macro_average": sum(task_accuracies) / len(task_accuracies) if task_accuracies else None,
        "all_consistency": accuracy(consistency),
        "sentiment_alignment": accuracy(sentiment),
        "background_alignment": accuracy(background),
        "interpretation": (
            "Flow-SLM semantic-likelihood regression diagnostic following standard SALMon; "
            "not direct evidence of FlowHead acoustic improvement."
        ),
    }
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    if failures:
        raise RuntimeError(f"{len(failures)} SALMon pairs have missing or invalid scores")


if __name__ == "__main__":
    main()
