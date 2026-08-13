"""Summarize official zrc lexical/syntactic by-pair outputs."""

import argparse
import csv
import json
import math
from pathlib import Path


FILES = {
    "swuggy_dev": "score_lexical_dev_by_pair.csv",
    "swuggy_test": "score_lexical_test_by_pair.csv",
    "sblimp_dev": "score_syntactic_dev_by_pair.csv",
    "sblimp_test": "score_syntactic_test_by_pair.csv",
}


def summarize(path):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    values = [float(row["score"]) for row in rows]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError(f"invalid or empty official score file: {path}")
    return {
        "accuracy": sum(values) / len(values),
        "pairs": len(values),
        "half_credit_pairs": sum(value == 0.5 for value in values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission_dir", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    submission = Path(args.submission_dir)
    score_dir = submission / "scores"
    summary = {
        "status": "completed",
        "scorer": "official zerospeech-benchmarks zrc sLM21 lexical/syntactic",
        "submission_dir": str(submission.resolve()),
        "missing_scores": 0,
        "invalid_scores": 0,
    }
    for key, filename in FILES.items():
        summary[key] = summarize(score_dir / filename)
    output = Path(args.output) if args.output else submission / "official_summary.json"
    with open(output, "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
