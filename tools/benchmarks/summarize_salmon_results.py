"""Summarize complete SALMon system/seed outputs into CSV and Markdown."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--base_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    rows = []
    summary_paths = list(Path(args.root).glob("*/seed_*/salmon_metrics/summary.json"))
    if args.base_dir:
        summary_paths.append(Path(args.base_dir) / "salmon_metrics/summary.json")
    for summary_path in sorted(summary_paths):
        score_dir = summary_path.parent.parent
        metrics = json.loads(summary_path.read_text())
        score_summary = json.loads((score_dir / "summary.json").read_text())
        rows.append(
            {
                "system": score_summary["method"],
                "training_seed": score_summary["training_seed"],
                "all_consistency": metrics["all_consistency"],
                "sentiment_alignment": metrics["sentiment_alignment"],
                "background_alignment": metrics["background_alignment"],
                "macro_average": metrics["macro_average"],
                "valid_pairs": metrics["valid_pairs"],
                "ties": metrics["ties"],
                "failures": metrics["failures"],
                "semantic_hash": score_summary["semantic_hash"],
                "shared_from_base": bool(score_summary.get("shared_semantic_score_from")),
            }
        )
    if not rows:
        raise RuntimeError(f"no completed SALMon outputs below {args.root}")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "salmon_summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(output / "salmon_summary.md", "w") as handle:
        handle.write("| System | Seed | Consistency | Sentiment | Background | Macro | Valid | Shared Base |\n")
        handle.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n")
        for row in rows:
            values = [
                row["system"], row["training_seed"], row["all_consistency"],
                row["sentiment_alignment"], row["background_alignment"],
                row["macro_average"], row["valid_pairs"], row["shared_from_base"],
            ]
            handle.write("| " + " | ".join(str(value) for value in values) + " |\n")
    print(f"summarized {len(rows)} system/seed rows in {output}")


if __name__ == "__main__":
    main()
