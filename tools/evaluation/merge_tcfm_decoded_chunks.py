import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected_rows", type=int, required=True)
    args = parser.parse_args()

    rows = []
    inputs = sorted(args.input_root.glob("*/per_sample_metrics.csv"))
    if not inputs:
        raise ValueError(f"no decoded chunks found under {args.input_root}")
    for path in inputs:
        with open(path, newline="") as handle:
            rows.extend(csv.DictReader(handle))
    sample_ids = [row["sample_id"] for row in rows]
    if len(rows) != args.expected_rows:
        raise ValueError(f"expected {args.expected_rows} rows, found {len(rows)}")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("decoded chunks contain duplicate sample IDs")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["sample_id"]))
    with open(args.output.with_suffix(".manifest.json"), "w") as handle:
        json.dump(
            {
                "input_files": [str(path) for path in inputs],
                "rows": len(rows),
                "unique_sample_ids": len(set(sample_ids)),
            },
            handle,
            indent=2,
            sort_keys=True,
        )
    print(args.output)


if __name__ == "__main__":
    main()
