"""Write a deterministic prefix subset of an already validated audio manifest."""

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    with open(args.input, newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = []
        for row in reader:
            if len(rows) == args.limit:
                break
            rows.append(row)
    if len(rows) != args.limit:
        raise RuntimeError(f"requested {args.limit} rows but found {len(rows)}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
