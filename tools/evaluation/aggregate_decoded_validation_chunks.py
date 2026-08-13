import argparse
import csv
import subprocess
import sys
from pathlib import Path


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_method_chunks(chunks_root, method, max_offset=None):
    rows = []
    chunk_root = chunks_root / method
    for metrics_path in sorted(chunk_root.glob("chunk_*/per_sample_metrics.csv")):
        try:
            offset = int(metrics_path.parent.name.replace("chunk_", ""))
        except ValueError:
            offset = 0
        if max_offset is not None and offset >= max_offset:
            continue
        rows.extend(read_rows(metrics_path))
    return rows


def aggregate_split(root, split, output_stage, max_offset=None):
    chunks_root = root / "full" / split / "chunks"
    out_root = root / output_stage / split
    methods = sorted(p.name for p in chunks_root.iterdir() if p.is_dir()) if chunks_root.exists() else []
    manifest_rows = []
    for method in methods:
        rows = collect_method_chunks(chunks_root, method, max_offset=max_offset)
        if not rows:
            continue
        method_dir = out_root / method
        write_rows(method_dir / "per_sample_metrics.csv", rows)
        manifest_rows.append({"split": split, "stage": output_stage, "method": method, "n_samples": len(rows)})
    if manifest_rows:
        write_rows(out_root / "aggregate_manifest.csv", manifest_rows)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("summarize_decoded_eval.py")),
                "--root",
                str(out_root),
                "--output_csv",
                str(out_root / "decoded_audio_eval_summary.csv"),
                "--output_md",
                str(out_root / "decoded_audio_eval_summary.md"),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--stage", choices=["stage500", "full"], required=True)
    parser.add_argument("--splits", nargs="+", default=["clean", "other"])
    args = parser.parse_args()

    root = Path(args.root)
    max_offset = 500 if args.stage == "stage500" else None
    for split in args.splits:
        aggregate_split(root, split, args.stage, max_offset=max_offset)


if __name__ == "__main__":
    main()
