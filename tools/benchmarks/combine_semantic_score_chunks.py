"""Combine resumable semantic-likelihood chunks with exact manifest validation."""

import argparse
import csv
import json
import math
from pathlib import Path


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--input_dir", action="append", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    expected_rows = read_csv(args.manifest)
    expected_ids = [row["audio_id"] for row in expected_rows]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("input manifest contains duplicate audio IDs")

    scores = {}
    hashes = set()
    methods = set()
    seeds = set()
    for directory_text in args.input_dir:
        directory = Path(directory_text)
        score_file = directory / "per_audio_scores.csv"
        hash_file = directory / "semantic_hash.json"
        if not score_file.is_file() or not hash_file.is_file():
            raise FileNotFoundError(f"incomplete score chunk: {directory}")
        with open(hash_file) as handle:
            hash_payload = json.load(handle)
        hashes.add(hash_payload["overall_sha256"])
        for row in read_csv(score_file):
            audio_id = row["audio_id"]
            if audio_id in scores:
                raise ValueError(f"duplicate score across chunks: {audio_id}")
            value = float(row["semantic_log_likelihood"])
            if not math.isfinite(value):
                raise ValueError(f"non-finite score for {audio_id}")
            scores[audio_id] = row
            methods.add(row.get("method", ""))
            seeds.add(row.get("training_seed", ""))
    if len(hashes) != 1:
        raise AssertionError(f"semantic hash changed across chunks: {sorted(hashes)}")
    if len(methods) != 1 or len(seeds) != 1:
        raise AssertionError("chunks do not belong to one method and training seed")

    expected = set(expected_ids)
    missing = sorted(expected - set(scores))
    extra = sorted(set(scores) - expected)
    if missing or extra:
        raise RuntimeError(f"incomplete merged scores: missing={len(missing)} extra={len(extra)}")
    ordered = [scores[audio_id] for audio_id in expected_ids]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "per_audio_scores.csv", ordered)
    with open(output_dir / "scores.txt", "w") as handle:
        for row in ordered:
            handle.write(f"{row['audio_id']} {float(row['semantic_log_likelihood']):.12f}\n")
    summary = {
        "status": "completed",
        "manifest": str(Path(args.manifest).resolve()),
        "chunks": [str(Path(value).resolve()) for value in args.input_dir],
        "completed": len(ordered),
        "missing": 0,
        "duplicates": 0,
        "all_finite": True,
        "method": next(iter(methods)),
        "training_seed": next(iter(seeds)),
        "semantic_hash": next(iter(hashes)),
    }
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    with open(output_dir / "semantic_hash.json", "w") as handle:
        json.dump(
            {"overall_sha256": next(iter(hashes)), "combined_from_chunks": True},
            handle,
            indent=2,
            sort_keys=True,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
