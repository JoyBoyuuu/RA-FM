"""Build and validate official-format ZeroSpeech lexical/syntactic score files."""

import argparse
import csv
import json
import math
from pathlib import Path


def manifest_ids(path):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["audio_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate manifest IDs: {path}")
    return ids


def scores(path):
    output = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            audio_id = row["audio_id"]
            if audio_id in output:
                raise ValueError(f"duplicate score ID {audio_id} in {path}")
            value = float(row["semantic_log_likelihood"])
            if not math.isfinite(value):
                raise ValueError(f"non-finite score for {audio_id}")
            output[audio_id] = value
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_dir", required=True)
    parser.add_argument("--score_root", required=True)
    parser.add_argument("--submission_dir", required=True)
    args = parser.parse_args()
    manifest_dir = Path(args.manifest_dir)
    score_root = Path(args.score_root)
    submission = Path(args.submission_dir)
    if not (submission / "meta.yaml").is_file() or not (submission / "params.yaml").is_file():
        raise FileNotFoundError(
            "initialize submission first with: zrc submission:init sLM21 <submission_dir>"
        )
    summary = {}
    for task in ("lexical", "syntactic"):
        task_dir = submission / task
        task_dir.mkdir(parents=True, exist_ok=True)
        for split in ("dev", "test"):
            key = f"{task}_{split}"
            expected = manifest_ids(manifest_dir / f"{key}.csv")
            values = scores(score_root / key / "per_audio_scores.csv")
            missing = sorted(set(expected) - set(values))
            extra = sorted(set(values) - set(expected))
            if missing or extra:
                raise ValueError(f"{key}: missing={len(missing)} extra={len(extra)}")
            with open(task_dir / f"{split}.txt", "w") as handle:
                for audio_id in expected:
                    handle.write(f"{audio_id} {values[audio_id]:.12f}\n")
            summary[key] = {"expected": len(expected), "written": len(values)}
    with open(submission / "FLOW_SLM_VALIDATION.json", "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
