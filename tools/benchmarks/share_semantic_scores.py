"""Share Base semantic scores only after exact semantic-parameter hash equality."""

import argparse
import json
import shutil
from pathlib import Path


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def share_scores(source_dir, target_hash_path, output_dir, target_method, training_seed):
    source = Path(source_dir)
    output = Path(output_dir)
    source_hash = load_json(source / "semantic_hash.json")
    target_hash = load_json(target_hash_path)
    if source_hash["overall_sha256"] != target_hash["overall_sha256"]:
        raise AssertionError(
            "cannot share semantic scores: semantic-side parameter hashes differ "
            f"({source_hash['overall_sha256']} != {target_hash['overall_sha256']})"
        )
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("per_audio_scores.csv", "scores.txt"):
        if not (source / filename).is_file():
            raise FileNotFoundError(source / filename)
        shutil.copy2(source / filename, output / filename)

    source_summary = load_json(source / "summary.json")
    summary = {
        **source_summary,
        "method": target_method,
        "training_seed": training_seed,
        "shared_semantic_score_from": str(source.resolve()),
        "semantic_hash": target_hash["overall_sha256"],
        "hash_equality_asserted": True,
        "interpretation": (
            "Scores are identical to Base because this checkpoint changes only the "
            "FlowHead/adaptation path, which the q0 semantic likelihood does not call."
        ),
    }
    with open(output / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    with open(output / "semantic_hash.json", "w") as handle:
        json.dump(target_hash, handle, indent=2, sort_keys=True)

    # Keep per-audio provenance explicit without rewriting the large score table.
    with open(output / "SHARED_FROM.json", "w") as handle:
        json.dump(
            {
                "source": str(source.resolve()),
                "target_method": target_method,
                "training_seed": training_seed,
                "semantic_hash": target_hash["overall_sha256"],
            },
            handle,
            indent=2,
            sort_keys=True,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", required=True)
    parser.add_argument("--target_hash", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--target_method", required=True)
    parser.add_argument("--training_seed", type=int, required=True)
    args = parser.parse_args()
    share_scores(
        args.source_dir,
        args.target_hash,
        args.output_dir,
        args.target_method,
        args.training_seed,
    )


if __name__ == "__main__":
    main()
