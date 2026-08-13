"""Share all Base ZeroSpeech results after one semantic hash assertion per subset."""

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.benchmarks.share_semantic_scores import share_scores


SUBSETS = ("lexical_dev", "lexical_test", "syntactic_dev", "syntactic_test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", required=True)
    parser.add_argument("--target_hash", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--target_method", required=True)
    parser.add_argument("--training_seed", type=int, required=True)
    args = parser.parse_args()
    source = Path(args.source_root)
    output = Path(args.output_root)
    for subset in SUBSETS:
        share_scores(
            source / subset,
            args.target_hash,
            output / subset,
            args.target_method,
            args.training_seed,
        )
    source_summary = source / "submission/official_summary.json"
    if not source_summary.is_file():
        raise FileNotFoundError(source_summary)
    target_submission = output / "submission"
    target_submission.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source / "submission/scores", target_submission / "scores", dirs_exist_ok=True
    )
    shutil.copy2(source_summary, target_submission / "official_summary.json")
    source_validation = source / "submission/OFFICIAL_VALIDATION.json"
    if source_validation.is_file():
        shutil.copy2(source_validation, target_submission / "OFFICIAL_VALIDATION.json")
    payload = {
        "status": "completed",
        "target_method": args.target_method,
        "training_seed": args.training_seed,
        "shared_official_result_from": str(source.resolve()),
        "hash_equality_asserted_for_all_subsets": True,
    }
    with open(output / "SHARED_OFFICIAL_RESULT.json", "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
