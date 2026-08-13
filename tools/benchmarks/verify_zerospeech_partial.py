"""Validate lexical/syntactic files with the installed official zrc classes."""

import argparse
import json
from pathlib import Path

from zerospeech.benchmarks import BenchmarkList
from zerospeech.submissions import show_errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("submission_dir")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    benchmark = BenchmarkList("sLM21").benchmark(quiet=True)
    submission = benchmark.load_submission(
        Path(args.submission_dir), tasks=("lexical", "syntactic"), sets=("dev", "test")
    )
    valid = submission.valid
    if not valid:
        show_errors(submission.validation_output)
        raise RuntimeError("official filtered lexical/syntactic validation failed")
    payload = {
        "valid": True,
        "validator": "zerospeech-benchmarks official SLM21SubmissionValidator",
        "tasks": ["lexical", "syntactic"],
        "sets": ["dev", "test"],
        "note": (
            "zrc 0.9.4 submission:verify always requests the absent semantic task; "
            "this uses the same official validator filtered to the submitted tasks."
        ),
    }
    output = Path(args.output) if args.output else Path(args.submission_dir) / "OFFICIAL_VALIDATION.json"
    with open(output, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
