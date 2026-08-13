#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = {"conditions": {}, "deterministic": True}
    for baseline in ("same_step", "final_step"):
        for split in ("train", "valid"):
            key = f"{baseline}_{split}"
            json_paths = [args.root / baseline / split / f"repeat_{i}/hard_summary.json" for i in (1, 2, 3)]
            csv_paths = [args.root / baseline / split / f"repeat_{i}/hard_outcomes.csv" for i in (1, 2, 3)]
            payloads = [json.loads(path.read_text()) for path in json_paths]
            normalized = []
            for payload in payloads:
                payload = dict(payload)
                normalized.append(json.dumps(payload, sort_keys=True))
            identical = len(set(normalized)) == 1 and len({digest(path) for path in csv_paths}) == 1
            result["deterministic"] = result["deterministic"] and identical
            result["conditions"][key] = {
                "identical_three_repeats": identical,
                "json_sha256": [digest(path) for path in json_paths],
                "csv_sha256": [digest(path) for path in csv_paths],
                "code": payloads[0]["code"],
                "transition": payloads[0]["transition"],
            }
    result["reversal"] = {
        "final_step_teacher_train_net_flip": result["conditions"]["final_step_train"]["code"]["net_useful_rate"],
        "final_step_teacher_valid_net_flip": result["conditions"]["final_step_valid"]["code"]["net_useful_rate"],
        "same_step_teacher_train_net_flip": result["conditions"]["same_step_train"]["code"]["net_useful_rate"],
        "same_step_teacher_valid_net_flip": result["conditions"]["same_step_valid"]["code"]["net_useful_rate"],
    }
    output = args.root / "summary.json"
    temporary = output.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True))
    os.replace(temporary, output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
