import argparse
import csv
import json
from pathlib import Path

import torch


def load_summary(path):
    with open(path) as handle:
        return json.load(handle)


def compare_lora(left_path, right_path):
    left = torch.load(left_path, map_location="cpu", weights_only=False)["lora_state"]
    right = torch.load(right_path, map_location="cpu", weights_only=False)["lora_state"]
    if set(left) != set(right):
        return False, None
    maximum = max(float((left[key] - right[key]).abs().max().item()) for key in left)
    return maximum == 0.0, maximum


def csv_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    cfm = load_summary(root / "training/cfm/summary.json")
    tcfm = load_summary(root / "training/tcfm/summary.json")
    cfm_trace = cfm["sampling_trace"]
    tcfm_trace = tcfm["sampling_trace"]
    matched_trace = cfm_trace == tcfm_trace
    resume_equal, resume_max_abs = compare_lora(
        root / "training/cfm/last.pt", root / "training/cfm_resume/last.pt"
    )
    checkpoints_ok = all(
        (root / "training" / method / "step_000005.pt").is_file()
        and (root / "training" / method / "step_000010.pt").is_file()
        for method in ("cfm", "tcfm")
    )
    decoded_counts = {
        method: len(csv_rows(root / "decoded_validation" / method / "per_sample_metrics.csv"))
        for method in ("base", "cfm", "tcfm")
    }
    decoded_ok = all(count == 4 for count in decoded_counts.values())
    checks = {
        "matched_cfm_tcfm_sampling_trace": matched_trace,
        "resume_exact_lora_state": resume_equal,
        "resume_max_abs_difference": resume_max_abs,
        "two_checkpoints_per_method": checkpoints_ok,
        "decoded_four_samples_per_method": decoded_ok,
        "decoded_counts": decoded_counts,
    }
    with open(root / "smoke_checks.json", "w") as handle:
        json.dump(checks, handle, indent=2, sort_keys=True)
    with open(root / "SMOKE_TEST_REPORT.md", "w") as handle:
        handle.write("# TCFM v2 Smoke Test\n\n")
        for key, value in checks.items():
            handle.write(f"- {key}: `{value}`\n")
    required = [matched_trace, resume_equal, checkpoints_ok, decoded_ok]
    if not all(required):
        raise SystemExit("smoke verification failed")
    print(root / "SMOKE_TEST_REPORT.md", flush=True)


if __name__ == "__main__":
    main()
