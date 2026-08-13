#!/usr/bin/env python3
"""Prepare a deterministic, randomized, symlinked blind listening package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path


PAIRS = (("C1_FULL_TCFM", "R1_IA2"), ("R1_IA2", "R2_IA4"),
         ("R1_IA2", "R3_IA8"), ("R2_IA4", "R3_IA8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trials-per-pair", type=int, default=30)
    args = parser.parse_args()
    rows = defaultdict(dict)
    for root in args.input_root:
        for path in root.rglob("per_sample_metrics.csv"):
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("conditioning_protocol") != "free_continuation":
                        continue
                    data_split = "test_clean" if "test_clean" in row["dataset_split"] else "test_other"
                    key = (row["method"], int(row["training_seed"]), data_split, row["prompt_id"])
                    rows[key]["row"] = row
    rng = random.Random(20260805)
    trials = []
    for pair_index, (left, right) in enumerate(PAIRS):
        candidates = []
        if args.trials_per_pair % 6:
            raise ValueError("trials_per_pair must be divisible by 6 to balance two splits and three seeds")
        per_cell = args.trials_per_pair // 6
        for seed in (42, 1234, 2026):
            for data_split in ("test_clean", "test_other"):
                ids = sorted({key[3] for key in rows if key[:3] == (left, seed, data_split)} &
                             {key[3] for key in rows if key[:3] == (right, seed, data_split)})
                rng.shuffle(ids)
                for prompt_id in ids[:per_cell]:
                    candidates.append((seed, data_split, prompt_id))
        if len(candidates) != args.trials_per_pair:
            raise ValueError(f"pair {left}/{right}: selected {len(candidates)}")
        for seed, data_split, prompt_id in candidates:
            first, second = left, right
            if rng.random() < 0.5:
                first, second = second, first
            trials.append({"trial_id": f"T{len(trials):04d}", "pair_id": pair_index,
                           "prompt_id": prompt_id, "training_seed": seed, "split": data_split,
                           "A_system": first, "B_system": second,
                           "A_source": rows[(first, seed, data_split, prompt_id)]["row"]["wav_path"],
                           "B_source": rows[(second, seed, data_split, prompt_id)]["row"]["wav_path"]})
    rng.shuffle(trials)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stimuli = args.output_dir / "stimuli"; stimuli.mkdir(exist_ok=True)
    public = []; key_rows = []
    for index, row in enumerate(trials):
        trial_id = f"T{index:04d}"
        for side in ("A", "B"):
            link = stimuli / f"{trial_id}_{side}.wav"
            source = Path(row[f"{side}_source"]).resolve()
            if not source.is_file():
                raise FileNotFoundError(source)
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(source)
        public.append({"trial_id": trial_id, "audio_A": f"stimuli/{trial_id}_A.wav",
                       "audio_B": f"stimuli/{trial_id}_B.wav",
                       "questions": "temporal_continuity;speaker_similarity;overall_naturalness"})
        key_rows.append({"trial_id": trial_id, **row})
    for name, values in (("trials_blind.csv", public), ("private_key.csv", key_rows)):
        with (args.output_dir / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader(); writer.writerows(values)
    protocol = {
        "status": "stimuli_ready_human_judgments_pending", "trials": len(public),
        "questions": ["temporal continuity", "speaker similarity", "overall naturalness"],
        "required_valid_listeners": 30, "target_judgments_per_pair": 30,
        "quality_controls": ["headphone check", "attention checks", "minimum listening time", "repeat consistency"],
        "analysis": "mixed-effects logistic regression with listener and prompt random effects; multiplicity-adjusted pairwise CIs",
        "warning": "No subjective result exists until real blinded listeners complete these trials.",
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    print(json.dumps(protocol, sort_keys=True))


if __name__ == "__main__":
    main()
