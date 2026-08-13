#!/usr/bin/env python3
"""Create official ZeroSpeech and SALMon matrices for the five depth systems."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

from tools.iatcfm.prepare_supplement_decoded_jobs import checkpoint


SYSTEMS = ("C0_FULL_CFM", "C1_FULL_TCFM", "R1_IA2", "R2_IA4", "R3_IA8")
SEEDS = (42, 1234, 2026)
SUBSETS = ("lexical_dev", "lexical_test", "syntactic_dev", "syntactic_test")


def count_rows(path: Path) -> int:
    with path.open(newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tsv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zerospeech-chunk", type=int, default=2000)
    parser.add_argument("--salmon-chunk", type=int, default=1600)
    args = parser.parse_args()
    p = args.project.resolve()
    out = args.output_dir.resolve()
    zero_score, zero_final, salmon_score, salmon_final = [], [], [], []
    zero_manifest = p / "external_data/zerospeech/manifests"
    zero_audio = p / "external_data/zerospeech/app/datasets/sLM21-dataset"
    salmon_manifest = p / "external_data/salmon/audio_manifest.csv"
    salmon_audio = p / "external_data/salmon/audio"
    salmon_count = count_rows(salmon_manifest)
    for system in SYSTEMS:
        for seed in SEEDS:
            ckpt = checkpoint(p, system, seed)
            zero_root = p / f"outputs/iatcfm/supplement_semantic/zerospeech/{system}/seed_{seed}"
            for subset in SUBSETS:
                manifest = zero_manifest / f"{subset}.csv"
                total = count_rows(manifest)
                for offset in range(0, total, args.zerospeech_chunk):
                    zero_score.append({
                        "task_id": len(zero_score), "benchmark": "zerospeech", "system": system,
                        "seed": seed, "checkpoint": ckpt, "manifest": manifest.resolve(),
                        "audio_root": zero_audio.resolve(),
                        "output_dir": zero_root / subset / "chunks" / f"chunk_{offset // args.zerospeech_chunk}",
                        "offset": offset, "limit": min(args.zerospeech_chunk, total - offset),
                    })
            zero_final.append({
                "system": system, "seed": seed, "score_root": zero_root,
                "submission_dir": zero_root / "submission",
            })
            salmon_root = p / f"outputs/iatcfm/supplement_semantic/salmon/{system}/seed_{seed}"
            for offset in range(0, salmon_count, args.salmon_chunk):
                salmon_score.append({
                    "task_id": len(salmon_score), "benchmark": "salmon", "system": system,
                    "seed": seed, "checkpoint": ckpt, "manifest": salmon_manifest.resolve(),
                    "audio_root": salmon_audio.resolve(),
                    "output_dir": salmon_root / "chunks" / f"chunk_{offset // args.salmon_chunk}",
                    "offset": offset, "limit": min(args.salmon_chunk, salmon_count - offset),
                })
            salmon_final.append({"system": system, "seed": seed, "score_root": salmon_root})
    write_tsv(out / "zerospeech_score.tsv", zero_score)
    write_tsv(out / "zerospeech_finalize.tsv", zero_final)
    write_tsv(out / "salmon_score.tsv", salmon_score)
    write_tsv(out / "salmon_finalize.tsv", salmon_final)
    metadata = {
        "status": "ready", "systems": list(SYSTEMS), "seeds": list(SEEDS),
        "zerospeech_score_tasks": len(zero_score), "zerospeech_finalize_tasks": len(zero_final),
        "salmon_score_tasks": len(salmon_score), "salmon_finalize_tasks": len(salmon_final),
        "official_zerospeech_protocol": True,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
