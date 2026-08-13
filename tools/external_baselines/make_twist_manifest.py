#!/usr/bin/env python
"""Build a TWIST-compatible manifest from Flow-SLM LibriSpeech prompt CSVs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_rows(csv_path: Path, split: str, data_root: Path, limit: int):
    if limit <= 0:
        return []
    rows = []
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            rel = row["path"]
            wav_path = data_root / rel
            sample_id = rel.replace("/", "_").rsplit(".", 1)[0] + "_0000"
            rows.append(
                {
                    "sample_id": sample_id,
                    "utterance_id": Path(rel).stem,
                    "split": split,
                    "input_path": str(wav_path),
                    "relative_path": rel,
                    "prompt_duration_sec": float(row.get("prompt_length", 3.0)),
                }
            )
            if len(rows) >= limit:
                break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("__RAFM_WORK__/cache/torchaudio/LibriSpeech"),
    )
    parser.add_argument("--clean-limit", type=int, default=5)
    parser.add_argument("--other-limit", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results_external_baselines/twist_smoke/manifest.jsonl"),
    )
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    out_path = args.output
    if not out_path.is_absolute():
        out_path = project_dir / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    rows.extend(
        read_rows(
            project_dir / "prompts" / "test_clean_available.csv",
            "test-clean",
            args.data_root,
            args.clean_limit,
        )
    )
    rows.extend(
        read_rows(
            project_dir / "prompts" / "test_other_available.csv",
            "test-other",
            args.data_root,
            args.other_limit,
        )
    )

    missing = [r["input_path"] for r in rows if not Path(r["input_path"]).exists()]
    if missing:
        sample = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing source audio files:\n{sample}")

    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
