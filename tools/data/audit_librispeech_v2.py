import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torchaudio


EXPECTED_UTTERANCES = {
    "train-clean-100": 28539,
    "dev-clean": 2703,
    "test-clean": 2620,
    "test-other": 2939,
}


def file_count(split_dir):
    return sum(1 for _ in split_dir.glob("*/*/*.flac")) if split_dir.is_dir() else 0


def ensure_complete(root, split):
    split_dir = root / "LibriSpeech" / split
    expected = EXPECTED_UTTERANCES[split]
    before = file_count(split_dir)
    backup = None
    if before != expected and split_dir.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        backup = split_dir.with_name(f"{split}.incomplete_{before}_{stamp}")
        split_dir.rename(backup)
        print(f"preserved incomplete split: {split_dir} -> {backup}", flush=True)
    if before != expected:
        torchaudio.datasets.LIBRISPEECH(str(root), url=split, download=True)
    after = file_count(split_dir)
    if after != expected:
        raise RuntimeError(f"{split}: expected {expected} FLAC files, found {after}")
    return before, after, str(backup) if backup else ""


def read_transcripts(split_dir):
    transcripts = {}
    malformed = []
    for path in sorted(split_dir.glob("*/*/*.trans.txt")):
        with open(path, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.rstrip("\n")
                if " " not in line:
                    malformed.append(
                        {"split": split_dir.name, "path": str(path), "line": line_number, "reason": "missing separator", "text": line}
                    )
                    continue
                utterance_id, text = line.split(" ", 1)
                text = text.strip()
                if not utterance_id or not text:
                    malformed.append(
                        {"split": split_dir.name, "path": str(path), "line": line_number, "reason": "empty id or transcript", "text": line}
                    )
                    continue
                if utterance_id in transcripts:
                    malformed.append(
                        {"split": split_dir.name, "path": str(path), "line": line_number, "reason": "duplicate transcript id", "text": line}
                    )
                transcripts[utterance_id] = text
    return transcripts, malformed


def checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stable_subset(rows, size, seed):
    ranked = sorted(
        rows,
        key=lambda row: hashlib.sha256(f"{seed}:{row['utt_id']}".encode()).hexdigest(),
    )
    return sorted(ranked[: min(size, len(ranked))], key=lambda row: row["utt_id"])


def manifest_rows(split_dir, audio_root, required_sec):
    transcripts, malformed = read_transcripts(split_dir)
    files = sorted(split_dir.glob("*/*/*.flac"))
    id_counts = Counter(path.stem for path in files)
    duplicates = [
        {"split": split_dir.name, "utt_id": utterance_id, "count": count}
        for utterance_id, count in sorted(id_counts.items())
        if count > 1
    ]
    rows = []
    seen = set()
    for path in files:
        utterance_id = path.stem
        seen.add(utterance_id)
        parts = utterance_id.split("-")
        if len(parts) != 3:
            malformed.append(
                {"split": split_dir.name, "path": str(path), "line": "", "reason": "malformed utterance id", "text": utterance_id}
            )
        info = torchaudio.info(str(path))
        duration = info.num_frames / info.sample_rate
        transcript = transcripts.get(utterance_id, "")
        if not transcript:
            malformed.append(
                {"split": split_dir.name, "path": str(path), "line": "", "reason": "audio missing transcript", "text": utterance_id}
            )
        rows.append(
            {
                "path": str(path.relative_to(audio_root)),
                "prompt_length": "3.0",
                "duration_sec": f"{duration:.6f}",
                "utt_id": utterance_id,
                "speaker_id": parts[0] if parts else "",
                "chapter_id": parts[1] if len(parts) > 1 else "",
                "sample_rate": info.sample_rate,
                "num_frames": info.num_frames,
                "transcript": transcript,
                "eligible_3s_prefix_5s_future": int(duration >= required_sec),
            }
        )
    missing = [
        {
            "split": split_dir.name,
            "utt_id": utterance_id,
            "transcript": text,
            "reason": "transcript missing audio",
        }
        for utterance_id, text in sorted(transcripts.items())
        if utterance_id not in seen
    ]
    return rows, missing, duplicates, malformed


def duration_histogram(split, durations, output_dir):
    hist_dir = output_dir / "duration_histograms"
    hist_dir.mkdir(parents=True, exist_ok=True)
    upper = max(1, int(np.ceil(max(durations))))
    bins = np.arange(0, upper + 2, 1)
    counts, edges = np.histogram(durations, bins=bins)
    rows = [
        {"start_sec": float(edges[index]), "end_sec": float(edges[index + 1]), "count": int(count)}
        for index, count in enumerate(counts)
    ]
    write_csv(hist_dir / f"{split}.csv", rows, ["start_sec", "end_sec", "count"])
    try:
        import matplotlib.pyplot as plt

        fig, axis = plt.subplots(figsize=(8, 4.5))
        axis.hist(durations, bins=bins, color="#247BA0", edgecolor="white")
        axis.axvline(8.0, color="#D1495B", linestyle="--", linewidth=1.5, label="3 s prefix + 5 s future")
        axis.set(title=f"{split} utterance durations", xlabel="Duration (seconds)", ylabel="Utterances")
        axis.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(hist_dir / f"{split}.png", dpi=180)
        plt.close(fig)
    except ImportError:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--required_sec", type=float, default=8.0)
    parser.add_argument("--train_size", type=int, default=4096)
    parser.add_argument("--valid_size", type=int, default=256)
    parser.add_argument("--selection_seed", type=int, default=2027)
    parser.add_argument("--repair_and_download", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    audio_root = root / "LibriSpeech"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    repair_report = []
    if args.repair_and_download:
        for split in EXPECTED_UTTERANCES:
            before, after, backup = ensure_complete(root, split)
            repair_report.append({"split": split, "before": before, "after": after, "backup": backup})

    summaries = []
    all_missing = []
    all_duplicates = []
    all_malformed = []
    checksums = {}
    split_rows = {}
    manifest_fields = [
        "path", "prompt_length", "duration_sec", "utt_id", "speaker_id", "chapter_id",
        "sample_rate", "num_frames", "transcript", "eligible_3s_prefix_5s_future",
    ]
    for split, expected in EXPECTED_UTTERANCES.items():
        rows, missing, duplicates, malformed = manifest_rows(audio_root / split, audio_root, args.required_sec)
        split_rows[split] = rows
        all_missing.extend(missing)
        all_duplicates.extend(duplicates)
        all_malformed.extend(malformed)
        full_manifest = output_dir / "manifests" / f"{split}_all.csv"
        eligible_manifest = output_dir / "manifests" / f"{split}_eligible.csv"
        eligible = [row for row in rows if int(row["eligible_3s_prefix_5s_future"])]
        write_csv(full_manifest, rows, manifest_fields)
        write_csv(eligible_manifest, eligible, manifest_fields)
        checksums[str(full_manifest.relative_to(output_dir))] = checksum(full_manifest)
        checksums[str(eligible_manifest.relative_to(output_dir))] = checksum(eligible_manifest)
        durations = [float(row["duration_sec"]) for row in rows]
        duration_histogram(split, durations, output_dir)
        summaries.append(
            {
                "split": split,
                "expected_utterances": expected,
                "utterances": len(rows),
                "speakers": len({row["speaker_id"] for row in rows}),
                "chapters": len({(row["speaker_id"], row["chapter_id"]) for row in rows}),
                "total_hours": f"{sum(durations) / 3600.0:.6f}",
                "duration_min": f"{min(durations):.6f}",
                "duration_median": f"{statistics.median(durations):.6f}",
                "duration_mean": f"{statistics.mean(durations):.6f}",
                "duration_max": f"{max(durations):.6f}",
                "shorter_than_required": sum(value < args.required_sec for value in durations),
                "eligible_records": len(eligible),
                "missing_audio": len(missing),
                "duplicate_ids": len(duplicates),
                "malformed_transcripts": len(malformed),
                "full_manifest_sha256": checksums[str(full_manifest.relative_to(output_dir))],
                "eligible_manifest_sha256": checksums[str(eligible_manifest.relative_to(output_dir))],
            }
        )

    train_selected = stable_subset(
        [row for row in split_rows["train-clean-100"] if int(row["eligible_3s_prefix_5s_future"])],
        args.train_size,
        args.selection_seed,
    )
    valid_selected = stable_subset(
        [row for row in split_rows["dev-clean"] if int(row["eligible_3s_prefix_5s_future"])],
        args.valid_size,
        args.selection_seed,
    )
    selected = {
        "train_4096.csv": train_selected,
        "dev_256.csv": valid_selected,
        "test_clean_all_valid.csv": [row for row in split_rows["test-clean"] if int(row["eligible_3s_prefix_5s_future"])],
        "test_other_all_valid.csv": [row for row in split_rows["test-other"] if int(row["eligible_3s_prefix_5s_future"])],
    }
    for name, rows in selected.items():
        path = output_dir / "selected" / name
        write_csv(path, rows, manifest_fields)
        checksums[str(path.relative_to(output_dir))] = checksum(path)

    summary_fields = list(summaries[0])
    write_csv(output_dir / "manifest_summary.csv", summaries, summary_fields)
    write_csv(output_dir / "missing_files.csv", all_missing, ["split", "utt_id", "transcript", "reason"])
    write_csv(output_dir / "duplicate_ids.csv", all_duplicates, ["split", "utt_id", "count"])
    write_csv(output_dir / "malformed_transcripts.csv", all_malformed, ["split", "path", "line", "reason", "text"])
    with open(output_dir / "manifest_checksums.json", "w") as handle:
        json.dump(checksums, handle, indent=2, sort_keys=True)
    with open(output_dir / "repair_report.json", "w") as handle:
        json.dump(repair_report, handle, indent=2, sort_keys=True)

    with open(output_dir / "DATA_AUDIT.md", "w") as handle:
        handle.write("# LibriSpeech Data Audit\n\n")
        handle.write(f"Required duration: {args.required_sec:.1f} s. Selection seed: {args.selection_seed}.\n\n")
        handle.write("| Split | Utterances | Speakers | Chapters | Hours | <8 s | Eligible | Missing | Duplicates | Malformed |\n")
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in summaries:
            handle.write(
                f"| {row['split']} | {row['utterances']} | {row['speakers']} | {row['chapters']} | "
                f"{row['total_hours']} | {row['shorter_than_required']} | {row['eligible_records']} | "
                f"{row['missing_audio']} | {row['duplicate_ids']} | {row['malformed_transcripts']} |\n"
            )
        handle.write("\nExact SHA256 values are stored in `manifest_checksums.json`.\n")
    print(output_dir / "DATA_AUDIT.md", flush=True)


if __name__ == "__main__":
    main()
