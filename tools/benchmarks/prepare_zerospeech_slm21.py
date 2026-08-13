"""Discover and validate an extracted official ZeroSpeech sLM21 dataset."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


TASKS = ("lexical", "syntactic")
SPLITS = ("dev", "test")
ARCHIVE_MD5 = "713dd4c2c4ab266c846cb2804c8d9e12"


def md5(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["audio_id", "path", "benchmark", "task", "split"]
        )
        writer.writeheader()
        writer.writerows(rows)


def resolve_dataset_path(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def official_subset(index, key):
    subsets = index.get("subsets", {})
    subsets = subsets.get("store", subsets)
    subset = subsets.get(key)
    if not isinstance(subset, dict):
        raise ValueError(f"official index.json is missing subset {key}")
    items = subset.get("items", {})
    items = items.get("store", items)
    wav_list = items.get("wav_list", {})
    gold = items.get("gold", {})
    files = wav_list.get("files_list")
    gold_file = gold.get("file")
    if not isinstance(files, list) or not files:
        raise ValueError(f"official index subset {key} has no wav_list.files_list")
    if not gold_file:
        raise ValueError(f"official index subset {key} has no gold.file")
    return files, gold_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--archive", default=None)
    parser.add_argument("--archive_verified_md5", default=None)
    parser.add_argument("--skip_archive_md5", action="store_true")
    args = parser.parse_args()
    if args.archive_verified_md5 and not args.archive:
        parser.error("--archive_verified_md5 requires --archive")
    root = Path(args.dataset_root).resolve()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise FileNotFoundError(root)
    archive_md5 = None
    if args.archive:
        archive = Path(args.archive)
        if not archive.is_file():
            raise FileNotFoundError(archive)
        archive_md5 = args.archive_verified_md5 or md5(archive)
        if not args.skip_archive_md5 and archive_md5 != ARCHIVE_MD5:
            raise ValueError(f"sLM21 archive MD5 mismatch: {archive_md5} != {ARCHIVE_MD5}")

    index_path = root / "index.json"
    if not index_path.is_file():
        candidates = list(root.rglob("index.json"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"expected one official sLM21 index.json below {root}, found {len(candidates)}"
            )
        index_path = candidates[0]
        root = index_path.parent.resolve()
    with open(index_path) as handle:
        official_index = json.load(handle)

    counts = {}
    manifests = {}
    gold_files = {}
    for task in TASKS:
        for split in SPLITS:
            key = f"{task}_{split}"
            indexed_files, indexed_gold = official_subset(official_index, key)
            files = [resolve_dataset_path(root, value).resolve() for value in indexed_files]
            missing_files = [str(path) for path in files if not path.is_file()]
            if missing_files:
                raise FileNotFoundError(
                    f"{key}: {len(missing_files)} indexed WAVs are missing; first={missing_files[0]}"
                )
            gold = resolve_dataset_path(root, indexed_gold).resolve()
            if not gold.is_file():
                raise FileNotFoundError(f"{key}: official gold file is missing: {gold}")
            seen = set()
            rows = []
            for wav in files:
                audio_id = wav.stem
                if audio_id in seen:
                    raise ValueError(f"duplicate ID in {task}/{split}: {audio_id}")
                seen.add(audio_id)
                rows.append(
                    {
                        "audio_id": audio_id,
                        "path": wav.relative_to(root).as_posix(),
                        "benchmark": "slm21",
                        "task": task,
                        "split": split,
                    }
                )
            manifest = output_dir / f"{task}_{split}.csv"
            write_manifest(manifest, rows)
            counts[key] = len(rows)
            manifests[key] = str(manifest.resolve())
            gold_files[key] = str(gold)
    ready = {
        "status": "data_ready",
        "dataset": "official ZeroSpeech 2021 sLM21-dataset",
        "dataset_root": str(root),
        "archive": str(Path(args.archive).resolve()) if args.archive else None,
        "archive_md5": archive_md5,
        "archive_hash_source": (
            "preverified_by_zrc_import" if args.archive_verified_md5 else "computed_by_preparer"
        ),
        "expected_archive_md5": ARCHIVE_MD5,
        "counts": counts,
        "manifests": manifests,
        "official_index": str(index_path.resolve()),
        "gold_files": gold_files,
    }
    with open(output_dir / "READY.json", "w") as handle:
        json.dump(ready, handle, indent=2, sort_keys=True)
    print(json.dumps(ready, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
