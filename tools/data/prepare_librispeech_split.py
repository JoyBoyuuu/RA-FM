import argparse
import csv
from pathlib import Path

import torchaudio


def write_prompt_csv(root: Path, split: str, output_csv: Path, prompt_length: float, min_duration: float):
    flacs = sorted((root / split).glob("*/*/*.flac"))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "prompt_length", "duration_sec"])
        writer.writeheader()
        for path in flacs:
            info = torchaudio.info(str(path))
            duration = info.num_frames / info.sample_rate
            if duration < min_duration:
                continue
            writer.writerow(
                {
                    "path": str(path.relative_to(root)),
                    "prompt_length": f"{prompt_length:.1f}",
                    "duration_sec": f"{duration:.6f}",
                }
            )
    with open(output_csv, newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="__RAFM_WORK__/cache/torchaudio")
    parser.add_argument(
        "--split",
        required=True,
        choices=["train-clean-100", "dev-clean", "dev-other", "test-clean", "test-other"],
    )
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--prompt_length", type=float, default=3.0)
    parser.add_argument("--min_duration", type=float, default=0.0)
    parser.add_argument("--download", type=lambda x: str(x).lower() == "true", default=True)
    args = parser.parse_args()

    root = Path(args.root)
    if args.download:
        torchaudio.datasets.LIBRISPEECH(str(root), url=args.split, download=True)
    libri_root = root / "LibriSpeech"
    count = write_prompt_csv(libri_root, args.split, Path(args.output_csv), args.prompt_length, args.min_duration)
    print(f"split={args.split} flacs={count} output_csv={args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
