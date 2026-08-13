"""Collect official sWUGGY/sBLIMP system/seed summaries into tables."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--base_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    paths = list(Path(args.root).glob("*/seed_*/submission/official_summary.json"))
    paths.append(Path(args.base_dir) / "submission/official_summary.json")
    rows = []
    for path in sorted(paths):
        if not path.is_file():
            raise FileNotFoundError(path)
        summary = json.loads(path.read_text())
        score_root = path.parent.parent
        system = score_root.parts[-2]
        seed = score_root.parts[-1].removeprefix("seed_")
        rows.append(
            {
                "system": system,
                "training_seed": seed,
                "swuggy_dev": summary["swuggy_dev"]["accuracy"],
                "swuggy_dev_pairs": summary["swuggy_dev"]["pairs"],
                "swuggy_test": summary["swuggy_test"]["accuracy"],
                "swuggy_test_pairs": summary["swuggy_test"]["pairs"],
                "sblimp_dev": summary["sblimp_dev"]["accuracy"],
                "sblimp_dev_pairs": summary["sblimp_dev"]["pairs"],
                "sblimp_test": summary["sblimp_test"]["accuracy"],
                "sblimp_test_pairs": summary["sblimp_test"]["pairs"],
                "shared_from_base": (score_root / "SHARED_OFFICIAL_RESULT.json").is_file(),
            }
        )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "zerospeech_summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(output / "zerospeech_summary.md", "w") as handle:
        handle.write("| System | Seed | sWUGGY dev | sWUGGY test | sBLIMP dev | sBLIMP test | Shared Base |\n")
        handle.write("| --- | ---: | ---: | ---: | ---: | ---: | --- |\n")
        for row in rows:
            handle.write(
                f"| {row['system']} | {row['training_seed']} | {row['swuggy_dev']} | "
                f"{row['swuggy_test']} | {row['sblimp_dev']} | {row['sblimp_test']} | "
                f"{row['shared_from_base']} |\n"
            )
    print(f"summarized {len(rows)} official ZeroSpeech rows in {output}")


if __name__ == "__main__":
    main()
