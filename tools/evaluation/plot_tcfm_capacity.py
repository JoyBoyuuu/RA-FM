"""Build trainable-capacity tables and metric-versus-capacity plots."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_counts(runs_root):
    rows = []
    full_model_total = None
    for run_dir in sorted(runs_root.glob("*/seed_*")):
        metadata_paths = [
            run_dir / "training_metadata.json",
            run_dir / "checkpoints" / "training_metadata.json",
        ]
        metadata_path = next((path for path in metadata_paths if path.is_file()), None)
        if metadata_path is None:
            continue
        with open(metadata_path) as handle:
            metadata = json.load(handle)
        counts = metadata.get("parameter_counts")
        if counts:
            trainable = counts["trainable"]
            full_model_total = counts["total"]
        else:
            trainable = metadata["trainable_parameters"]
        rows.append(
            {
                "method": run_dir.parent.name,
                "training_seed": int(run_dir.name.split("_")[-1]),
                "trainable_parameters": trainable,
            }
        )
    if full_model_total is None:
        raise RuntimeError("no end-to-end metadata found to establish full model size")
    rows.append({"method": "base", "training_seed": 0, "trainable_parameters": 0})
    frame = pd.DataFrame(rows)
    frame["total_parameters"] = full_model_total
    frame["trainable_percentage"] = 100.0 * frame.trainable_parameters / full_model_total
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_root", required=True)
    parser.add_argument("--metric_summary", default=None)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    capacity = load_counts(runs_root)
    capacity.to_csv(output_dir / "parameter_capacity.csv", index=False)
    if not args.metric_summary:
        return
    metrics = pd.read_csv(args.metric_summary)
    merged = metrics.merge(capacity, on=["method", "training_seed"], how="inner")
    merged.to_csv(output_dir / "parameter_capacity_with_metrics.csv", index=False)
    for metric, part in merged.groupby("metric"):
        figure, axis = plt.subplots(figsize=(6.8, 4.2))
        for method, method_frame in part.groupby("method"):
            axis.scatter(
                method_frame.trainable_parameters,
                method_frame["mean"],
                label=method,
                s=42,
            )
        axis.set_xscale("symlog", linthresh=1e5)
        axis.set_xlabel("Trainable parameters")
        axis.set_ylabel(metric)
        axis.legend(fontsize=7, ncol=2)
        figure.tight_layout()
        safe_name = "".join(character if character.isalnum() else "_" for character in metric)
        figure.savefig(output_dir / f"capacity_{safe_name}.png", dpi=180)
        plt.close(figure)


if __name__ == "__main__":
    main()
