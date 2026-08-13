import argparse
import csv
import math
import statistics
from pathlib import Path


METRIC_KEYS = [
    "wer",
    "cer",
    "boundary_mfcc_jump",
    "boundary_f0_jump",
    "energy_jump",
    "silence_ratio",
    "wavlm_fsd",
    "speaker_similarity",
    "learned_ssm_nll_mean",
    "learned_ssm_nll_boundary_region",
    "endpoint_speed_rms",
    "endpoint_accel_rms",
    "endpoint_curvature_mean",
]


def fval(x):
    if x in (None, "", "None", "nan"):
        return None
    try:
        value = float(x)
    except Exception:
        return None
    return None if math.isnan(value) else value


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize_method(method_dir):
    rows = read_rows(method_dir / "per_sample_metrics.csv")
    out = {"method": method_dir.name, "n_samples": len(rows)}
    for key in METRIC_KEYS:
        vals = [fval(row.get(key)) for row in rows]
        vals = [v for v in vals if v is not None]
        out[f"{key}_mean"] = sum(vals) / len(vals) if vals else None
        out[f"{key}_std"] = statistics.pstdev(vals) if len(vals) > 1 else 0.0 if vals else None
        out[f"{key}_n"] = len(vals)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_csv", default=None)
    parser.add_argument("--output_md", default=None)
    args = parser.parse_args()

    root = Path(args.root)
    method_dirs = sorted(p.parent for p in root.glob("*/per_sample_metrics.csv"))
    rows = [summarize_method(p) for p in method_dirs]
    base = next((r for r in rows if r["method"] == "base_flow_slm"), None)
    lora = next((r for r in rows if r["method"] == "lora_only_best"), None)
    for row in rows:
        for key in METRIC_KEYS:
            mean = f"{key}_mean"
            if base and row.get(mean) is not None and base.get(mean) is not None:
                row[f"{key}_delta_vs_base"] = row[mean] - base[mean]
            if lora and row.get(mean) is not None and lora.get(mean) is not None:
                row[f"{key}_delta_vs_lora"] = row[mean] - lora[mean]

    out_csv = Path(args.output_csv) if args.output_csv else root / "decoded_audio_eval_summary.csv"
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    out_md = Path(args.output_md) if args.output_md else root / "decoded_audio_eval_summary.md"
    main_cols = [
        "method",
        "n_samples",
        "wer_mean",
        "cer_mean",
        "boundary_mfcc_jump_mean",
        "boundary_f0_jump_mean",
        "energy_jump_mean",
        "silence_ratio_mean",
        "wavlm_fsd_mean",
        "speaker_similarity_mean",
    ]
    with open(out_md, "w") as f:
        f.write("# Decoded Audio Evaluation Summary\n\n")
        f.write(f"Root: `{root}`\n\n")
        f.write("| " + " | ".join(main_cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(main_cols)) + " |\n")
        for row in rows:
            vals = []
            for col in main_cols:
                value = row.get(col)
                vals.append(f"{value:.6f}" if isinstance(value, float) else str(value))
            f.write("| " + " | ".join(vals) + " |\n")
        f.write("\n## Delta vs LoRA-only\n\n")
        delta_cols = [
            "method",
            "wer_delta_vs_lora",
            "cer_delta_vs_lora",
            "boundary_mfcc_jump_delta_vs_lora",
            "wavlm_fsd_delta_vs_lora",
            "speaker_similarity_delta_vs_lora",
        ]
        f.write("| " + " | ".join(delta_cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(delta_cols)) + " |\n")
        for row in rows:
            vals = []
            for col in delta_cols:
                value = row.get(col)
                vals.append(f"{value:.6f}" if isinstance(value, float) else str(value))
            f.write("| " + " | ".join(vals) + " |\n")
    print(out_csv)
    print(out_md)


if __name__ == "__main__":
    main()
