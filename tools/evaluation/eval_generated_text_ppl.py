"""Compute generated-transcript perplexity with a fixed causal text LM."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def perplexity(text, tokenizer, model, device, max_length):
    text = (text or "").strip()
    if not text:
        return None, 0
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encoded.input_ids.to(device)
    if input_ids.shape[1] < 2:
        return None, int(input_ids.shape[1])
    loss = model(input_ids=input_ids, labels=input_ids).loss.float()
    return float(torch.exp(loss.clamp_max(math.log(1e6))).item()), int(input_ids.shape[1])


def bootstrap(values, draws, seed):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(draws, len(values)), replace=True).mean(1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--text_column", default="generated_future_text")
    parser.add_argument("--model_name", default="gpt2")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--bootstrap_draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("genPPL model inference must run in a Slurm GPU allocation")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, local_files_only=args.local_files_only
    ).to(device).eval()

    rows = read_rows(args.input_csv)
    output = []
    for row in rows:
        value, token_count = perplexity(row.get(args.text_column), tokenizer, model, device, args.max_length)
        output.append(
            {
                "sample_id": row["sample_id"],
                "prompt_id": row.get("prompt_id"),
                "method": row.get("method"),
                "training_seed": row.get("training_seed", 0),
                "inference_seed": row.get("inference_seed", row.get("seed")),
                "transcript": row.get(args.text_column, ""),
                "genppl": value,
                "text_lm_tokens": token_count,
                "text_lm": args.model_name,
            }
        )
    write_rows(output_dir / "per_sample_genppl.csv", output)
    values = [row["genppl"] for row in output if row["genppl"] is not None]
    summary = {
        "model": args.model_name,
        "n": len(values),
        "empty_or_too_short": len(output) - len(values),
        "mean": float(np.mean(values)) if values else None,
        "median": float(np.median(values)) if values else None,
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "bootstrap_ci95": bootstrap(values, args.bootstrap_draws, args.seed) if values else None,
        "interpretation": "Generated-transcript linguistic-plausibility diagnostic; not an acoustic-quality score.",
    }
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
