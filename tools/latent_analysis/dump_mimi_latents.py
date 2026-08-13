#!/usr/bin/env python3
"""Dump aligned Flow-SLM target latents and Q0 tokens from an audio manifest."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import munch
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.data.dump_endpoint_token_data import CsvAudioDataset, collate, dump_split, load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-utterances", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sr", type=int, default=24000)
    parser.add_argument("--skip-missing-audio", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and args.output.exists():
        print(f"already exists: {args.output}")
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    with args.config.open() as handle:
        conf = munch.munchify(yaml.safe_load(handle))
    model_args = argparse.Namespace(ckpt_path=str(args.checkpoint))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = load_model(model_args, conf, device)
    dataset = CsvAudioDataset(
        str(args.audio_root), str(args.manifest), sr=args.sr, skip_missing=args.skip_missing_audio
    )
    indices = list(range(min(args.max_utterances, len(dataset))))
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    records = dump_split(lm, loader, device, max_batches=None, split_name=args.split)
    payload = {
        "records": records,
        "meta": {
            "checkpoint": str(args.checkpoint),
            "config": str(args.config),
            "audio_root": str(args.audio_root),
            "manifest": str(args.manifest),
            "split": args.split,
            "num_records": len(records),
            "coordinate": "flow_normalized",
            "raw_representation": "Mimi encoder -> encoder_transformer -> downsample, before split RVQ",
            "flow_target": "(raw_mimi - static_mean) / static_std",
            "shape": "[T,512] per record",
            "frame_rate_hz": 12.5,
            "sample_rate_hz": args.sr,
            "seed": args.seed,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    with (args.output.parent / f"{args.output.stem}_metadata.json").open("w") as handle:
        json.dump(payload["meta"], handle, indent=2, sort_keys=True)
    print(f"saved {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
