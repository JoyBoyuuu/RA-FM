#!/usr/bin/env python3
"""Compute fixed training-derived PC-TCFM descriptor normalization."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import MimiModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tcfm_utils import TCFMDumpDataset, tcfm_collate
from tools.disttcfm.descriptors import deterministic_projection
from tools.pctcfm.descriptors import hard_change_targets, projected_descriptors, transition_descriptor
from tools.pctcfm.rvq import MimiRVQAdapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-quantizers", type=int, default=16)
    parser.add_argument("--projection-dim", type=int, default=16)
    parser.add_argument("--projection-seed", type=int, default=1729)
    parser.add_argument("--local-window-frames", type=int, default=6)
    parser.add_argument("--local-max-frames", type=int, default=62)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Mimi descriptor statistics require a Slurm GPU")
    device = torch.device("cuda")
    mimi = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    mean = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_mean.npy")).float()
    std = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_std.npy")).float()
    adapter = MimiRVQAdapter(mimi, mean, std, args.num_quantizers).to(device)
    projection = deterministic_projection(512, args.projection_dim, args.projection_seed, device=device)
    dataset = TCFMDumpDataset(args.dump)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)
    projected_rows, transition_rows = [], []
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            target = adapter.hard(batch["x1"])
            prefix = adapter.hard(batch["prefix_last_two"])
            pooled, local = projected_descriptors(
                adapter.normalize(target.projected_btc), batch["mask"],
                prefix_last_two=adapter.normalize(prefix.projected_btc),
                vector_projection=projection,
                local_window_frames=args.local_window_frames,
                local_max_frames=args.local_max_frames,
            )
            pair_mask = batch["mask"][:, 1:] & batch["mask"][:, :-1]
            transitions = transition_descriptor(hard_change_targets(target.codes_btk), pair_mask)
            projected_rows.append(torch.cat([pooled, local], -1).cpu())
            transition_rows.append(transitions.cpu())
            print(f"stats_batches={index + 1}/{len(loader)}", flush=True)
    projected = torch.cat(projected_rows).float()
    transition = torch.cat(transition_rows).float()
    payload = {
        "source_dump": str(args.dump.resolve()),
        "records": len(dataset),
        "num_quantizers": args.num_quantizers,
        "projection_dim": args.projection_dim,
        "projection_seed": args.projection_seed,
        "local_window_frames": args.local_window_frames,
        "local_max_frames": args.local_max_frames,
        "projected_width": projected.shape[1],
        "transition_width": transition.shape[1],
        "projected_center": projected.mean(0),
        "projected_scale": projected.std(0, unbiased=False).clamp_min(1e-4),
        "transition_center": transition.mean(0),
        "transition_scale": transition.std(0, unbiased=False).clamp_min(1e-4),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, args.output)
    summary = {key: value for key, value in payload.items() if not torch.is_tensor(value)}
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
