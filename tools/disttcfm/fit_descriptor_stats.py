#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tcfm_utils import TCFMDumpDataset, tcfm_collate
from tools.disttcfm.descriptors import (
    deterministic_projection,
    local_window_descriptor,
    pooled_trajectory_descriptor,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--descriptor-dim", type=int, default=16)
    parser.add_argument("--projection-seed", type=int, default=1729)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--local-window-frames", type=int, default=6)
    parser.add_argument("--local-max-frames", type=int, default=62)
    args = parser.parse_args()
    dataset = TCFMDumpDataset(args.dump)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)
    projection = deterministic_projection(512, args.descriptor_dim, args.projection_seed)
    descriptors = []
    local_descriptors = []
    with torch.no_grad():
        for batch in loader:
            descriptors.append(
                pooled_trajectory_descriptor(
                    batch["x1"],
                    batch["mask"],
                    prefix_last_two=batch["prefix_last_two"],
                    vector_projection=projection,
                ).float()
            )
            local_descriptors.append(
                local_window_descriptor(
                    batch["x1"],
                    batch["mask"],
                    window_frames=args.local_window_frames,
                    max_frames=args.local_max_frames,
                ).float()
            )
    values = torch.cat(descriptors)
    local_values = torch.cat(local_descriptors)
    source_ids = "\n".join(row["utt_id"] for row in dataset.records).encode()
    payload = {
        "center": values.mean(0),
        "scale": values.std(0, unbiased=False).clamp_min(1e-4),
        "descriptor_dim": args.descriptor_dim,
        "projection_seed": args.projection_seed,
        "records": len(dataset),
        "source_dump": str(args.dump.resolve()),
        "source_ids_sha256": hashlib.sha256(source_ids).hexdigest(),
        "descriptor_width": values.shape[1],
        "local_center": local_values.mean(0),
        "local_scale": local_values.std(0, unbiased=False).clamp_min(1e-4),
        "local_descriptor_width": local_values.shape[1],
        "local_window_frames": args.local_window_frames,
        "local_max_frames": args.local_max_frames,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, args.output)
    print(
        {
            key: value
            for key, value in payload.items()
            if key not in {"center", "scale", "local_center", "local_scale"}
        }
    )


if __name__ == "__main__":
    main()
