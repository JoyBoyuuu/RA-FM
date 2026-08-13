#!/usr/bin/env python3
"""Dump paired full-dimensional endpoints from frozen matched checkpoints."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tcfm_utils import (
    TCFMDumpDataset,
    flow_endpoint_from_velocity,
    inject_lora,
    tcfm_collate,
)
from tools.training.train_tcfm_flowhead import load_flowhead


def load_adapter(base: torch.nn.Module, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = payload.get("args", {})
    model = copy.deepcopy(base)
    inject_lora(
        model,
        rank=int(config.get("lora_rank", 4)),
        alpha=int(config.get("lora_alpha", 8)),
        dropout=float(config.get("lora_dropout", 0.05)),
    )
    missing, unexpected = model.load_state_dict(payload["lora_state"], strict=False)
    unexpected_lora = [key for key in unexpected if "lora_" in key]
    if unexpected_lora:
        raise RuntimeError(f"unloaded LoRA tensors in {checkpoint}: {unexpected_lora[:5]}")
    if not any("lora_" in key for key in model.state_dict()):
        raise RuntimeError(f"no LoRA modules were injected for {checkpoint}")
    return model.to(device).float().eval()


def canonical_sample_id(sample_id: str) -> str:
    for split in ("test-clean", "test-other", "dev-clean"):
        doubled = f"{split}_{split}_"
        if sample_id.startswith(doubled):
            return f"{split}_{sample_id[len(doubled):]}"
    return sample_id


@torch.no_grad()
def append_endpoints(
    records: list[dict],
    dataset: TCFMDumpDataset,
    model: torch.nn.Module,
    field: str,
    sigma_min: float,
    device: torch.device,
    batch_size: int,
) -> None:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=tcfm_collate)
    offset = 0
    for batch in loader:
        tensors = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        velocity = model(tensors["x_tau"], tensors["tau"], tensors["z_t"])
        endpoint = flow_endpoint_from_velocity(
            tensors["x_tau"], tensors["tau"], velocity, tensors["x0"], sigma_min
        ).float().cpu()
        for index, sample_id in enumerate(batch["utt_id"]):
            length = int(batch["lengths"][index].item())
            record = records[offset + index]
            if record["source_id"] != sample_id:
                raise RuntimeError(
                    f"sample alignment changed at {offset + index}: "
                    f"{record['source_id']} != {sample_id}"
                )
            record[field] = endpoint[index, :length].contiguous()
        offset += len(batch["utt_id"])
    if offset != len(records):
        raise RuntimeError(f"endpoint row count mismatch: {offset} != {len(records)}")


def initial_records(dataset: TCFMDumpDataset) -> list[dict]:
    records = []
    for source in dataset.records:
        length = int(source["length"])
        record = {
            "sample_id": canonical_sample_id(source["utt_id"]),
            "source_id": source["utt_id"],
            "length": length,
            "target": source["x1"][:length].float().contiguous(),
            "prefix_last_two": source["prefix_last_two"].float().contiguous(),
        }
        for key in ("q0_target", "token_mask"):
            if key in source:
                record[key] = source[key][:length].clone()
        records.append(record)
    return records


def validate(records: list[dict], include_base: bool = False) -> None:
    required = ("target", "cfm_drift", "tcfm", "base") if include_base else ("target", "cfm_drift", "tcfm")
    for index, record in enumerate(records):
        length = int(record["length"])
        shapes = []
        for field in required:
            value = record.get(field)
            if value is None:
                raise RuntimeError(f"record {index} is missing {field}")
            if value.ndim != 2 or value.shape != (length, 512):
                raise RuntimeError(f"record {index} {field} has shape {tuple(value.shape)}")
            if not torch.isfinite(value).all():
                raise RuntimeError(f"record {index} {field} contains non-finite values")
            shapes.append(tuple(value.shape))
        if len(set(shapes)) != 1:
            raise RuntimeError(f"record {index} is not aligned: {shapes}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dump", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cfm-drift-checkpoint", type=Path, required=True)
    parser.add_argument("--tcfm-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--include-base", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TCFMDumpDataset(args.input_dump)
    if args.limit is not None:
        dataset.records = dataset.records[: args.limit]
    records = initial_records(dataset)
    base, conf = load_flowhead(args.base_checkpoint, args.config, device)
    base.eval()
    sigma_min = float(conf.optimizer.sigma_min)

    if args.include_base:
        append_endpoints(
            records, dataset, base, "base", sigma_min, device, args.batch_size
        )

    checkpoint_map = {
        "cfm_drift": args.cfm_drift_checkpoint,
        "tcfm": args.tcfm_checkpoint,
    }
    for field, checkpoint in checkpoint_map.items():
        model = load_adapter(base, checkpoint, device)
        append_endpoints(
            records, dataset, model, field, sigma_min, device, args.batch_size
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    validate(records, include_base=args.include_base)
    payload = {
        "records": records,
        "meta": {
            "representation": "Flow-normalized pre-RVQ Mimi endpoint [T,512]",
            "representation_kind": "teacher_forced_single_flow_state_endpoint",
            "not_autoregressive_generation": True,
            "source_dump": str(args.input_dump.resolve()),
            "source_meta": dataset.meta,
            "seed": args.seed,
            "sigma_min": sigma_min,
            "base_checkpoint": str(args.base_checkpoint.resolve()),
            "includes_aligned_base_endpoint": args.include_base,
            "cfm_drift_checkpoint": str(args.cfm_drift_checkpoint.resolve()),
            "tcfm_checkpoint": str(args.tcfm_checkpoint.resolve()),
            "num_records": len(records),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, args.output)
    summary = {
        "output": str(args.output),
        "records": len(records),
        "frames": sum(int(record["length"]) for record in records),
        "seed": args.seed,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
