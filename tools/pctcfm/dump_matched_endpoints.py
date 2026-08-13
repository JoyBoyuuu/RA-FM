#!/usr/bin/env python3
"""Dump matched endpoints for C0, C1, M3, and E3 from one fixed flow dump."""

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

from tcfm_utils import TCFMDumpDataset, flow_endpoint_from_velocity, inject_lora, tcfm_collate
from tools.training.train_tcfm_flowhead import load_flowhead


SYSTEMS = ("C0", "C1", "M3", "E3")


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
    _, unexpected = model.load_state_dict(payload["lora_state"], strict=False)
    unexpected_lora = [key for key in unexpected if "lora_" in key]
    if unexpected_lora:
        raise RuntimeError(f"unloaded LoRA tensors in {checkpoint}: {unexpected_lora[:5]}")
    return model.to(device).float().eval()


def records_from_dataset(dataset: TCFMDumpDataset) -> list[dict]:
    records = []
    for source in dataset.records:
        length = int(source["length"])
        record = {
            "sample_id": source["utt_id"],
            "length": length,
            "target": source["x1"][:length].float().contiguous(),
            "prefix_last_two": source["prefix_last_two"].float().contiguous(),
        }
        if "token_mask" in source:
            record["token_mask"] = source["token_mask"][:length].clone()
        if "q0_target" in source:
            record["q0_target"] = source["q0_target"][:length].clone()
        records.append(record)
    return records


@torch.inference_mode()
def append_endpoint(
    records: list[dict],
    dataset: TCFMDumpDataset,
    model: torch.nn.Module,
    name: str,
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
        for index, utterance in enumerate(batch["utt_id"]):
            record = records[offset + index]
            if record["sample_id"] != utterance:
                raise RuntimeError(f"sample order mismatch: {record['sample_id']} != {utterance}")
            length = int(record["length"])
            record[name] = endpoint[index, :length].contiguous()
        offset += len(batch["utt_id"])
    if offset != len(records):
        raise RuntimeError(f"row count mismatch for {name}: {offset} != {len(records)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dump", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    for system in SYSTEMS:
        parser.add_argument(f"--{system.lower()}-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("endpoint model computation must run in a Slurm GPU allocation")
    dataset = TCFMDumpDataset(args.input_dump)
    if args.limit is not None:
        dataset.records = dataset.records[: args.limit]
    records = records_from_dataset(dataset)
    base, conf = load_flowhead(args.base_checkpoint, args.config, device)
    base.eval()
    sigma_min = float(conf.optimizer.sigma_min)

    checkpoint_map = {
        system: getattr(args, f"{system.lower()}_checkpoint") for system in SYSTEMS
    }
    for system, checkpoint in checkpoint_map.items():
        model = load_adapter(base, checkpoint, device)
        append_endpoint(records, dataset, model, system, sigma_min, device, args.batch_size)
        del model
        torch.cuda.empty_cache()

    for record in records:
        expected = (int(record["length"]), 512)
        for field in ("target", *SYSTEMS):
            value = record[field]
            if tuple(value.shape) != expected or not torch.isfinite(value).all():
                raise RuntimeError(f"invalid {field} tensor for {record['sample_id']}: {value.shape}")

    payload = {
        "records": records,
        "meta": {
            "representation": "Flow-normalized pre-RVQ Mimi endpoint [T,512]",
            "rvq_adapter": "raw_btc=normalized_btc*std+mean; raw_bct=raw_btc.transpose(1,2)",
            "teacher_forced_single_flow_state": True,
            "source_dump": str(args.input_dump.resolve()),
            "source_meta": dataset.meta,
            "seed": args.seed,
            "sigma_min": sigma_min,
            "base_checkpoint": str(args.base_checkpoint.resolve()),
            "checkpoints": {key: str(value.resolve()) for key, value in checkpoint_map.items()},
            "systems": list(SYSTEMS),
            "records": len(records),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, args.output)
    summary = {
        "output": str(args.output.resolve()),
        "records": len(records),
        "frames": sum(int(record["length"]) for record in records),
        "seed": args.seed,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
