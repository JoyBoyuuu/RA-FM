#!/usr/bin/env python3
"""Evaluate aligned flow-induced endpoint estimates on an existing endpoint dump.

These are teacher-forced, single-state endpoint estimates, not autoregressive ODE
generation. The distinction is recorded in every output payload.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import munch
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKUP_ROOT = REPO_ROOT.parent / "flow-slm_removed_non_tcfm_20260720" / "root_files"
for path in (REPO_ROOT, BACKUP_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from endpoint_ssm_utils import flow_endpoint_from_velocity, inject_lora
from trainer import LanguageModeling


def load_conf(path: Path):
    with path.open() as handle:
        return munch.munchify(yaml.safe_load(handle))


def load_base(ckpt_path: Path, conf_path: Path, device: torch.device):
    conf = load_conf(conf_path)
    model_args = type("Args", (), {})()
    lm = LanguageModeling(model_args, conf)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "epoch" in state:
        state = state["state_dict"]
    lm.load_state_dict(state, strict=False)
    return lm.loss_fn.net.to(device).float().eval(), conf


def load_adapter(base, path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    adapter_args = checkpoint.get("args", {})
    model = copy.deepcopy(base).to(device).float().eval()
    inject_lora(
        model,
        target=adapter_args.get("lora_target", "all_linear"),
        rank=int(adapter_args.get("lora_rank", 4)),
        alpha=int(adapter_args.get("lora_alpha", 8)),
        dropout=float(adapter_args.get("lora_dropout", 0.05)),
    )
    model.load_state_dict(checkpoint["lora_state"], strict=False)
    return model.eval()


def collate(records: list[dict]) -> tuple[dict, list[int]]:
    lengths = [int(record["length"]) for record in records]
    maximum = max(lengths)
    batch = {}
    for key in ("x1", "x0", "tau", "x_tau", "z_t"):
        values = []
        for record, length in zip(records, lengths):
            value = record[key][:length]
            values.append(F.pad(value, (0, 0, 0, maximum - length)) if value.ndim == 2 else F.pad(value, (0, maximum - length)))
        batch[key] = torch.stack(values)
    return batch, lengths


@torch.no_grad()
def evaluate(model, records: list[dict], device: torch.device, batch_size: int, sigma_min: float) -> list[dict]:
    output = []
    for start in range(0, len(records), batch_size):
        source = records[start : start + batch_size]
        batch, lengths = collate(source)
        batch = {key: value.to(device).float() for key, value in batch.items()}
        velocity = model(batch["x_tau"], batch["tau"], batch["z_t"])
        endpoint = flow_endpoint_from_velocity(
            batch["x_tau"], batch["tau"], velocity, x0=batch["x0"], sigma_min=sigma_min
        ).cpu()
        for index, (record, length) in enumerate(zip(source, lengths)):
            new_record = {
                "utt_id": record.get("utt_id", str(start + index)),
                "length": length,
                "x1": endpoint[index, :length].clone(),
            }
            for key in ("q0_target", "q0_pred", "q0_confidence", "q0_entropy", "q0_correct", "token_mask"):
                if key in record:
                    new_record[key] = record[key][:length].clone()
            output.append(new_record)
    return output


def save(path: Path, records: list[dict], method: str, source: Path, checkpoint: str, sigma_min: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "records": records,
            "meta": {
                "method": method,
                "coordinate": "flow_normalized",
                "representation_kind": "teacher_forced_flow_induced_endpoint_estimate",
                "not_autoregressive_generation": True,
                "source_dump": str(source),
                "checkpoint": checkpoint,
                "sigma_min": sigma_min,
                "num_records": len(records),
            },
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dump", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", action="append", default=[], help="method=checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-utterances", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    complete = args.output_dir / "COMPLETE"
    if args.resume and complete.exists():
        print(f"already complete: {args.output_dir}")
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.input_dump, map_location="cpu", weights_only=False)
    source_records = payload["records"][: args.max_utterances]
    base, conf = load_base(args.base_checkpoint, args.config, device)
    sigma_min = float(conf.optimizer.sigma_min)

    target_records = []
    for source in source_records:
        length = int(source["length"])
        record = {"utt_id": source["utt_id"], "length": length, "x1": source["x1"][:length].clone()}
        for key in ("q0_target", "q0_pred", "q0_confidence", "q0_entropy", "q0_correct", "token_mask"):
            if key in source:
                record[key] = source[key][:length].clone()
        target_records.append(record)
    save(args.output_dir / "ground_truth.pt", target_records, "ground_truth", args.input_dump, "Mimi encoder target", sigma_min)
    base_records = evaluate(base, source_records, device, args.batch_size, sigma_min)
    save(args.output_dir / "base_flow_slm.pt", base_records, "base_flow_slm", args.input_dump, str(args.base_checkpoint), sigma_min)

    for spec in args.adapter:
        method, checkpoint_text = spec.split("=", 1)
        checkpoint = Path(checkpoint_text)
        model = load_adapter(base, checkpoint, device)
        records = evaluate(model, source_records, device, args.batch_size, sigma_min)
        save(args.output_dir / f"{method}.pt", records, method, args.input_dump, str(checkpoint), sigma_min)
        del model
        torch.cuda.empty_cache()
    complete.touch()


if __name__ == "__main__":
    main()
