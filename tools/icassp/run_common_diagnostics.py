#!/usr/bin/env python3
"""Matched Base/CFM/TCFM endpoint, flow-time, event, and chunk diagnostics."""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tcfm_utils import TCFMDumpDataset, load_flowhead_adaptation, tcfm_collate
from tools.icassp.events import expand_event_mask, token_change_mask
from tools.icassp.flow_time import flow_state
from tools.training.train_tcfm_flowhead import load_flowhead


def load_adaptation(base, checkpoint: Path, device):
    model = copy.deepcopy(base)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    load_flowhead_adaptation(model, payload)
    return model.to(device).float().eval()


def masked_sample_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    weight = mask.to(value)
    dimensions = tuple(range(1, value.ndim))
    return (value * weight).sum(dimensions) / weight.sum(dimensions).clamp_min(1.0)


def error_metrics(endpoint, target, mask):
    error = endpoint - target
    result = {
        "endpoint_l1": masked_sample_mean(error.abs(), mask),
        "endpoint_l2": masked_sample_mean(error.square(), mask).sqrt(),
    }
    if endpoint.shape[1] >= 2:
        delta = (endpoint[:, 1:] - endpoint[:, :-1]) - (target[:, 1:] - target[:, :-1])
        result["motion_l1"] = masked_sample_mean(delta.abs(), mask[:, 1:] & mask[:, :-1])
    else:
        result["motion_l1"] = torch.zeros(endpoint.shape[0], device=endpoint.device)
    if endpoint.shape[1] >= 3:
        dd_endpoint = endpoint[:, 2:] - 2 * endpoint[:, 1:-1] + endpoint[:, :-2]
        dd_target = target[:, 2:] - 2 * target[:, 1:-1] + target[:, :-2]
        dd_mask = mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
        result["shape_l1"] = masked_sample_mean((dd_endpoint - dd_target).abs(), dd_mask)
    else:
        result["shape_l1"] = torch.zeros(endpoint.shape[0], device=endpoint.device)
    return result


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"refusing to write empty diagnostic: {path}")
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cfm-checkpoint", type=Path, required=True)
    parser.add_argument("--tcfm-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--canonical-tau", type=float, default=0.6)
    parser.add_argument("--flow-times", default="0.05,0.10,0.20,0.40,0.60,0.80,0.95")
    args = parser.parse_args()

    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("model diagnostics must run in a Slurm GPU allocation")
    device = torch.device("cuda")
    dataset = TCFMDumpDataset(args.dump)
    dataset.records = dataset.records[: args.limit]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)
    base, conf = load_flowhead(args.base_checkpoint, args.config, device)
    base = base.eval()
    models = {
        "base": base,
        "cfm": load_adaptation(base, args.cfm_checkpoint, device),
        "tcfm": load_adaptation(base, args.tcfm_checkpoint, device),
    }
    sigma_min = float(conf.optimizer.sigma_min)
    flow_times = [float(value) for value in args.flow_times.split(",")]
    if args.canonical_tau not in flow_times:
        flow_times.append(args.canonical_tau)
        flow_times.sort()

    endpoint_rows = []
    inconsistency_rows = []
    region_rows = []
    endpoint_records = []
    for batch in loader:
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
        target = batch["x1"]
        mask = batch["mask"]
        endpoints = {method: {} for method in models}
        for tau_value in flow_times:
            tau = torch.full(target.shape[:2], tau_value, device=device, dtype=target.dtype)
            x_tau = flow_state(batch["x0"], target, tau, sigma_min)
            for method, model in models.items():
                velocity = model(x_tau, tau, batch["z_t"])
                endpoint = x_tau + (1.0 - tau.unsqueeze(-1)) * velocity - sigma_min * batch["x0"]
                endpoints[method][tau_value] = endpoint
                metrics = error_metrics(endpoint, target, mask)
                for index, sample_id in enumerate(batch["utt_id"]):
                    endpoint_rows.append(
                        {
                            "sample_id": sample_id,
                            "training_seed": args.seed,
                            "method": method,
                            "tau": tau_value,
                            **{name: float(value[index].item()) for name, value in metrics.items()},
                        }
                    )

        for method in models:
            for first_tau, second_tau in itertools.combinations(flow_times, 2):
                first = endpoints[method][first_tau]
                second = endpoints[method][second_tau]
                endpoint_diff = masked_sample_mean((first - second).abs(), mask)
                delta_first = first[:, 1:] - first[:, :-1]
                delta_second = second[:, 1:] - second[:, :-1]
                delta_mask = mask[:, 1:] & mask[:, :-1]
                delta_diff = masked_sample_mean((delta_first - delta_second).abs(), delta_mask)
                for index, sample_id in enumerate(batch["utt_id"]):
                    inconsistency_rows.append(
                        {
                            "sample_id": sample_id,
                            "training_seed": args.seed,
                            "method": method,
                            "tau_a": first_tau,
                            "tau_b": second_tau,
                            "endpoint_l1": float(endpoint_diff[index].item()),
                            "motion_l1": float(delta_diff[index].item()),
                        }
                    )

        canonical = {method: values[args.canonical_tau] for method, values in endpoints.items()}
        q0_events = token_change_mask(batch["q0_target"]) if "q0_target" in batch else torch.zeros_like(mask)
        regions = {
            "q0_event": q0_events & mask,
            "q0_neighborhood_80ms": expand_event_mask(q0_events, 1).bool() & mask,
            "non_q0_event": (~expand_event_mask(q0_events, 1).bool()) & mask,
            "continuation_boundary_160ms": (torch.arange(mask.shape[1], device=device)[None] < 2) & mask,
        }
        for chunk_frames in (6, 13, 25):
            location = torch.arange(mask.shape[1], device=device)
            regions[f"chunk_proxy_{chunk_frames}_frames"] = (
                ((location % chunk_frames) <= 1) | ((location % chunk_frames) >= chunk_frames - 1)
            )[None] & mask
        for method, endpoint in canonical.items():
            for region, region_mask in regions.items():
                metrics = error_metrics(endpoint, target, region_mask)
                for index, sample_id in enumerate(batch["utt_id"]):
                    region_rows.append(
                        {
                            "sample_id": sample_id,
                            "training_seed": args.seed,
                            "method": method,
                            "region": region,
                            "frames": int(region_mask[index].sum().item()),
                            **{name: float(value[index].item()) for name, value in metrics.items()},
                        }
                    )
        for index, sample_id in enumerate(batch["utt_id"]):
            length = int(batch["lengths"][index].item())
            endpoint_records.append(
                {
                    "sample_id": sample_id,
                    "length": length,
                    "target": target[index, :length].float().cpu(),
                    "base": canonical["base"][index, :length].float().cpu(),
                    "cfm_drift": canonical["cfm"][index, :length].float().cpu(),
                    "tcfm": canonical["tcfm"][index, :length].float().cpu(),
                    "q0_target": batch["q0_target"][index, :length].cpu() if "q0_target" in batch else None,
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "flow_time_endpoint.csv", endpoint_rows)
    write_csv(args.output_dir / "flow_time_inconsistency.csv", inconsistency_rows)
    write_csv(args.output_dir / "event_chunk_regions.csv", region_rows)
    endpoint_path = args.output_dir / "canonical_endpoints.pt"
    temporary = endpoint_path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(
        {
            "records": endpoint_records,
            "meta": {
                "seed": args.seed,
                "canonical_tau": args.canonical_tau,
                "source_meta": dataset.meta,
                "cfm_field_alias": "cfm_drift is the matched CFM full-FlowHead baseline",
                "representation": "Flow-normalized pre-RVQ Mimi endpoint [T,512]",
            },
        },
        temporary,
    )
    os.replace(temporary, endpoint_path)
    completion = {
        "status": "completed",
        "samples": len(endpoint_records),
        "seed": args.seed,
        "flow_times": flow_times,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "outputs": ["canonical_endpoints.pt", "flow_time_endpoint.csv", "flow_time_inconsistency.csv", "event_chunk_regions.csv"],
    }
    (args.output_dir / "completed.json.tmp").write_text(json.dumps(completion, indent=2, sort_keys=True))
    os.replace(args.output_dir / "completed.json.tmp", args.output_dir / "completed.json")
    print(json.dumps(completion, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
