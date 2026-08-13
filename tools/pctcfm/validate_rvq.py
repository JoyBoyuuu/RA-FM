#!/usr/bin/env python3
"""Validate PC-TCFM RVQ adapters against cached real Mimi on one GPU."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import MimiModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tcfm_utils import TCFMDumpDataset, configure_flowhead_trainable, flow_endpoint_from_velocity, tcfm_collate
from tools.pctcfm.rvq import MimiRVQAdapter
from tools.training.train_tcfm_flowhead import load_flowhead


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("real Mimi validation requires a Slurm GPU")
    device = torch.device("cuda")
    torch.manual_seed(1729)
    torch.cuda.manual_seed_all(1729)
    torch.cuda.reset_peak_memory_stats()

    mimi = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    mean = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_mean.npy")).float()
    std = torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_std.npy")).float()
    adapter = MimiRVQAdapter(mimi, mean, std, num_quantizers=16).to(device)
    data = TCFMDumpDataset(args.dump)
    batch = next(iter(DataLoader(data, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)))
    batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    target = batch["x1"]

    hard = adapter.hard(target)
    raw_bct = adapter.unnormalize(target).transpose(1, 2)
    native_codes = mimi.quantizer.encode(raw_bct, 16)
    native_projection = mimi.quantizer.decode(native_codes.transpose(0, 1)).transpose(1, 2)
    exact_codes = torch.equal(hard.codes_btk, native_codes.permute(1, 2, 0))
    exact_projection = torch.equal(hard.projected_btc, native_projection)
    if not exact_codes or not exact_projection:
        raise RuntimeError("PC-TCFM hard adapter does not exactly reproduce Mimi")

    sweep = []
    for temperature in (1.0, 0.5, 0.2, 0.1, 0.05, 0.03):
        torch.cuda.synchronize()
        start = time.perf_counter()
        soft = adapter.soft(target, temperature, chunk_size=512)
        torch.cuda.synchronize()
        sweep.append({
            "temperature": temperature,
            "soft_hard_rmse": float((soft.projected_btc - hard.projected_btc).square().mean().sqrt()),
            "soft_hard_cosine": float(torch.nn.functional.cosine_similarity(
                soft.projected_btc.float(), hard.projected_btc.float(), dim=-1
            ).mean()),
            "seconds": time.perf_counter() - start,
        })

    latent = target.detach().clone().requires_grad_(True)
    soft = adapter.soft(latent, 0.1, chunk_size=512, return_probabilities=True)
    soft_loss = soft.projected_btc.square().mean()
    soft_loss.backward()
    soft_gradient_finite = latent.grad is not None and torch.isfinite(latent.grad).all().item()
    soft_gradient_norm = float(latent.grad.float().norm())
    latent.grad = None
    straight = adapter.straight_through(latent, 0.1, chunk_size=512)
    straight_exact = torch.equal(straight.projected_btc.detach(), adapter.hard(latent).projected_btc)
    straight.projected_btc.square().mean().backward()
    straight_gradient_finite = latent.grad is not None and torch.isfinite(latent.grad).all().item()
    straight_gradient_norm = float(latent.grad.float().norm())

    flowhead, conf = load_flowhead(args.base_checkpoint, args.config, device)
    configure_flowhead_trainable(flowhead, "adapter", rank=4, alpha=8, dropout=0.05)
    trainable = [parameter for parameter in flowhead.parameters() if parameter.requires_grad]
    velocity = flowhead(batch["x_tau"], batch["tau"], batch["z_t"])
    endpoint = flow_endpoint_from_velocity(
        batch["x_tau"], batch["tau"], velocity, batch["x0"], float(conf.optimizer.sigma_min)
    )
    projected = adapter.soft(endpoint, 0.1, chunk_size=512).projected_btc
    projected_target = hard.projected_btc.detach()
    flow_loss = (projected - projected_target).square().mean()
    flow_gradients = torch.autograd.grad(flow_loss, trainable, allow_unused=True)
    flow_gradient_norm = float(torch.stack([
        gradient.float().square().sum() for gradient in flow_gradients if gradient is not None
    ]).sum().sqrt())

    with torch.autocast("cuda", dtype=torch.bfloat16):
        mixed = adapter.soft(target.to(torch.bfloat16), 0.1, chunk_size=512).projected_btc
    mixed_precision_finite = bool(torch.isfinite(mixed).all().item())
    frozen = all(not parameter.requires_grad and parameter.grad is None for parameter in mimi.parameters())
    result = {
        "status": "completed",
        "exact_hard_codes": exact_codes,
        "exact_hard_projection": exact_projection,
        "straight_through_hard_forward_exact": straight_exact,
        "soft_gradient_finite": bool(soft_gradient_finite),
        "soft_gradient_norm": soft_gradient_norm,
        "straight_gradient_finite": bool(straight_gradient_finite),
        "straight_gradient_norm": straight_gradient_norm,
        "flowhead_gradient_norm": flow_gradient_norm,
        "flowhead_gradient_nonzero": flow_gradient_norm > 0,
        "mimi_frozen": frozen,
        "mixed_precision_finite": mixed_precision_finite,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "temperature_sweep": sweep,
        "batch_size": args.batch_size,
        "frames": int(target.shape[1]),
    }
    required = [exact_codes, exact_projection, straight_exact, soft_gradient_finite,
                straight_gradient_finite, flow_gradient_norm > 0, frozen, mixed_precision_finite]
    if not all(required):
        raise RuntimeError(f"RVQ validation gate failed: {result}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True))
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
