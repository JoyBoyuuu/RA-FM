import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from endpoint_losses import prefix_anchored_trajectory_loss
from tcfm_utils import (
    TCFMDumpDataset,
    flow_endpoint_from_velocity,
    inject_lora,
    masked_mse,
    tcfm_collate,
)
from tools.training.train_tcfm_flowhead import load_flowhead


def adapter(base, checkpoint, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = payload.get("args", {})
    model = copy.deepcopy(base)
    inject_lora(
        model,
        rank=int(config.get("lora_rank", 4)),
        alpha=int(config.get("lora_alpha", 8)),
        dropout=float(config.get("lora_dropout", 0.05)),
    )
    model.load_state_dict(payload["lora_state"], strict=False)
    return model.to(device).eval()


def rms(value):
    return float(value.float().square().mean().sqrt().item())


def cosine(left, right):
    left = left.float().reshape(-1)
    right = right.float().reshape(-1)
    denominator = left.norm() * right.norm()
    return float((left @ right / denominator.clamp_min(1e-12)).item())


def concentration(value, boundary_frames):
    energy = value.float().square().sum(dim=-1)
    total = energy.sum().clamp_min(1e-12)
    boundary = energy[:boundary_frames].sum() / total
    return float(boundary.item()), float((1.0 - boundary).item())


def method_metrics(velocity, endpoint, target_velocity, target, base_velocity, prefix):
    mask = torch.ones(1, target.shape[0], dtype=torch.bool, device=target.device)
    trajectory = prefix_anchored_trajectory_loss(
        endpoint.unsqueeze(0),
        target.unsqueeze(0),
        mask,
        prefix.unsqueeze(0),
        boundary_frames=16,
        curvature_weight=0.5,
        direction_weight=0.1,
    )
    return {
        "cfm_loss": float(masked_mse(velocity.unsqueeze(0), target_velocity.unsqueeze(0), mask).item()),
        "endpoint_mse": float(masked_mse(endpoint.unsqueeze(0), target.unsqueeze(0), mask).item()),
        "drift": float(masked_mse(velocity.unsqueeze(0), base_velocity.unsqueeze(0), mask).item()),
        **{name: float(value.item()) for name, value in trajectory.items()},
    }


def summarize(rows):
    fields = [
        key
        for key in rows[0]
        if key != "sample_id" and all(isinstance(row.get(key), (int, float)) for row in rows)
    ]
    output = {}
    for field in fields:
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        output[field] = {
            "n": int(finite.size),
            "mean": float(finite.mean()) if finite.size else None,
            "median": float(np.median(finite)) if finite.size else None,
            "p90": float(np.quantile(finite, 0.9)) if finite.size else None,
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", required=True)
    parser.add_argument("--base_ckpt", default="checkpoints/flow_slm_1b_extended.bin")
    parser.add_argument("--conf_path", default="conf/1b_extended.yaml")
    parser.add_argument("--cfm_ckpt", required=True)
    parser.add_argument("--tcfm_ckpt", required=True)
    parser.add_argument("--cfm_drift_ckpt", default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--projection_dim", type=int, default=16)
    parser.add_argument("--projection_seed", type=int, default=2027)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base, conf = load_flowhead(args.base_ckpt, args.conf_path, device)
    base.eval()
    models = {
        "base": base,
        "cfm": adapter(base, args.cfm_ckpt, device),
        "tcfm": adapter(base, args.tcfm_ckpt, device),
    }
    if args.cfm_drift_ckpt:
        models["cfm_drift"] = adapter(base, args.cfm_drift_ckpt, device)

    dataset = TCFMDumpDataset(args.dump)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)
    sigma_min = float(conf.optimizer.sigma_min)
    rows = []
    projected = []
    projection = None

    with torch.no_grad():
        for batch in loader:
            tensor_batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            velocities = {
                name: model(tensor_batch["x_tau"], tensor_batch["tau"], tensor_batch["z_t"])
                for name, model in models.items()
            }
            endpoints = {
                name: flow_endpoint_from_velocity(
                    tensor_batch["x_tau"],
                    tensor_batch["tau"],
                    velocity,
                    tensor_batch["x0"],
                    sigma_min,
                )
                for name, velocity in velocities.items()
            }
            if projection is None:
                generator = torch.Generator(device="cpu").manual_seed(args.projection_seed)
                projection = torch.randn(
                    tensor_batch["x1"].shape[-1], args.projection_dim, generator=generator
                ).to(device) / math.sqrt(args.projection_dim)

            for index, sample_id in enumerate(batch["utt_id"]):
                length = int(batch["lengths"][index].item())
                target = tensor_batch["x1"][index, :length]
                target_velocity = tensor_batch["u_gt"][index, :length]
                prefix = tensor_batch["prefix_last_two"][index]
                row = {"sample_id": sample_id, "frames": length}
                for name in models:
                    metrics = method_metrics(
                        velocities[name][index, :length],
                        endpoints[name][index, :length],
                        target_velocity,
                        target,
                        velocities["base"][index, :length],
                        prefix,
                    )
                    row.update({f"{name}_{key}": value for key, value in metrics.items()})

                cfm_correction = endpoints["cfm"][index, :length] - endpoints["base"][index, :length]
                tcfm_correction = endpoints["tcfm"][index, :length] - endpoints["cfm"][index, :length]
                cfm_rms = rms(cfm_correction)
                tcfm_rms = rms(tcfm_correction)
                boundary_fraction, future_fraction = concentration(tcfm_correction, 16)
                row.update(
                    {
                        "cfm_correction_rms": cfm_rms,
                        "tcfm_incremental_correction_rms": tcfm_rms,
                        "incremental_to_cfm_ratio": tcfm_rms / max(cfm_rms, 1e-12),
                        "correction_cosine_alignment": cosine(cfm_correction, tcfm_correction),
                        "tcfm_boundary_energy_fraction": boundary_fraction,
                        "tcfm_post_boundary_energy_fraction": future_fraction,
                        "tcfm_correction_first_difference_rms": (
                            rms(tcfm_correction[1:] - tcfm_correction[:-1]) if length >= 2 else 0.0
                        ),
                        "tcfm_correction_second_difference_rms": (
                            rms(
                                tcfm_correction[2:]
                                - 2 * tcfm_correction[1:-1]
                                + tcfm_correction[:-2]
                            )
                            if length >= 3
                            else 0.0
                        ),
                    }
                )
                rows.append(row)
                projected.append(
                    {
                        "sample_id": sample_id,
                        "frames": length,
                        **{
                            f"{name}_endpoint_projection": (
                                endpoints[name][index, :length].float() @ projection
                            ).cpu()
                            for name in ("base", "cfm", "tcfm")
                        },
                    }
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with open(args.output_dir / "per_utterance_latent_metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    torch.save(
        {
            "records": projected,
            "meta": {
                "dump": args.dump,
                "cfm_ckpt": args.cfm_ckpt,
                "tcfm_ckpt": args.tcfm_ckpt,
                "projection_dim": args.projection_dim,
                "projection_seed": args.projection_seed,
            },
        },
        args.output_dir / "aligned_endpoint_projections.pt",
    )
    summary = summarize(rows)
    with open(args.output_dir / "latent_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps({"rows": len(rows), "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
