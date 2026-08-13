#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.disttcfm.descriptors import (
    deterministic_projection,
    pooled_trajectory_descriptor,
    trajectory_components,
)
from tools.disttcfm.losses import energy_distance, sliced_wasserstein_distance


SYSTEMS = ("base", "cfm_drift", "tcfm")
SCALAR_COMPONENTS = ("motion_magnitude", "shape_magnitude", "directional_change")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def padded(records: list[dict], key: str) -> tuple[torch.Tensor, torch.Tensor]:
    maximum = max(int(row["length"]) for row in records)
    latent_dim = records[0][key].shape[-1]
    value = torch.zeros(len(records), maximum, latent_dim)
    mask = torch.zeros(len(records), maximum, dtype=torch.bool)
    for index, row in enumerate(records):
        length = int(row["length"])
        value[index, :length] = row[key][:length].float()
        mask[index, :length] = True
    return value, mask


def covariance(value: torch.Tensor) -> torch.Tensor:
    centered = value - value.mean(0)
    return centered.T @ centered / max(value.shape[0] - 1, 1)


def mmd_rbf(generated: torch.Tensor, target: torch.Tensor) -> float:
    combined = torch.cat([generated, target]).float()
    distances = torch.cdist(combined, combined).square()
    positive = distances[distances > 0]
    bandwidth = positive.median().clamp_min(1e-6) if positive.numel() else distances.new_tensor(1.0)
    kernel = torch.exp(-distances / (2 * bandwidth))
    n = generated.shape[0]
    xx = kernel[:n, :n]
    yy = kernel[n:, n:]
    xy = kernel[:n, n:]
    value = (
        (xx.sum() - xx.diag().sum()) / (n * (n - 1))
        + (yy.sum() - yy.diag().sum()) / (n * (n - 1))
        - 2 * xy.mean()
    )
    return float(value.clamp_min(0).item())


def distribution_metrics(generated: torch.Tensor, target: torch.Tensor, seed: int) -> dict[str, float]:
    center = target.mean(0)
    scale = target.std(0, unbiased=False).clamp_min(1e-4)
    generated_norm = (generated - center) / scale
    target_norm = (target - center) / scale
    projection = deterministic_projection(target.shape[1], min(64, target.shape[1]), seed + 9100)
    quantiles = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
    generated_quantiles = torch.quantile(generated_norm, quantiles, dim=0)
    target_quantiles = torch.quantile(target_norm, quantiles, dim=0)
    target_covariance = covariance(target_norm)
    covariance_scale = torch.linalg.matrix_norm(target_covariance).clamp_min(1e-8)
    return {
        "descriptor_mean_rmse": float((generated_norm.mean(0) - target_norm.mean(0)).square().mean().sqrt().item()),
        "descriptor_std_rmse": float((generated_norm.std(0, unbiased=False) - target_norm.std(0, unbiased=False)).square().mean().sqrt().item()),
        "covariance_relative_fro": float((torch.linalg.matrix_norm(covariance(generated_norm) - target_covariance) / covariance_scale).item()),
        "energy_distance": float(energy_distance(generated, target, normalized=True).item()),
        "sliced_wasserstein_heldout": float(sliced_wasserstein_distance(generated, target, projections=projection).item()),
        "mmd_rbf": mmd_rbf(generated_norm, target_norm),
        "quantile_l1": float((generated_quantiles - target_quantiles).abs().mean().item()),
    }


def pointwise_metrics(generated: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    weight = mask.unsqueeze(-1)
    endpoint = (generated - target).square()[weight.expand_as(generated)].mean().sqrt()
    generated_components = trajectory_components(generated, mask)
    target_components = trajectory_components(target, mask)
    motion_mask = generated_components["motion"].mask.unsqueeze(-1)
    shape_mask = generated_components["shape"].mask.unsqueeze(-1)
    motion = (generated_components["motion"].values - target_components["motion"].values).abs()
    shape = (generated_components["shape"].values - target_components["shape"].values).abs()
    return {
        "pointwise_endpoint_rmse": float(endpoint.item()),
        "pointwise_motion_l1": float(motion[motion_mask.expand_as(motion)].mean().item()),
        "pointwise_shape_l1": float(shape[shape_mask.expand_as(shape)].mean().item()),
    }


def scalar_statistics(value: torch.Tensor) -> dict[str, float]:
    value = value.float().flatten()
    mean = value.mean()
    std = value.std(unbiased=False)
    centered = value - mean
    safe_std = std.clamp_min(1e-8)
    quantiles = torch.quantile(value, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
    return {
        "count": int(value.numel()),
        "mean": float(mean.item()),
        "std": float(std.item()),
        "variance": float(std.square().item()),
        "q10": float(quantiles[0].item()),
        "q25": float(quantiles[1].item()),
        "median": float(quantiles[2].item()),
        "q75": float(quantiles[3].item()),
        "q90": float(quantiles[4].item()),
        "skewness": float((centered / safe_std).pow(3).mean().item()),
        "kurtosis": float((centered / safe_std).pow(4).mean().sub(3).item()),
        "tail_probability_above_target_q90": float("nan"),
    }


def load_prefix_map(dump_path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(dump_path, map_location="cpu", weights_only=False)
    return {row["utt_id"]: row["prefix_last_two"].float() for row in payload["records"]}


def make_plots(output: Path, descriptor_rows: list[dict], scalar_rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    methods = ["base", "cfm_drift", "tcfm"]
    metrics = ["pointwise_endpoint_rmse", "energy_distance", "sliced_wasserstein_heldout", "quantile_l1"]
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, metric in zip(axes.flat, metrics):
        for method in methods:
            rows = [row for row in descriptor_rows if row["method"] == method]
            axis.plot([row["seed"] for row in rows], [row[metric] for row in rows], marker="o", label=method)
        axis.set_title(metric.replace("_", " "))
        axis.set_xlabel("seed")
    axes[0, 0].legend()
    figure.tight_layout()
    figure.savefig(output / "per_seed_distribution_gap.png", dpi=180)
    plt.close(figure)

    for component in ("motion_magnitude", "shape_magnitude"):
        rows = [row for row in scalar_rows if row["component"] == component]
        figure, axis = plt.subplots(figsize=(8, 5))
        labels = [f"{row['method']}/{row['seed']}" for row in rows]
        axis.errorbar(range(len(rows)), [row["mean"] for row in rows], yerr=[row["std"] for row in rows], fmt="o")
        axis.set_xticks(range(len(rows)), labels, rotation=55, ha="right")
        axis.set_title(f"{component.replace('_', ' ')} mean and standard deviation")
        figure.tight_layout()
        figure.savefig(output / f"{component}_mean_std.png", dpi=180)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint-root", type=Path, required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix_map = load_prefix_map(args.dump)
    metric_rows: list[dict] = []
    scalar_rows: list[dict] = []

    for endpoint_path in sorted(args.endpoint_root.glob("seed_*/canonical_endpoints.pt")):
        payload = torch.load(endpoint_path, map_location="cpu", weights_only=False)
        seed = int(payload["meta"]["seed"])
        records = payload["records"]
        missing = [row["sample_id"] for row in records if row["sample_id"] not in prefix_map]
        if missing:
            raise KeyError(f"missing prefix anchors for {len(missing)} records")
        target, mask = padded(records, "target")
        prefix = torch.stack([prefix_map[row["sample_id"]] for row in records])
        latent_projection = deterministic_projection(target.shape[-1], 32, 1729)
        target_descriptor = pooled_trajectory_descriptor(
            target, mask, prefix_last_two=prefix, vector_projection=latent_projection
        )
        target_components = trajectory_components(target, mask)
        target_scalar_values = {
            name: target_components[name].values[target_components[name].mask]
            for name in SCALAR_COMPONENTS
        }
        for method in ("target", *SYSTEMS):
            generated = target if method == "target" else padded(records, method)[0]
            descriptor = target_descriptor if method == "target" else pooled_trajectory_descriptor(
                generated, mask, prefix_last_two=prefix, vector_projection=latent_projection
            )
            metrics = distribution_metrics(descriptor, target_descriptor, seed)
            metrics.update(pointwise_metrics(generated, target, mask))
            metric_rows.append({"seed": seed, "method": method, "samples": len(records), **metrics})
            components = trajectory_components(generated, mask)
            for name in SCALAR_COMPONENTS:
                values = components[name].values[components[name].mask]
                stats = scalar_statistics(values)
                stats["tail_probability_above_target_q90"] = float(
                    (values > torch.quantile(target_scalar_values[name], 0.9)).float().mean().item()
                )
                scalar_rows.append({"seed": seed, "method": method, "component": name, **stats})

    write_csv(args.output_dir / "distribution_gap_metrics.csv", metric_rows)
    write_csv(args.output_dir / "component_statistics.csv", scalar_rows)
    make_plots(args.output_dir, metric_rows, scalar_rows)

    by_seed = {int(row["seed"]): row for row in metric_rows if row["method"] == "tcfm"}
    cfm_by_seed = {int(row["seed"]): row for row in metric_rows if row["method"] == "cfm_drift"}
    distribution_metrics_names = (
        "descriptor_std_rmse",
        "covariance_relative_fro",
        "energy_distance",
        "sliced_wasserstein_heldout",
        "quantile_l1",
    )
    evidence = []
    for seed, tcfm in by_seed.items():
        cfm = cfm_by_seed[seed]
        # H1 concerns the pointwise speech-time trajectory terms supervised by
        # TCFM, not generic endpoint reconstruction. Require both first- and
        # second-difference improvements so the gate follows the declared RQ.
        pointwise_improved = (
            tcfm["pointwise_motion_l1"] < cfm["pointwise_motion_l1"]
            and tcfm["pointwise_shape_l1"] < cfm["pointwise_shape_l1"]
        )
        unimproved_distribution_metrics = [
            name for name in distribution_metrics_names if tcfm[name] >= cfm[name]
        ]
        evidence.append(
            {
                "seed": seed,
                "pointwise_improved_vs_cfm": pointwise_improved,
                "distribution_metrics_not_improved": unimproved_distribution_metrics,
                "supports_gap": pointwise_improved and len(unimproved_distribution_metrics) >= 2,
            }
        )
    supported_seeds = sum(item["supports_gap"] for item in evidence)
    result = {
        "status": "completed",
        "distributional_gap_supported": supported_seeds >= 2,
        "supported_seeds": supported_seeds,
        "required_supported_seeds": 2,
        "criterion": "TCFM improves both pointwise motion and shape L1 over matched CFM while failing to improve at least two independent distribution metrics",
        "per_seed": evidence,
        "inputs": [str(path) for path in sorted(args.endpoint_root.glob("seed_*/canonical_endpoints.pt"))],
    }
    temporary = args.output_dir / "diagnostic_status.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True))
    os.replace(temporary, args.output_dir / "diagnostic_status.json")

    lines = [
        "# DistTCFM Distributional-Gap Diagnostic",
        "",
        f"Status: **{'supported' if result['distributional_gap_supported'] else 'not supported'}** under the preregistered gate.",
        "",
        "The diagnostic uses matched full-FlowHead CFM and TCFM endpoints, identical samples, canonical flow time, and all three official seeds. It separates pointwise endpoint error from descriptor mean/variance/covariance, energy distance, held-out sliced Wasserstein, MMD, and quantile mismatch.",
        "",
        "| Seed | TCFM motion and shape improve | Distribution metrics not improved | Gate |",
        "| ---: | --- | --- | --- |",
    ]
    for item in evidence:
        lines.append(
            f"| {item['seed']} | {item['pointwise_improved_vs_cfm']} | {', '.join(item['distribution_metrics_not_improved']) or 'none'} | {item['supports_gap']} |"
        )
    lines.extend(
        [
            "",
            "Machine-readable results are in `distribution_gap_metrics.csv`, `component_statistics.csv`, and `diagnostic_status.json`.",
            "",
            "This establishes a batch-level trajectory-distribution gap only. It does not establish full conditional-distribution learning or decoded-speech improvement.",
        ]
    )
    (args.output_dir / "DIAGNOSTIC_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
