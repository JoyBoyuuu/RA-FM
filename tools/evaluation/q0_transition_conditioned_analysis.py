#!/usr/bin/env python3
"""Q0-transition-conditioned endpoint trajectory analysis.

This script evaluates existing FlowHead LoRA checkpoints on an existing
token-aware endpoint dump. It tests whether Q0-aware trajectory weighting
improves endpoint motion/curvature more near Q0 token transitions than in
stable-token regions.

Run this on a compute node because it loads Flow-SLM's FlowHead and executes
forward passes.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import munch
import numpy as np
import torch
import torch.nn.functional as F
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
BACKUP_ROOT_FILES = REPO_ROOT.parent / "flow-slm_removed_non_tcfm_20260720" / "root_files"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKUP_ROOT_FILES) not in sys.path:
    sys.path.insert(0, str(BACKUP_ROOT_FILES))

from endpoint_ssm_utils import endpoint_collate, flow_endpoint_from_velocity, inject_lora
from trainer import LanguageModeling


METHOD_LABELS = {
    "cfm_lora": "CFM-LoRA",
    "uniform_boundary": "Uniform boundary TCFM",
    "q0_transition_aware": "Q0-transition-aware TCFM",
}

LOWER_BETTER = {
    "endpoint_l1",
    "motion_l1",
    "curvature_l1",
    "direction_error",
}

REGION_ORDER = ["transition_d0", "near_d1", "near_d2", "near_d3_5", "stable_dgt5", "all"]
REGION_LABELS = {
    "transition_d0": "d=0",
    "near_d1": "d=1",
    "near_d2": "d=2",
    "near_d3_5": "d=3-5",
    "stable_dgt5": "d>5",
    "all": "all",
}


def read_conf(path: Path):
    with path.open() as f:
        return munch.munchify(yaml.safe_load(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: dict) -> None:
    def default(obj):
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=default)


def batched(items: list[dict], batch_size: int) -> Iterable[list[dict]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def load_base_flowhead(ckpt_path: Path, conf_path: Path, device: torch.device):
    conf = read_conf(conf_path)
    model_args = type("Args", (), {})()
    lm = LanguageModeling(model_args, conf)
    state_dict = torch.load(ckpt_path, map_location="cpu")
    if "epoch" in state_dict:
        state_dict = state_dict["state_dict"]
    lm.load_state_dict(state_dict, strict=False)
    flowhead = lm.loss_fn.net.to(device).float().eval()
    return flowhead, conf


def load_lora_flowhead(base_flowhead, ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = ckpt.get("args", {})
    flowhead = copy.deepcopy(base_flowhead).to(device).float().eval()
    inject_lora(
        flowhead,
        target=args.get("lora_target", "all_linear"),
        rank=int(args.get("lora_rank", 4)),
        alpha=int(args.get("lora_alpha", 8)),
        dropout=float(args.get("lora_dropout", 0.05)),
    )
    missing, unexpected = flowhead.load_state_dict(ckpt["lora_state"], strict=False)
    flowhead.eval()
    for p in flowhead.parameters():
        p.requires_grad = False
    return flowhead, ckpt, missing, unexpected


def to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def distance_to_transition(token_change: torch.Tensor) -> torch.Tensor:
    """Return distance for each dx index to the nearest Q0 change."""
    n = token_change.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=token_change.device)
    change_idx = torch.nonzero(token_change, as_tuple=False).flatten()
    if change_idx.numel() == 0:
        return torch.full((n,), 10_000, dtype=torch.long, device=token_change.device)
    idx = torch.arange(n, device=token_change.device).unsqueeze(1)
    return (idx - change_idx.unsqueeze(0)).abs().min(dim=1).values.long()


def region_masks(dist: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "transition_d0": valid & (dist == 0),
        "near_d1": valid & (dist == 1),
        "near_d2": valid & (dist == 2),
        "near_d3_5": valid & (dist >= 3) & (dist <= 5),
        "stable_dgt5": valid & (dist > 5),
        "all": valid,
    }


def metric_stats(values: torch.Tensor) -> dict:
    values = values.detach().float()
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {"n_frames": 0, "mean": float("nan"), "q90": float("nan"), "worst10_mean": float("nan")}
    q90 = torch.quantile(values, 0.90).item() if values.numel() > 1 else values.item()
    k = max(1, int(math.ceil(0.10 * values.numel())))
    worst = torch.topk(values, k).values.mean().item()
    return {
        "n_frames": int(values.numel()),
        "mean": float(values.mean().item()),
        "q90": float(q90),
        "worst10_mean": float(worst),
    }


def add_metric_rows(rows: list[dict], base_info: dict, metric: str, errors: torch.Tensor, masks: dict[str, torch.Tensor]) -> None:
    for region in REGION_ORDER:
        stats = metric_stats(errors[masks[region]])
        rows.append(
            {
                **base_info,
                "region": region,
                "region_label": REGION_LABELS[region],
                "metric": metric,
                **stats,
            }
        )


def sample_region_metrics(x_hat: torch.Tensor, batch: dict, sample_idx: int, method: str) -> list[dict]:
    length = int(batch["lengths"][sample_idx].item())
    utt_id = batch["utt_id"][sample_idx]
    split = utt_id.split("_", 1)[0]
    xh = x_hat[sample_idx, :length].float()
    x1 = batch["x1"][sample_idx, :length].float()
    mask = batch["mask"][sample_idx, :length].bool()
    token_mask = batch.get("token_mask", mask.float())[sample_idx, :length].bool()
    q0 = batch["q0_target"][sample_idx, :length].long()

    out = []
    base_info = {
        "utt_id": utt_id,
        "split": split,
        "method": method,
        "method_label": METHOD_LABELS.get(method, method),
        "length": length,
    }

    # Endpoint value error uses frame-level distance to transitions. For frame i,
    # distance is derived from adjacent token-change positions.
    frame_valid = mask & token_mask
    if length >= 2:
        token_change = q0[1:].ne(q0[:-1])
        dx_valid = mask[1:] & mask[:-1] & token_mask[1:] & token_mask[:-1]
        dx_dist = distance_to_transition(token_change)
        frame_dist = torch.full((length,), 10_000, dtype=torch.long, device=xh.device)
        if dx_dist.numel():
            frame_dist[:-1] = torch.minimum(frame_dist[:-1], dx_dist)
            frame_dist[1:] = torch.minimum(frame_dist[1:], dx_dist)
    else:
        token_change = torch.empty(0, dtype=torch.bool, device=xh.device)
        dx_valid = torch.empty(0, dtype=torch.bool, device=xh.device)
        dx_dist = torch.empty(0, dtype=torch.long, device=xh.device)
        frame_dist = torch.full((length,), 10_000, dtype=torch.long, device=xh.device)

    ep_err = (xh - x1).abs().sum(dim=-1)
    add_metric_rows(out, base_info, "endpoint_l1", ep_err, region_masks(frame_dist, frame_valid))

    if length >= 2:
        dx_hat = xh[1:] - xh[:-1]
        dx_ref = x1[1:] - x1[:-1]
        motion_err = (dx_hat - dx_ref).abs().sum(dim=-1)
        direction_err = 1.0 - F.cosine_similarity(dx_hat.float(), dx_ref.float(), dim=-1)
        dx_regions = region_masks(dx_dist, dx_valid)
        add_metric_rows(out, base_info, "motion_l1", motion_err, dx_regions)
        add_metric_rows(out, base_info, "direction_error", direction_err, dx_regions)

    if length >= 3:
        ddx_hat = xh[2:] - 2 * xh[1:-1] + xh[:-2]
        ddx_ref = x1[2:] - 2 * x1[1:-1] + x1[:-2]
        curvature_err = (ddx_hat - ddx_ref).abs().sum(dim=-1)
        ddx_valid = mask[2:] & mask[1:-1] & mask[:-2] & token_mask[2:] & token_mask[1:-1] & token_mask[:-2]
        centers = torch.arange(length - 2, device=xh.device) + 1
        if token_change.any():
            change_idx = torch.nonzero(token_change, as_tuple=False).flatten()
            ddx_dist = (centers.unsqueeze(1) - change_idx.unsqueeze(0)).abs().min(dim=1).values.long()
        else:
            ddx_dist = torch.full((length - 2,), 10_000, dtype=torch.long, device=xh.device)
        add_metric_rows(out, base_info, "curvature_l1", curvature_err, region_masks(ddx_dist, ddx_valid))

    # Sample-level Q0 transition density.
    valid_change = token_change[dx_valid] if dx_valid.numel() else token_change[:0]
    density = float(valid_change.float().mean().item()) if valid_change.numel() else 0.0
    for row in out:
        row["q0_transition_density"] = density
        row["q0_transition_count"] = int(valid_change.sum().item()) if valid_change.numel() else 0
    return out


def summarize(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        key = (row["split"], row["method"], row["method_label"], row["region"], row["region_label"], row["metric"])
        groups.setdefault(key, []).append(row)
    out = []
    for key, items in sorted(groups.items()):
        vals = np.asarray([float(x["mean"]) for x in items if math.isfinite(float(x["mean"]))], dtype=float)
        q90 = np.asarray([float(x["q90"]) for x in items if math.isfinite(float(x["q90"]))], dtype=float)
        worst = np.asarray([float(x["worst10_mean"]) for x in items if math.isfinite(float(x["worst10_mean"]))], dtype=float)
        n_frames = sum(int(x["n_frames"]) for x in items)
        split, method, method_label, region, region_label, metric = key
        out.append(
            {
                "split": split,
                "method": method,
                "method_label": method_label,
                "region": region,
                "region_label": region_label,
                "metric": metric,
                "n_samples": int(len(items)),
                "n_valid_samples": int(vals.size),
                "n_frames": int(n_frames),
                "sample_mean": float(vals.mean()) if vals.size else float("nan"),
                "sample_std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
                "sample_q90_mean": float(q90.mean()) if q90.size else float("nan"),
                "sample_worst10_mean": float(worst.mean()) if worst.size else float("nan"),
            }
        )
    return out


def bootstrap_ci(values: np.ndarray, n_bootstrap: int, seed: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        means[i] = rng.choice(values, size=values.size, replace=True).mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_gains(rows: list[dict], method: str, baseline: str, n_bootstrap: int, seed: int) -> list[dict]:
    by_key = {}
    for row in rows:
        if row["method"] in {method, baseline}:
            key = (row["utt_id"], row["split"], row["region"], row["region_label"], row["metric"], row["method"])
            by_key[key] = row
    out = []
    pair_groups = {}
    for row in rows:
        if row["method"] != baseline:
            continue
        key = (row["utt_id"], row["split"], row["region"], row["region_label"], row["metric"])
        cur = by_key.get((*key, method))
        if cur is None:
            continue
        if int(row["n_frames"]) == 0 or int(cur["n_frames"]) == 0:
            continue
        b = float(row["mean"])
        c = float(cur["mean"])
        if not math.isfinite(b) or not math.isfinite(c):
            continue
        # All current metrics are lower-is-better; positive gain is improvement.
        gain = b - c
        pair_groups.setdefault(key[1:], []).append(gain)
    for key, gains in sorted(pair_groups.items()):
        split, region, region_label, metric = key
        arr = np.asarray(gains, dtype=float)
        lo, hi = bootstrap_ci(arr, n_bootstrap, seed)
        out.append(
            {
                "split": split,
                "method": method,
                "baseline": baseline,
                "region": region,
                "region_label": region_label,
                "metric": metric,
                "n_pairs": int(arr.size),
                "mean_gain": float(arr.mean()),
                "median_gain": float(np.median(arr)),
                "ci95_low": lo,
                "ci95_high": hi,
                "win_rate": float((arr > 0).mean()),
            }
        )
    return out


def interaction_rows(gain_rows: list[dict], method: str, baseline: str) -> list[dict]:
    lookup = {(r["split"], r["metric"], r["region"]): r for r in gain_rows if r["method"] == method and r["baseline"] == baseline}
    out = []
    for (split, metric, region), row in sorted(lookup.items()):
        if region not in {"transition_d0", "near_d1", "near_d2", "near_d3_5"}:
            continue
        stable = lookup.get((split, metric, "stable_dgt5"))
        if stable is None:
            continue
        out.append(
            {
                "split": split,
                "method": method,
                "baseline": baseline,
                "metric": metric,
                "transition_region": region,
                "transition_region_label": row["region_label"],
                "transition_gain": row["mean_gain"],
                "stable_gain": stable["mean_gain"],
                "interaction_gain_minus_stable": float(row["mean_gain"]) - float(stable["mean_gain"]),
            }
        )
    return out


def plot_heatmap(gain_rows: list[dict], out_path: Path, split: str, method: str, baseline: str) -> None:
    metrics = ["endpoint_l1", "motion_l1", "curvature_l1", "direction_error"]
    regions = ["transition_d0", "near_d1", "near_d2", "near_d3_5", "stable_dgt5"]
    lookup = {(r["split"], r["method"], r["baseline"], r["region"], r["metric"]): float(r["mean_gain"]) for r in gain_rows}
    mat = np.full((len(regions), len(metrics)), np.nan)
    for i, region in enumerate(regions):
        for j, metric in enumerate(metrics):
            mat[i, j] = lookup.get((split, method, baseline, region, metric), np.nan)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    vmax = np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 1.0
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(metrics)), ["Endpoint", "Motion", "Curvature", "Direction"], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(regions)), [REGION_LABELS[r] for r in regions])
    ax.set_title(f"{split}: Q0-aware gain vs uniform boundary")
    for i in range(len(regions)):
        for j in range(len(metrics)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Uniform - Q0-aware (positive favors Q0-aware)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_interaction(interactions: list[dict], out_path: Path, split: str) -> None:
    metrics = ["endpoint_l1", "motion_l1", "curvature_l1", "direction_error"]
    regions = ["transition_d0", "near_d1", "near_d2", "near_d3_5"]
    lookup = {(r["split"], r["transition_region"], r["metric"]): float(r["interaction_gain_minus_stable"]) for r in interactions}
    mat = np.full((len(regions), len(metrics)), np.nan)
    for i, region in enumerate(regions):
        for j, metric in enumerate(metrics):
            mat[i, j] = lookup.get((split, region, metric), np.nan)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    vmax = np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 1.0
    im = ax.imshow(mat, cmap="PiYG", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(metrics)), ["Endpoint", "Motion", "Curvature", "Direction"], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(regions)), [REGION_LABELS[r] for r in regions])
    ax.set_title(f"{split}: transition-local interaction")
    for i in range(len(regions)):
        for j in range(len(metrics)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("(transition gain) - (stable gain)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_readme(path: Path, args: argparse.Namespace, gain_rows: list[dict], interactions: list[dict], ckpt_meta: dict) -> None:
    def pick(split, region, metric):
        for r in gain_rows:
            if r["split"] == split and r["region"] == region and r["metric"] == metric and r["method"] == "q0_transition_aware":
                return r
        return None

    lines = [
        "# Q0 Transition-Conditioned Analysis",
        "",
        "This analysis evaluates whether Q0-transition-aware TCFM improves endpoint trajectory errors more near Q0 token transitions than in stable-token regions.",
        "",
        "No listening test was run. The job evaluates existing endpoint dumps and existing FlowHead LoRA checkpoints.",
        "",
        "## Important Implementation Finding",
        "",
        f"The checkpoint called Q0/semantic boundary uses `semantic_change_weight={ckpt_meta.get('semantic_change_weight')}`.",
        "",
        "Because this value is below 1, the implemented variant is better described as **Q0-transition-aware / transition-protected** rather than a pure transition up-weighting method. It reduces trajectory pressure on Q0-change frames within the boundary window instead of increasing it.",
        "",
        "Recommended name: **Q0-transition-aware TCFM** or **Q0-transition-protected TCFM**.",
        "",
        "## Key Q0-Aware vs Uniform Boundary Gains",
        "",
        "Positive gain means Q0-aware has lower endpoint error than uniform boundary TCFM.",
        "",
        "| Split | Region | Metric | Mean gain | 95% CI | Win rate |",
        "|---|---|---|---:|---:|---:|",
    ]
    for split in sorted({r["split"] for r in gain_rows}):
        for region in ["transition_d0", "near_d1", "near_d2", "stable_dgt5"]:
            for metric in ["motion_l1", "curvature_l1", "direction_error"]:
                r = pick(split, region, metric)
                if r is None:
                    continue
                lines.append(
                    f"| {split} | {r['region_label']} | {metric} | {float(r['mean_gain']):.4f} | "
                    f"[{float(r['ci95_low']):.4f}, {float(r['ci95_high']):.4f}] | {float(r['win_rate']):.3f} |"
                )
    lines += [
        "",
        "## Interaction Test",
        "",
        "The interaction is:",
        "",
        "```text",
        "(Q0-aware gain near transition) - (Q0-aware gain in stable region)",
        "```",
        "",
        "Positive interaction supports localization near Q0 transitions. Negative interaction means the gain is larger in stable regions.",
        "",
        "| Split | Region | Metric | Interaction |",
        "|---|---|---|---:|",
    ]
    for r in interactions:
        if r["metric"] in {"motion_l1", "curvature_l1", "direction_error"}:
            lines.append(
                f"| {r['split']} | {r['transition_region_label']} | {r['metric']} | "
                f"{float(r['interaction_gain_minus_stable']):.4f} |"
            )
    lines += [
        "",
        "## Outputs",
        "",
        "- `per_sample_region_metrics.csv`",
        "- `summary_region_metrics.csv`",
        "- `paired_gains.csv`",
        "- `interaction_q0_vs_stable.csv`",
        "- `figures/*q0_gain_heatmap.png`",
        "- `figures/*q0_interaction_heatmap.png`",
        "",
        "## Current Conclusion",
        "",
        "Use this analysis to decide whether Q0-TCFM can be explained mechanistically. If Q0-aware gains are not concentrated near Q0 transitions, keep Q0-TCFM as an exploratory aggregate-performing variant rather than claiming transition-local mechanism.",
        "",
        "Random-weight and shifted-Q0 controls are not included here because they require training new control checkpoints with matched average/max weights and identical steps.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump_valid", type=Path, required=True)
    parser.add_argument("--ckpt_path", type=Path, required=True)
    parser.add_argument("--conf_path", type=Path, required=True)
    parser.add_argument("--cfm_ckpt", type=Path, required=True)
    parser.add_argument("--uniform_ckpt", type=Path, required=True)
    parser.add_argument("--q0_ckpt", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "figures").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_flowhead, conf = load_base_flowhead(args.ckpt_path, args.conf_path, device)
    sigma_min = float(conf.optimizer.sigma_min)

    method_ckpts = {
        "cfm_lora": args.cfm_ckpt,
        "uniform_boundary": args.uniform_ckpt,
        "q0_transition_aware": args.q0_ckpt,
    }
    models = {}
    meta = {}
    for method, ckpt_path in method_ckpts.items():
        model, ckpt, missing, unexpected = load_lora_flowhead(base_flowhead, ckpt_path, device)
        models[method] = model
        meta[method] = {
            "ckpt": str(ckpt_path),
            "step": ckpt.get("step"),
            "args": ckpt.get("args", {}),
            "missing": len(missing),
            "unexpected": len(unexpected),
        }

    payload = torch.load(args.dump_valid, map_location="cpu")
    records = payload["records"]
    all_rows = []
    with torch.no_grad():
        for batch_records in batched(records, args.batch_size):
            batch = to_device(endpoint_collate(batch_records), device)
            for method, model in models.items():
                v_pred = model(batch["x_tau"].float(), batch["tau"].float(), batch["z_t"].float())
                x_hat = flow_endpoint_from_velocity(
                    batch["x_tau"].float(),
                    batch["tau"].float(),
                    v_pred.float(),
                    x0=batch["x0"].float(),
                    sigma_min=sigma_min,
                    correct_sigma_min=True,
                )
                for i in range(len(batch_records)):
                    all_rows.extend(sample_region_metrics(x_hat, batch, i, method))

    summary = summarize(all_rows)
    gains_q0 = paired_gains(all_rows, "q0_transition_aware", "uniform_boundary", args.n_bootstrap, args.seed)
    gains_uniform_vs_cfm = paired_gains(all_rows, "uniform_boundary", "cfm_lora", args.n_bootstrap, args.seed)
    gains_q0_vs_cfm = paired_gains(all_rows, "q0_transition_aware", "cfm_lora", args.n_bootstrap, args.seed)
    gains = gains_q0 + gains_uniform_vs_cfm + gains_q0_vs_cfm
    interactions = interaction_rows(gains_q0, "q0_transition_aware", "uniform_boundary")

    write_csv(args.out_dir / "per_sample_region_metrics.csv", all_rows)
    write_csv(args.out_dir / "summary_region_metrics.csv", summary)
    write_csv(args.out_dir / "paired_gains.csv", gains)
    write_csv(args.out_dir / "interaction_q0_vs_stable.csv", interactions)
    save_json(args.out_dir / "run_meta.json", {"args": vars(args), "dump_meta": payload.get("meta", {}), "ckpts": meta})

    splits = sorted({r["split"] for r in all_rows})
    for split in splits:
        plot_heatmap(gains_q0, args.out_dir / "figures" / f"{split}_q0_gain_heatmap.png", split, "q0_transition_aware", "uniform_boundary")
        plot_interaction(interactions, args.out_dir / "figures" / f"{split}_q0_interaction_heatmap.png", split)

    q0_args = meta["q0_transition_aware"]["args"]
    write_readme(args.out_dir / "README.md", args, gains_q0, interactions, q0_args)


if __name__ == "__main__":
    main()
