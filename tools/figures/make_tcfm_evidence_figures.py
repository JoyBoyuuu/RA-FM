#!/usr/bin/env python3
"""Build paper/slide evidence figures from decoded TCFM evaluation CSVs.

This script only reads existing metrics. It does not run ASR, Flow-SLM, or any
model inference.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


KEY_METRICS = [
    ("mel_motion_l1", "Mel motion", "down"),
    ("mel_curv_l1", "Mel curvature", "down"),
    ("logf0_delta_l1", "F0 movement", "down"),
    ("wavlm_fsd", "WavLM FSD", "down"),
    ("speaker_similarity", "Speaker sim.", "up"),
    ("wer", "WER", "down"),
    ("cer", "CER", "down"),
]

PLOT_COLORS = {
    "improve": "#2D7D46",
    "worse": "#B23B3B",
    "base": "#6E6E6E",
    "tcfm": "#6C4BA3",
    "cfm": "#2E6F9E",
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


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


def fval(row: dict, key: str) -> float:
    try:
        value = float(row.get(key, "nan"))
    except Exception:
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def by_method_sample(rows: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for row in rows:
        out.setdefault(row["method"], {})[row["sample_id"]] = row
    return out


def paired_rows(rows: list[dict], method: str, baseline: str = "base_flow_slm") -> list[tuple[dict, dict]]:
    grouped = by_method_sample(rows)
    base = grouped.get(baseline, {})
    cur = grouped.get(method, {})
    pairs = []
    for sample_id in sorted(set(base) & set(cur)):
        pairs.append((base[sample_id], cur[sample_id]))
    return pairs


def metric_delta(base: dict, cur: dict, metric: str, direction: str) -> float:
    b = fval(base, metric)
    c = fval(cur, metric)
    if not math.isfinite(b) or not math.isfinite(c):
        return float("nan")
    raw = c - b
    return -raw if direction == "up" else raw


def paired_stat_lookup(stats_rows: list[dict], method: str = "transition_boundary_C1") -> dict[str, dict]:
    out = {}
    for row in stats_rows:
        if row.get("method") == method and row.get("baseline") == "base_flow_slm":
            out[row["metric"]] = row
    return out


def plot_ci_summary(stats_rows: list[dict], out_path: Path, title: str) -> None:
    lookup = paired_stat_lookup(stats_rows)
    labels, means, lows, highs, colors = [], [], [], [], []
    for metric, label, direction in KEY_METRICS:
        row = lookup.get(metric)
        if not row:
            continue
        mean = float(row["mean_delta"])
        lo = float(row["ci95_low"])
        hi = float(row["ci95_high"])
        # Convert "up" metrics so negative means favorable, matching down metrics.
        if direction == "up":
            mean, lo, hi = -mean, -hi, -lo
        labels.append(label)
        means.append(mean)
        lows.append(mean - lo)
        highs.append(hi - mean)
        colors.append(PLOT_COLORS["improve"] if hi < 0 else PLOT_COLORS["worse"] if lo > 0 else "#8A8A8A")

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(labels))
    ax.axvline(0, color="#333333", lw=1.0)
    ax.barh(y, means, xerr=[lows, highs], color=colors, alpha=0.88, capsize=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("TCFM - Base paired delta (lower is better after sign normalization)")
    ax.set_title(title)
    ax.grid(axis="x", color="#DDDDDD", lw=0.7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_win_rates(stats_rows: list[dict], out_path: Path, title: str) -> None:
    lookup = paired_stat_lookup(stats_rows)
    labels, wins, colors = [], [], []
    for metric, label, direction in KEY_METRICS:
        row = lookup.get(metric)
        if not row:
            continue
        labels.append(label)
        win = float(row["win_rate"])
        wins.append(win)
        colors.append(PLOT_COLORS["improve"] if win > 0.55 else PLOT_COLORS["worse"] if win < 0.45 else "#8A8A8A")

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(labels))
    ax.axvline(0.5, color="#333333", lw=1.0)
    ax.scatter(wins, y, s=90, color=colors, zorder=3)
    for yi, win in zip(y, wins):
        ax.plot([0.5, win], [yi, yi], color="#BDBDBD", lw=2, zorder=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.25, 0.75)
    ax.set_xlabel("Per-sample win rate vs Base")
    ax.set_title(title)
    ax.grid(axis="x", color="#DDDDDD", lw=0.7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_base_tcfm_scatter(rows: list[dict], metric: str, label: str, direction: str, out_path: Path, title: str) -> None:
    pairs = paired_rows(rows, "transition_boundary_C1")
    xs, ys = [], []
    for base, cur in pairs:
        x = fval(base, metric)
        y = fval(cur, metric)
        if math.isfinite(x) and math.isfinite(y):
            xs.append(x)
            ys.append(y)
    if not xs:
        return
    xs_arr = np.asarray(xs)
    ys_arr = np.asarray(ys)
    lo = float(min(xs_arr.min(), ys_arr.min()))
    hi = float(max(xs_arr.max(), ys_arr.max()))
    pad = (hi - lo) * 0.05 if hi > lo else 1.0
    lo -= pad
    hi += pad
    improved = ys_arr < xs_arr if direction == "down" else ys_arr > xs_arr
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.scatter(xs_arr[~improved], ys_arr[~improved], s=20, color=PLOT_COLORS["worse"], alpha=0.55, label="worse")
    ax.scatter(xs_arr[improved], ys_arr[improved], s=20, color=PLOT_COLORS["improve"], alpha=0.65, label="improved")
    ax.plot([lo, hi], [lo, hi], color="#222222", lw=1.0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Base {label}")
    ax.set_ylabel(f"TCFM {label}")
    ax.set_title(title)
    ax.legend(frameon=False, loc="best")
    ax.grid(color="#E1E1E1", lw=0.7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_tradeoff(rows: list[dict], out_path: Path, title: str) -> None:
    summary = {}
    for method, samples in by_method_sample(rows).items():
        vals = {"wer": [], "wavlm_fsd": [], "speaker_similarity": [], "mel_curv_l1": []}
        for row in samples.values():
            for key in vals:
                v = fval(row, key)
                if math.isfinite(v):
                    vals[key].append(v)
        summary[method] = {k: float(np.mean(v)) for k, v in vals.items() if v}
    labels = {
        "base_flow_slm": "Base",
        "lora_only_best": "CFM-LoRA",
        "transition_boundary_C1": "TCFM",
    }
    colors = {
        "base_flow_slm": PLOT_COLORS["base"],
        "lora_only_best": PLOT_COLORS["cfm"],
        "transition_boundary_C1": PLOT_COLORS["tcfm"],
    }
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for method, vals in summary.items():
        if "wer" not in vals or "wavlm_fsd" not in vals:
            continue
        ax.scatter(vals["wer"], vals["wavlm_fsd"], s=130, color=colors.get(method, "#777777"), label=labels.get(method, method))
        ax.text(vals["wer"] + 0.006, vals["wavlm_fsd"], labels.get(method, method), va="center", fontsize=9)
    ax.set_xlabel("WER (lower is better)")
    ax.set_ylabel("WavLM FSD (lower is better)")
    ax.set_title(title)
    ax.grid(color="#E1E1E1", lw=0.7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def rank_audio_examples(rows: list[dict]) -> list[dict]:
    pairs = paired_rows(rows, "transition_boundary_C1")
    ranked = []
    for base, cur in pairs:
        b_fsd = fval(base, "wavlm_fsd")
        c_fsd = fval(cur, "wavlm_fsd")
        b_spk = fval(base, "speaker_similarity")
        c_spk = fval(cur, "speaker_similarity")
        b_wer = fval(base, "wer")
        c_wer = fval(cur, "wer")
        b_mel = fval(base, "mel_curv_l1")
        c_mel = fval(cur, "mel_curv_l1")
        if not all(math.isfinite(v) for v in [b_fsd, c_fsd, b_spk, c_spk, b_wer, c_wer, b_mel, c_mel]):
            continue
        fsd_gain = b_fsd - c_fsd
        spk_gain = c_spk - b_spk
        mel_gain = b_mel - c_mel
        wer_delta = c_wer - b_wer
        # Prefer samples with clear acoustic/speaker gains and not-catastrophic WER.
        score = fsd_gain + 5.0 * spk_gain + 0.02 * mel_gain - 0.8 * max(wer_delta, 0.0)
        ranked.append(
            {
                "sample_id": base["sample_id"],
                "score": f"{score:.6f}",
                "fsd_base": f"{b_fsd:.6f}",
                "fsd_tcfm": f"{c_fsd:.6f}",
                "fsd_gain": f"{fsd_gain:.6f}",
                "speaker_base": f"{b_spk:.6f}",
                "speaker_tcfm": f"{c_spk:.6f}",
                "speaker_gain": f"{spk_gain:.6f}",
                "mel_curv_base": f"{b_mel:.6f}",
                "mel_curv_tcfm": f"{c_mel:.6f}",
                "mel_curv_gain": f"{mel_gain:.6f}",
                "wer_base": f"{b_wer:.6f}",
                "wer_tcfm": f"{c_wer:.6f}",
                "wer_delta": f"{wer_delta:.6f}",
                "base_wav_path": base["wav_path"],
                "tcfm_wav_path": cur["wav_path"],
            }
        )
    ranked.sort(key=lambda r: float(r["score"]), reverse=True)
    return ranked


def select_audio_examples(rows: list[dict], out_csv: Path, safe_csv: Path, top_k: int = 16) -> None:
    ranked = rank_audio_examples(rows)
    write_csv(out_csv, ranked[:top_k])
    safe = [
        row
        for row in ranked
        if float(row["fsd_gain"]) > 0.5
        and float(row["speaker_gain"]) > 0.05
        and float(row["wer_delta"]) <= 0.10
    ]
    write_csv(safe_csv, safe[:top_k])


def build_for_split(root: Path, out_dir: Path, split_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(root / "per_sample_audio_trajectory_metrics.csv")
    stats = read_csv(root / "paired_audio_trajectory_stats.csv")
    plot_ci_summary(stats, out_dir / f"{split_name}_paired_delta_ci.png", f"{split_name}: paired TCFM vs Base")
    plot_win_rates(stats, out_dir / f"{split_name}_win_rates.png", f"{split_name}: per-sample win rates")
    for metric, label, direction in [
        ("mel_motion_l1", "mel motion", "down"),
        ("mel_curv_l1", "mel curvature", "down"),
        ("wavlm_fsd", "WavLM FSD", "down"),
        ("speaker_similarity", "speaker similarity", "up"),
    ]:
        plot_base_tcfm_scatter(
            rows,
            metric,
            label,
            direction,
            out_dir / f"{split_name}_{metric}_base_vs_tcfm.png",
            f"{split_name}: {label}",
        )
    plot_tradeoff(rows, out_dir / f"{split_name}_wer_wavlm_tradeoff.png", f"{split_name}: WER vs acoustic continuity")
    select_audio_examples(
        rows,
        out_dir / f"{split_name}_candidate_ab_samples.csv",
        out_dir / f"{split_name}_presentation_safe_ab_samples.csv",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--other_root", type=Path, required=True)
    parser.add_argument("--clean_root", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()
    build_for_split(args.other_root, args.out_dir, "test_other")
    build_for_split(args.clean_root, args.out_dir, "test_clean")


if __name__ == "__main__":
    main()
