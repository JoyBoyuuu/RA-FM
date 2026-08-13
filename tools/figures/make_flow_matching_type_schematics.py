import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path("figures_latest")
OUT.mkdir(parents=True, exist_ok=True)

RED = "#c20d2e"
BLUE = "#1f77b4"
DARK = "#2f3437"
GRAY = "#9aa3ad"
LIGHT = "#f7f8fa"
GREEN = "#1b9e77"
PURPLE = "#8e6bbf"
ORANGE = "#d95f02"


def setup(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)


def arrow(ax, xy0, xy1, color=DARK, lw=1.6, ms=12, rad=0.0, alpha=1.0):
    arr = FancyArrowPatch(
        xy0,
        xy1,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        alpha=alpha,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    return arr


def box(ax, xy, wh, text, fc=LIGHT, ec="#cfd6df", color=DARK, fs=10, weight="normal"):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.3,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def label(ax, x, y, text, fs=10, color=DARK, ha="center", va="center", weight="normal", rotation=0):
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va=va, weight=weight, rotation=rotation)


def draw_distribution(ax, seed=0, labels=True):
    rng = np.random.default_rng(seed)
    noise = rng.normal([0.18, 0.55], [0.045, 0.13], size=(115, 2))
    noise[:, 0] = np.clip(noise[:, 0], 0.07, 0.32)
    noise[:, 1] = np.clip(noise[:, 1], 0.22, 0.84)
    yy, xx = np.mgrid[-0.18:0.19:9j, -0.14:0.15:9j]
    target = np.c_[0.83 + xx.ravel(), 0.55 + yy.ravel()]
    mask = ((xx.ravel() / 0.14) ** 2 + (yy.ravel() / 0.18) ** 2) <= 1.0
    target = target[mask]

    ax.scatter(noise[:, 0], noise[:, 1], s=15, color=RED, alpha=0.92, linewidth=0)
    ax.scatter(target[:, 0], target[:, 1], s=20, color=BLUE, alpha=0.95, linewidth=0)

    for x in np.linspace(0.08, 0.92, 6):
        ax.plot([x, x], [0.19, 0.84], color="#d7d7d7", lw=0.8, zorder=0)
    for y in np.linspace(0.24, 0.80, 4):
        ax.plot([0.08, 0.92], [y, y], color="#d7d7d7", lw=0.8, zorder=0)

    label(ax, 0.12, 0.13, "$\\tau=0$", fs=13)
    label(ax, 0.84, 0.13, "$\\tau=1$", fs=13)
    if labels:
        label(ax, 0.05, 0.56, "Noise\nDistribution", fs=10.5, ha="right")
        label(ax, 0.95, 0.56, "Target Data\nDistribution", fs=10.5, ha="left")


def bezier_points(x0, y0, x1, y1, bump=0.12, n=90):
    t = np.linspace(0, 1, n)
    cx = 0.50
    cy = (y0 + y1) / 2 + bump
    x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t**2 * x1
    y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t**2 * y1
    return x, y


def draw_paths(ax, color=DARK, seed=1, n=11, curved=True, alpha=0.9):
    rng = np.random.default_rng(seed)
    for k in range(n):
        y0 = 0.34 + 0.34 * rng.random()
        y1 = 0.39 + 0.26 * rng.random()
        x0 = 0.26 + 0.02 * rng.normal()
        x1 = 0.76 + 0.02 * rng.normal()
        bump = rng.uniform(-0.18, 0.20) if curved else 0.0
        x, y = bezier_points(x0, y0, x1, y1, bump=bump)
        ax.plot(x, y, color=color, lw=1.35, alpha=alpha)
        mid = len(x) // 2
        arrow(ax, (x[mid - 1], y[mid - 1]), (x[mid + 4], y[mid + 4]), color=color, lw=0.9, ms=8, alpha=alpha)


def draw_speech_endpoint_tensor(ax, x0=0.38, y0=0.30, w=0.34, h=0.18):
    t = np.linspace(x0, x0 + w, 8)
    y = y0 + 0.10 + 0.055 * np.sin(1.7 * np.pi * np.linspace(0, 1, 8))
    ax.plot(t, y, color=GREEN, lw=2.6, marker="o", markersize=4.5)
    for i in range(len(t) - 1):
        arrow(ax, (t[i], y[i]), (t[i + 1], y[i + 1]), color=GREEN, lw=0.8, ms=7)


def title(ax, text):
    label(ax, 0.50, 0.94, text, fs=15, weight="bold")


def caption(ax, text, color=DARK):
    box(ax, (0.18, 0.015), (0.64, 0.085), text, fc="white", ec="#d6dde5", color=color, fs=9.5, weight="bold")


def fig_conditional_fm(ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(12.8, 6.6))
        setup(ax)
    draw_distribution(ax, seed=2, labels=own)
    draw_paths(ax, color=DARK, seed=3, n=13)
    title(ax, "Conditional Flow Matching")
    box(ax, (0.36, 0.77), (0.28, 0.09), "condition $Z$\nprefix + semantic tokens", fc="#eef5fb", ec=BLUE, color=BLUE, fs=10.5, weight="bold")
    arrow(ax, (0.50, 0.77), (0.50, 0.67), color=BLUE, lw=1.5)
    label(ax, 0.50, 0.66, "$V_\\psi(X_\\tau,\\tau,Z)\\approx U$", fs=12, color=BLUE, weight="bold")
    caption(ax, "Learns conditioned flow-time velocity from noisy Mimi state to clean speech latent.", color=BLUE)
    if own:
        return save(fig, "flow_type_01_conditional_flow_matching")


def fig_endpoint_distillation(ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(12.8, 6.6))
        setup(ax)
    draw_distribution(ax, seed=5, labels=own)
    draw_paths(ax, color=GRAY, seed=7, n=8, alpha=0.45)
    x, y = bezier_points(0.25, 0.35, 0.76, 0.57, bump=0.22)
    ax.plot(x, y, color=PURPLE, lw=2.8)
    arrow(ax, (x[52], y[52]), (x[61], y[61]), color=PURPLE, lw=1.4, ms=10)
    arrow(ax, (0.25, 0.36), (0.76, 0.57), color=ORANGE, lw=2.6, ms=14, rad=0.0)
    title(ax, "Endpoint Distillation")
    label(ax, 0.48, 0.74, "teacher ODE trajectory", fs=11, color=PURPLE, weight="bold")
    label(ax, 0.50, 0.43, "student few-step / one-step path", fs=10.5, color=ORANGE, weight="bold")
    box(ax, (0.58, 0.22), (0.27, 0.09), "$\\mathcal{L}_{end}=\\|\\hat{Y}_{student}-Y_{teacher}\\|$", fc="#f4eef9", ec=PURPLE, color=PURPLE, fs=10.5, weight="bold")
    caption(ax, "Matches a student final output to a teacher endpoint, usually for faster generation.", color=PURPLE)
    if own:
        return save(fig, "flow_type_02_endpoint_distillation")


def fig_consistency_fm(ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(12.8, 6.6))
        setup(ax)
    draw_distribution(ax, seed=8, labels=own)
    draw_paths(ax, color=GRAY, seed=10, n=8, alpha=0.40)
    x, y = bezier_points(0.25, 0.34, 0.77, 0.56, bump=0.16)
    ax.plot(x, y, color=ORANGE, lw=3.0)
    ia, ib = 28, 58
    ax.scatter([x[ia], x[ib], x[-1]], [y[ia], y[ib], y[-1]], s=[90, 90, 110], color=[ORANGE, ORANGE, BLUE], edgecolor="white", linewidth=1.2, zorder=5)
    arrow(ax, (x[ia], y[ia]), (x[-1] - 0.02, y[-1]), color=ORANGE, lw=1.8, ms=11, rad=-0.12)
    arrow(ax, (x[ib], y[ib]), (x[-1] - 0.02, y[-1]), color=ORANGE, lw=1.8, ms=11, rad=0.08)
    title(ax, "Consistency Flow Matching")
    label(ax, x[ia] - 0.015, y[ia] + 0.065, "$X_{\\tau_a}$", fs=11, color=ORANGE, weight="bold")
    label(ax, x[ib] + 0.005, y[ib] - 0.065, "$X_{\\tau_b}$", fs=11, color=ORANGE, weight="bold")
    label(ax, x[-1] + 0.03, y[-1] + 0.03, "same endpoint", fs=10.5, color=BLUE, weight="bold")
    box(ax, (0.35, 0.23), (0.36, 0.09), "$\\hat{Y}_\\psi(\\tau_a)\\approx\\hat{Y}_\\psi(\\tau_b)$", fc="#fff5eb", ec=ORANGE, color=ORANGE, fs=11, weight="bold")
    caption(ax, "Enforces agreement across flow-time states or solver steps.", color=ORANGE)
    if own:
        return save(fig, "flow_type_03_consistency_flow_matching")


def fig_etfm(ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(12.8, 6.6))
        setup(ax)
    draw_distribution(ax, seed=12, labels=own)
    draw_paths(ax, color=GRAY, seed=13, n=8, alpha=0.36)
    for y0 in [0.34, 0.46, 0.58, 0.68]:
        x, y = bezier_points(0.25, y0, 0.76, 0.49 + 0.10 * np.sin(8 * y0), bump=0.08 * np.cos(11 * y0))
        ax.plot(x, y, color=GREEN, lw=1.9, alpha=0.85)
        mid = 52
        arrow(ax, (x[mid], y[mid]), (x[mid + 5], y[mid + 5]), color=GREEN, lw=1.0, ms=8)
    title(ax, "Endpoint-Tensor Regularized FM")
    box(ax, (0.30, 0.72), (0.40, 0.08), "$\\hat{Y}_\\psi=X_\\tau+(1-\\tau)V_\\psi-\\sigma_{min}X_0$", fc="#edf7f2", ec=GREEN, color=GREEN, fs=10.5, weight="bold")
    draw_speech_endpoint_tensor(ax, x0=0.36, y0=0.29, w=0.32, h=0.18)
    box(ax, (0.40, 0.49), (0.24, 0.075), "FlowHead-implied\nclean endpoints", fc="white", ec=GREEN, color=GREEN, fs=9.6, weight="bold")
    label(ax, 0.52, 0.27, "$D_1\\hat{Y}_\\psi,\\ D_2\\hat{Y}_\\psi$ along speech time", fs=11, color=GREEN, weight="bold")
    caption(ax, "Uses velocity-implied endpoints as a speech-time tensor and regularizes its dynamics.", color=GREEN)
    if own:
        return save(fig, "flow_type_04_endpoint_tensor_regularized_fm")


def save(fig, name):
    png = OUT / f"{name}.png"
    pdf = OUT / f"{name}.pdf"
    fig.savefig(png, dpi=260, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"name": name, "png": str(png), "pdf": str(pdf)}


def fig_overview():
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.4))
    for ax in axes.ravel():
        setup(ax)
    fig_conditional_fm(axes[0, 0])
    fig_endpoint_distillation(axes[0, 1])
    fig_consistency_fm(axes[1, 0])
    fig_etfm(axes[1, 1])
    fig.suptitle("Flow-Matching Objective Variants: What Is Being Optimized?", fontsize=18, weight="bold", y=0.995)
    return save(fig, "flow_type_00_overview_grid")


def main():
    outputs = [
        fig_overview(),
        fig_conditional_fm(),
        fig_endpoint_distillation(),
        fig_consistency_fm(),
        fig_etfm(),
    ]
    manifest = {
        "title": "Flow-matching type schematics",
        "generated_by": "make_flow_matching_type_schematics.py",
        "figures": outputs,
    }
    manifest_path = OUT / "flow_matching_type_schematics_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
