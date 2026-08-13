from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path("figures_latest")


def draw_flow_panel(ax):
    ax.set_title("Flow time $\\tau$: how one frame is generated", fontsize=12, pad=12)
    taus = np.linspace(0, 1, 120)
    y = 0.55 + 0.05 * np.sin(2 * np.pi * taus)
    ax.plot(taus, y, color="#4c78a8", linewidth=3.2)
    ax.scatter([0], [y[0]], s=130, color="#7f7f7f", zorder=3)
    ax.scatter([1], [y[-1]], s=140, color="#1b9e77", zorder=3)
    ax.annotate("$x_0^t$\nnoise", xy=(0, y[0]), xytext=(0.03, 0.25), fontsize=10, ha="center",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))
    ax.annotate("$x_1^t$\nclean endpoint", xy=(1, y[-1]), xytext=(0.82, 0.25), fontsize=10, ha="center",
                arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.2))
    for tau in [0.25, 0.50, 0.75]:
        yy = 0.55 + 0.05 * np.sin(2 * np.pi * tau)
        ax.scatter([tau], [yy], s=50, color="#4c78a8", zorder=3)
        ax.text(tau, yy + 0.08, f"$\\tau={tau:.2f}$", ha="center", fontsize=9)
    ax.annotate(
        "optimize velocity\n$v_\\theta(x_\\tau^t,\\tau,z_t) \\approx u^t$",
        xy=(0.52, 0.55),
        xytext=(0.34, 0.82),
        fontsize=10,
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#4c78a8", lw=1.4),
    )
    ax.text(0.50, 0.08, "same speech frame $t$", ha="center", fontsize=10, color="#333333")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1)
    ax.set_xlabel("generation progress $\\tau$")


def draw_speech_panel(ax):
    ax.set_title("Speech time $t$: how frames connect", fontsize=12, pad=12)
    t = np.linspace(0, 1, 9)
    y = 0.52 + 0.20 * np.sin(1.35 * np.pi * t + 0.15) + 0.05 * t
    ax.plot(t, y, color="#1b9e77", linewidth=3.0, marker="o", markersize=6, label="clean endpoint trajectory")
    rough = y + np.array([0.0, 0.05, -0.06, 0.08, -0.05, 0.06, -0.07, 0.04, 0.0])
    ax.plot(t, rough, color="#b8b8b8", linewidth=2.0, linestyle="--", marker="o", markersize=4, label="unstable generated endpoints")
    for i in range(1, len(t)):
        ax.annotate("", xy=(t[i], y[i]), xytext=(t[i - 1], y[i - 1]),
                    arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.1, shrinkA=6, shrinkB=6))
    mid = 4
    ax.annotate(
        "$\\Delta x_t = x_t-x_{t-1}$\nframe-to-frame motion",
        xy=(t[mid], y[mid]),
        xytext=(0.47, 0.88),
        fontsize=10,
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.4),
    )
    ax.annotate(
        "$\\Delta^2 x_t$\ncurvature / sudden turn",
        xy=(t[mid + 1], y[mid + 1]),
        xytext=(0.76, 0.23),
        fontsize=10,
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.4),
    )
    ax.axvspan(0, 0.20, color="#f2cf5b", alpha=0.25)
    ax.text(0.10, 0.09, "boundary\nregion", ha="center", fontsize=9)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0, 1)
    ax.set_xlabel("audio / speech frame index $t$")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    draw_flow_panel(axes[0])
    draw_speech_panel(axes[1])
    for ax in axes:
        ax.set_yticks([])
        ax.set_xticks([])
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#dddddd")
    fig.text(
        0.5,
        0.02,
        "Flow matching optimizes transport along $\\tau$ for each frame; endpoint dynamics regularization optimizes temporal consistency along speech time $t$.",
        ha="center",
        fontsize=12,
    )
    fig.suptitle("Two different time axes in Flow-SLM speech continuation", fontsize=15, y=1.02)
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    path = OUT / "flow_time_vs_speech_time_schematic.png"
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()
    print(path)


if __name__ == "__main__":
    main()
