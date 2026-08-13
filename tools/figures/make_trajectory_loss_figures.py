from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle


OUT = Path("figures_latest/trajectory_losses")
COLORS = {
    "target": "#4f8f3a",
    "pred": "#7b4aa0",
    "prefix": "#4f5661",
    "bad": "#c94a44",
    "accent": "#d08b2e",
    "grid": "#e8e3da",
    "ink": "#1f252d",
    "muted": "#707782",
    "bg": "#fbfaf7",
}


def setup_ax(ax, title, subtitle=None):
    ax.set_facecolor(COLORS["bg"])
    ax.set_xlim(-0.3, 7.4)
    ax.set_ylim(-1.8, 3.2)
    ax.axis("off")
    for x in np.arange(-0.5, 8.0, 0.5):
        ax.plot([x, x], [-2, 3.4], color=COLORS["grid"], lw=0.6, zorder=0)
    for y in np.arange(-2, 3.5, 0.5):
        ax.plot([-0.5, 7.8], [y, y], color=COLORS["grid"], lw=0.6, zorder=0)
    ax.text(-0.15, 3.02, title, fontsize=18, fontweight="bold", color=COLORS["ink"], va="top")
    if subtitle:
        ax.text(-0.15, 2.63, subtitle, fontsize=10.5, color=COLORS["muted"], va="top")


def curve():
    x = np.arange(0, 7)
    y = np.array([0.1, 0.55, 0.42, -0.15, 0.32, 0.95, 1.18])
    yp = np.array([-0.55, -0.32, -0.24, -0.37, -0.08, 0.17, 0.42])
    return x, y, yp


def draw_trajectory(ax, show_prefix=False):
    x, y, yp = curve()
    if show_prefix:
        px = np.array([-2, -1, 0])
        py = np.array([0.68, 0.38, 0.1])
        ax.plot(px, py, color=COLORS["prefix"], lw=3.0, alpha=0.8)
        ax.scatter(px, py, s=52, color=COLORS["prefix"], zorder=4)
    ax.plot(x, y, color=COLORS["target"], lw=3.2, alpha=0.9, label="target Y")
    ax.plot(x, yp, color=COLORS["pred"], lw=3.2, alpha=0.9, label="flow-induced Yhat")
    ax.scatter(x, y, s=58, color=COLORS["target"], zorder=4)
    ax.scatter(x, yp, s=58, color=COLORS["pred"], zorder=4)
    return x, y, yp


def arrow(ax, p0, p1, color, lw=2.6, ms=14, alpha=1.0, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=style,
            mutation_scale=ms,
            lw=lw,
            color=color,
            alpha=alpha,
            shrinkA=2,
            shrinkB=2,
        )
    )


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{name}.png"
    pdf = OUT / f"{name}.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor=COLORS["bg"])
    fig.savefig(pdf, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return png


def fig_overall():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    setup_ax(ax, "Endpoint-tensor trajectory losses", "All losses act along speech time after converting FlowHead velocity into implied endpoints.")
    x, y, yp = draw_trajectory(ax)
    ax.text(5.05, 1.72, r"$Y=\{y_i\}_{i=1}^{T_f}$", color=COLORS["target"], fontsize=15, fontweight="bold")
    ax.text(4.25, -0.78, r"$\hat{Y}_\psi(\tau)=\{\hat{y}_{\psi,i}(\tau)\}_{i=1}^{T_f}$", color=COLORS["pred"], fontsize=15, fontweight="bold")
    ax.text(0.2, -1.35, r"$\hat{y}_{\psi,i}(\tau)=x_\tau^i+(1-\tau)v_\psi^i-\sigma_{\min}x_0^i$", fontsize=16, color=COLORS["ink"])
    ax.text(0.2, -1.70, r"$\mathcal{L}_{total}=\mathcal{L}_{CFM}+\lambda_{tr}\mathcal{L}_{transition}+\lambda_{bd}\mathcal{L}_{boundary}+\lambda_{drift}\mathcal{L}_{drift}$", fontsize=15, color=COLORS["ink"])
    ax.legend(loc="upper right", frameon=False, fontsize=11)
    return save(fig, "loss_00_overall")


def fig_motion():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    setup_ax(ax, "Motion / transition displacement", "Match how much each endpoint moves from one speech frame to the next.")
    x, y, yp = draw_trajectory(ax)
    for i in [1, 2, 4, 5]:
        arrow(ax, (x[i - 1], y[i - 1]), (x[i], y[i]), COLORS["target"])
        arrow(ax, (x[i - 1], yp[i - 1]), (x[i], yp[i]), COLORS["pred"])
    ax.text(0.2, -1.23, r"$\Delta \hat{y}_{\psi,i}=\hat{y}_{\psi,i}-\hat{y}_{\psi,i-1},\quad \Delta y_i=y_i-y_{i-1}$", fontsize=16, color=COLORS["ink"])
    ax.text(0.2, -1.62, r"$\mathcal{L}_{motion}=\frac{1}{T_f-1}\sum_{i=2}^{T_f}\|\Delta\hat{y}_{\psi,i}-\Delta y_i\|_1$", fontsize=16, color=COLORS["ink"])
    ax.text(5.05, 2.1, "What it means in speech:\nlocal latent movement,\nphonetic/acoustic transition,\ntimbre and energy evolution", fontsize=11.5, color=COLORS["muted"])
    return save(fig, "loss_01_motion")


def fig_curvature():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    setup_ax(ax, "Curvature / acceleration", "Match the bend of the endpoint trajectory, not only the step size.")
    x, y, yp = draw_trajectory(ax)
    for i in [2, 3, 4]:
        ax.plot([x[i - 2], x[i - 1], x[i]], [y[i - 2], y[i - 1], y[i]], color=COLORS["target"], lw=6, alpha=0.18)
        ax.plot([x[i - 2], x[i - 1], x[i]], [yp[i - 2], yp[i - 1], yp[i]], color=COLORS["pred"], lw=6, alpha=0.18)
    ax.scatter([x[3]], [y[3]], s=210, facecolors="none", edgecolors=COLORS["target"], lw=2.5)
    ax.scatter([x[3]], [yp[3]], s=210, facecolors="none", edgecolors=COLORS["pred"], lw=2.5)
    ax.text(0.2, -1.18, r"$\Delta^2\hat{y}_{\psi,i}=\hat{y}_{\psi,i}-2\hat{y}_{\psi,i-1}+\hat{y}_{\psi,i-2}$", fontsize=15.5, color=COLORS["ink"])
    ax.text(0.2, -1.58, r"$\mathcal{L}_{curv}=\frac{1}{T_f-2}\sum_{i=3}^{T_f}\|\Delta^2\hat{y}_{\psi,i}-\Delta^2 y_i\|_1$", fontsize=15.5, color=COLORS["ink"])
    ax.text(5.1, 2.05, "What it means in speech:\ntrajectory bending,\nabrupt acoustic turns,\nprosody/timbre instability", fontsize=11.5, color=COLORS["muted"])
    return save(fig, "loss_02_curvature")


def fig_direction():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    setup_ax(ax, "Motion direction", "Match the direction of endpoint movement even when magnitude differs.")
    x, y, yp = draw_trajectory(ax)
    i = 5
    arrow(ax, (x[i - 1], y[i - 1]), (x[i], y[i]), COLORS["target"], lw=4, ms=20)
    arrow(ax, (x[i - 1], yp[i - 1]), (x[i], yp[i]), COLORS["pred"], lw=4, ms=20)
    ax.plot([x[i - 1], x[i - 1]], [yp[i - 1], y[i - 1]], color=COLORS["grid"], lw=2)
    ax.text(0.2, -1.22, r"$\mathcal{L}_{dir}=\frac{1}{T_f-1}\sum_{i=2}^{T_f}\left[1-\cos(\Delta\hat{y}_{\psi,i},\Delta y_i)\right]$", fontsize=16, color=COLORS["ink"])
    ax.text(4.65, 2.0, "Magnitude can be imperfect,\nbut the motion should point\nin a target-consistent direction.", fontsize=11.5, color=COLORS["muted"])
    return save(fig, "loss_03_direction")


def fig_boundary():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    setup_ax(ax, "Boundary loss", "Emphasize the first K continuation frames using the last prefix endpoints as history.")
    ax.set_xlim(-2.4, 7.4)
    x, y, yp = draw_trajectory(ax, show_prefix=True)
    K = 3
    ax.add_patch(Rectangle((-0.15, -1.05), K + 0.3, 2.85, facecolor="#f5dfb8", edgecolor=COLORS["accent"], lw=2, alpha=0.35))
    ax.text(0.1, 1.95, "first K continuation frames", color=COLORS["accent"], fontsize=12, fontweight="bold")
    for i in range(0, K):
        prev_y = 0.1 if i == 0 else y[i - 1]
        prev_yp = 0.1 if i == 0 else yp[i - 1]
        prev_x = 0 if i == 0 else x[i - 1]
        arrow(ax, (prev_x, prev_y), (x[i], y[i]), COLORS["target"], lw=2.6)
        arrow(ax, (prev_x, prev_yp), (x[i], yp[i]), COLORS["pred"], lw=2.6)
    ax.text(-1.85, 0.85, r"$c_{T_c-1},c_{T_c}$", color=COLORS["prefix"], fontsize=12, fontweight="bold")
    ax.text(-1.85, -1.25, r"$\mathcal{L}_{boundary}=\frac{1}{K}\sum_{i=1}^{K}\left[\|\Delta\hat{y}_{\psi,i}-\Delta y_i\|_1+\beta_{bd}\|\Delta^2\hat{y}_{\psi,i}-\Delta^2y_i\|_1\right]$", fontsize=14.5, color=COLORS["ink"])
    ax.text(4.55, 2.0, "What it means in speech:\nprompt-continuation onset,\nspeaker drift,\nenergy/F0 jumps,\nabrupt acoustic bends", fontsize=11.5, color=COLORS["muted"])
    return save(fig, "loss_04_boundary")


def fig_drift():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    setup_ax(ax, "Drift regularization", "Keep the adapted FlowHead velocity close to the frozen base FlowHead velocity.")
    t = np.linspace(0, 6, 7)
    base = 0.35 * np.sin(t * 0.8) + 0.55
    adapted = base + np.array([0.02, 0.14, 0.05, -0.12, -0.04, 0.12, 0.03])
    ax.plot(t, base, color=COLORS["prefix"], lw=3.2)
    ax.plot(t, adapted, color=COLORS["pred"], lw=3.2)
    ax.scatter(t, base, s=58, color=COLORS["prefix"], zorder=4)
    ax.scatter(t, adapted, s=58, color=COLORS["pred"], zorder=4)
    for xi, b, a in zip(t, base, adapted):
        ax.plot([xi, xi], [b, a], color=COLORS["bad"], lw=2.0, alpha=0.9)
    ax.text(0.2, -1.23, r"$v_0^i=F_{\theta_0}(x_\tau^i,\tau,z_i),\quad v_\psi^i=F_{\theta_0,\psi}(x_\tau^i,\tau,z_i)$", fontsize=15.5, color=COLORS["ink"])
    ax.text(0.2, -1.62, r"$\mathcal{L}_{drift}=\frac{1}{T_f}\sum_{i=1}^{T_f}\|v_\psi^i-v_0^i\|_2^2$", fontsize=16, color=COLORS["ink"])
    ax.text(4.65, 2.0, "What it means:\nregularize adaptation,\npreserve base Flow-SLM,\navoid over-correcting velocity", fontsize=11.5, color=COLORS["muted"])
    ax.text(4.9, 0.95, "base velocity", color=COLORS["prefix"], fontsize=12, fontweight="bold")
    ax.text(4.9, 0.55, "adapted velocity", color=COLORS["pred"], fontsize=12, fontweight="bold")
    return save(fig, "loss_05_drift")


def fig_energy_distance():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    setup_ax(ax, "Trajectory energy distance", "A distribution-level objective over several sampled endpoint trajectories.")
    x, y, yp = draw_trajectory(ax)
    rng = np.random.default_rng(2)
    for k, offset in enumerate([-0.35, -0.05, 0.25]):
        ys = yp + offset + rng.normal(0, 0.06, size=yp.shape)
        ax.plot(x, ys, color=COLORS["pred"], lw=2.2, alpha=0.35)
        ax.scatter(x, ys, s=30, color=COLORS["pred"], alpha=0.35)
    ax.text(0.2, -1.12, r"$\mathcal{E}(\{\hat{Y}^{(k)}\},Y)=2\,\mathbb{E}_k[d(\hat{Y}^{(k)},Y)]-\mathbb{E}_{k\ne l}[d(\hat{Y}^{(k)},\hat{Y}^{(l)})]$", fontsize=14.3, color=COLORS["ink"])
    ax.text(0.2, -1.55, r"$d(A,B)=\mathrm{mean}_{i}\|a_i-b_i\|_2\ \mathrm{or}\ \|a_i-b_i\|_1$", fontsize=15, color=COLORS["ink"])
    ax.text(4.6, 2.0, "What it means:\nbring sampled trajectories\ntoward target while accounting\nfor sample dispersion.", fontsize=11.5, color=COLORS["muted"])
    return save(fig, "loss_06_energy_distance")


def contact_sheet(paths):
    images = [plt.imread(p) for p in paths]
    fig, axes = plt.subplots(4, 2, figsize=(14, 18))
    axes = axes.flatten()
    for ax, img, p in zip(axes, images, paths):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(Path(p).stem.replace("_", " "), fontsize=12, color=COLORS["ink"])
    for ax in axes[len(images):]:
        ax.axis("off")
    fig.tight_layout(pad=1.0)
    return save(fig, "loss_99_contact_sheet")


def main():
    paths = [
        fig_overall(),
        fig_motion(),
        fig_curvature(),
        fig_direction(),
        fig_boundary(),
        fig_drift(),
        fig_energy_distance(),
    ]
    contact = contact_sheet(paths)
    manifest = OUT / "README.md"
    manifest.write_text(
        "# Trajectory Loss Figures\n\n"
        + "\n".join(f"- `{p.name}`" for p in paths)
        + f"\n- `{contact.name}`\n"
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
