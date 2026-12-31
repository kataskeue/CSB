"""Generate publication-grade ZLab figures and tables (267 GPU runs) with generous padding and zero overlap."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "axes.linewidth": 0.9,
    "text.color": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 260,
})

# ZLab palette
C_CSB = "#dc8969"     # warm coral (ours)
C_LOGDET = "#483e8c"  # deep indigo (isotropic log-det)
C_VICREG = "#1b76d2"  # clean blue (VICReg)
C_SCALAR = "#7f8c8d"  # slate gray (trace)
C_EMA = "#aeb6bf"     # light gray (EMA)
C_NAIVE = "#d5dbdb"   # very light gray (naive)

METHOD_ORDER = ["naive", "ema_tuned", "scalar", "vicreg", "sdb", "csb"]
METHOD_LABELS = {
    "naive": "Naive",
    "ema_tuned": "EMA",
    "scalar": "Trace",
    "vicreg": "VICReg",
    "sdb": "Log-det",
    "csb": "CSB (ours)",
}
METHOD_COLORS = {
    "naive": C_NAIVE,
    "ema_tuned": C_EMA,
    "scalar": C_SCALAR,
    "vicreg": C_VICREG,
    "sdb": C_LOGDET,
    "csb": C_CSB,
}


def agg(rows, key):
    vals = [r[key] for r in rows if key in r and np.isfinite(r[key])]
    if not vals:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.std(vals))


def draw_box(ax, x, y, w, h, text, fc="#ffffff", ec="#000000", tc="#000000", lw=0.9, fs=9.2):
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", color=tc, fontsize=fs, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, lw=1.0, color="#000000", ls="-"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0),
        zorder=5,
    )


def make_fig1_mechanism(fig_dir: str):
    """Figure 1: Spacious, zero-overlap ZLab architecture diagram (left) + spectral penalty curves (right)."""
    fig = plt.figure(figsize=(10.4, 3.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.28, 1.0], wspace=0.20)

    # Left: Spacious symmetric JEPA + CSB architecture diagram
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-0.02, 1.08)
    ax.set_ylim(-0.04, 0.80)
    ax.axis("off")
    ax.set_title("(a) Symmetric JEPA with Capped Spectral Barrier", pad=8, fontsize=11.5)

    # Coordinates carefully spaced with generous margins inside every box
    # Top row (y = 0.50 .. 0.64, mid = 0.57)
    draw_box(ax, 0.00, 0.50, 0.11, 0.14, r"$o_t$", fc="#f5f6f8", fs=10.0)
    draw_box(ax, 0.17, 0.50, 0.22, 0.14, r"Encoder $E_\theta$", fc="#eef4fc", ec="#1b76d2", fs=9.5)
    draw_box(ax, 0.45, 0.50, 0.10, 0.14, r"$z_t$", fc="#ffffff", fs=10.0)
    draw_box(ax, 0.61, 0.50, 0.23, 0.14, r"Predictor $P_\phi$", fc="#f2f1f8", ec="#483e8c", fs=9.5)
    draw_box(ax, 0.90, 0.50, 0.14, 0.14, r"$\hat{z}_{t+1}$", fc="#ffffff", fs=10.0)

    draw_arrow(ax, 0.11, 0.57, 0.17, 0.57)
    draw_arrow(ax, 0.39, 0.57, 0.45, 0.57)
    draw_arrow(ax, 0.55, 0.57, 0.61, 0.57)
    draw_arrow(ax, 0.84, 0.57, 0.90, 0.57)

    # Action input into Predictor from top
    ax.text(0.725, 0.75, r"action $a_t$", ha="center", va="center", fontsize=9.5)
    draw_arrow(ax, 0.725, 0.71, 0.725, 0.64)

    # Bottom row (y = 0.21 .. 0.35, mid = 0.28)
    draw_box(ax, 0.00, 0.21, 0.11, 0.14, r"$o_{t+1}$", fc="#f5f6f8", fs=10.0)
    draw_box(ax, 0.17, 0.21, 0.22, 0.14, r"Encoder $E_\theta$", fc="#eef4fc", ec="#1b76d2", fs=9.5)
    draw_box(ax, 0.45, 0.21, 0.10, 0.14, r"$z_{t+1}$", fc="#ffffff", fs=10.0)
    draw_box(ax, 0.90, 0.21, 0.14, 0.14, r"$\mathcal{L}_{\mathrm{pred}}$", fc="#f5f6f8", fs=10.0)

    draw_arrow(ax, 0.11, 0.28, 0.17, 0.28)
    draw_arrow(ax, 0.39, 0.28, 0.45, 0.28)
    draw_arrow(ax, 0.55, 0.28, 0.90, 0.28)
    draw_arrow(ax, 0.97, 0.50, 0.97, 0.35)

    # Shared weights indicator cleanly between the two Encoder boxes
    ax.plot([0.28, 0.28], [0.35, 0.50], color="#1b76d2", lw=1.0, ls="--", zorder=2)
    ax.text(0.28, 0.425, "shared weights (no EMA)", ha="center", va="center", fontsize=8.2, color="#1b76d2",
            bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none"), zorder=4)

    # Wide, spacious CSB block at bottom (y = -0.01 .. 0.12)
    draw_box(
        ax, 0.10, -0.01, 0.80, 0.13,
        r"CSB on $\Sigma(Z)$: penalize only $\sigma_k < \tau$",
        fc="#483e8c", ec="#000000", tc="#ffffff", fs=9.5,
    )
    # Arrow from z_{t+1} down to CSB block
    draw_arrow(ax, 0.50, 0.21, 0.50, 0.12)

    # Right: Spectral penalty curves
    ax2 = fig.add_subplot(gs[0, 1])
    s = np.linspace(0.008, 1.25, 400)
    tau = 0.25
    y_vic = np.maximum(0.0, 1.0 - np.sqrt(s + 1e-4))
    y_ld = 0.5 * s - 0.5 * np.log(s) - 0.5
    y_csb = np.where(s < tau, -np.log(s / tau) + s / tau - 1.0, 0.0)

    ax2.plot(s, y_vic, color=C_VICREG, linestyle=":", linewidth=2.1, label="VICReg (finite at 0)")
    ax2.plot(s, y_ld, color=C_LOGDET, linestyle="--", linewidth=2.1, label="Log-det (pulls all dims to 1)")
    ax2.plot(s, y_csb, color=C_CSB, linestyle="-", linewidth=2.5, label=r"CSB (ours, zero above $\tau$)")
    ax2.axvline(tau, color="#000000", linestyle=":", linewidth=0.95, alpha=0.75)
    ax2.text(tau + 0.03, 1.95, r"floor $\tau$", fontsize=9.5)

    ax2.set_xlim(0.0, 1.25)
    ax2.set_ylim(-0.08, 2.5)
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    ax2.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax2.set_xlabel(r"Covariance eigenvalue $\sigma_k$")
    ax2.set_ylabel("Spectral penalty")
    ax2.set_title("(b) Spectral penalty vs. eigenvalue", pad=8, fontsize=11.5)
    ax2.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax2.legend(frameon=False, loc="upper right", fontsize=9.0)

    plt.savefig(os.path.join(fig_dir, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig2_mujoco_and_mpc(data_main, fig_dir: str):
    """Figure 3 (in paper): Symmetrical 2x3 layout — top: 3 real MuJoCo benchmarks; bottom: 3 MPC bar charts."""
    fig = plt.figure(figsize=(9.6, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.95, 1.25], hspace=0.42, wspace=0.20)

    sample_dir = os.path.join(fig_dir, "mujoco_samples")
    env_imgs = [
        ("Reacher-v5.png", "(a) MuJoCo Reacher-v5 (8D, 2D act)"),
        ("Hopper-v5.png", "(b) MuJoCo Hopper-v5 (11D, 3D act)"),
        ("HalfCheetah-v5.png", "(c) MuJoCo HalfCheetah-v5 (17D, 6D act)"),
    ]
    for col, (fname, title) in enumerate(env_imgs):
        ax = fig.add_subplot(gs[0, col])
        im = Image.open(os.path.join(sample_dir, fname))
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#000000")
            sp.set_linewidth(0.85)
        ax.set_title(title, pad=6, fontsize=10.0)

    x = np.arange(len(METHOD_ORDER))
    colors = [METHOD_COLORS[m] for m in METHOD_ORDER]
    labels = ["Naive", "EMA", "Trace", "VICReg", "Log-det", "CSB"]
    panels = [
        ("main_tworoom", "(d) TwoRoomMaze"),
        ("main_distractor", "(e) DistractorMaze"),
        ("main_reacher", "(f) MuJoCo Reacher-v5"),
    ]
    for col, (tag, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, col])
        sub = [r for r in data_main if r["tag"] == tag]
        means = [100.0 * agg([r for r in sub if r["method"] == m], "mpc_success_rate")[0] for m in METHOD_ORDER]
        stds = [100.0 * agg([r for r in sub if r["method"] == m], "mpc_success_rate")[1] for m in METHOD_ORDER]
        bars = ax.bar(x, means, yerr=stds, color=colors, width=0.64, capsize=2.8, edgecolor="#000000", linewidth=0.65)
        # Clean numeric labels above top bars for instant scannability
        for b, val, sd in zip(bars, means, stds):
            if val >= 20:
                ax.text(b.get_x() + b.get_width() / 2.0, min(val + sd + 3.0, 102), f"{val:.0f}",
                        ha="center", va="bottom", fontsize=8.0, color="#000000")
        ax.set_title(title, pad=7, fontsize=10.5)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=9.0)
        ax.grid(axis="y", linestyle="--", alpha=0.25, color="#888888")
        if col == 0:
            ax.set_ylabel("MPC success (%)")
        else:
            ax.set_yticklabels([])

    plt.savefig(os.path.join(fig_dir, "fig2_main_mpc.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig3_stress_and_ow(data_main, data_sig, fig_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.05))

    stress = [r for r in data_main if r["tag"] == "stress_pw"]
    pws = sorted(set(r["pred_weight"] for r in stress))
    for m, marker, ls, lw in [("vicreg", "s", ":", 2.0), ("sdb", "^", "--", 2.0), ("csb", "o", "-", 2.3)]:
        ys = [100.0 * agg([r for r in stress if r["method"] == m and r["pred_weight"] == pw], "mpc_success_rate")[0] for pw in pws]
        es = [100.0 * agg([r for r in stress if r["method"] == m and r["pred_weight"] == pw], "mpc_success_rate")[1] for pw in pws]
        ax1.errorbar(pws, ys, yerr=es, label=METHOD_LABELS[m], color=METHOD_COLORS[m], marker=marker, linestyle=ls, linewidth=lw, markersize=5.5, capsize=3)

    # Add tuned SIGReg (LeJEPA, lam=5.0) to the stress test!
    sig_ys, sig_es = [], []
    for pw in pws:
        if pw == 1.0:
            rows = [r for r in data_sig if r["tag"] == "sig_tune" and r["env"] == "tworoom" and r["lam"] == 5.0]
        else:
            rows = [r for r in data_sig if r["tag"] == "sig_stress" and r["pred_weight"] == pw]
        sig_ys.append(100.0 * agg(rows, "mpc_success_rate")[0])
        sig_es.append(100.0 * agg(rows, "mpc_success_rate")[1])
    ax1.errorbar(pws, sig_ys, yerr=sig_es, label="SIGReg (LeJEPA)", color="#2e7d32", marker="D", linestyle="-.", linewidth=1.9, markersize=5.0, capsize=3)

    ax1.set_xscale("log")
    ax1.set_xticks([1, 10, 50, 200])
    ax1.set_xticklabels(["1", "10", "50", "200"])
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xlabel(r"Prediction loss weight $\alpha_{\mathrm{pred}}$")
    ax1.set_ylabel("MPC success (%)")
    ax1.set_title("(a) Collapse under high prediction weight", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax1.legend(frameon=False, loc="center right", bbox_to_anchor=(0.99, 0.35), fontsize=8.3)

    abl = [r for r in data_main if r["tag"] == "ablation_ow"]
    lams = sorted(set(r["lam"] for r in abl))
    for m, marker, ls, lw in [("sdb", "^", "--", 2.0), ("csb", "o", "-", 2.3)]:
        ys = [100.0 * agg([r for r in abl if r["method"] == m and r["lam"] == l], "mpc_success_rate")[0] for l in lams]
        es = [100.0 * agg([r for r in abl if r["method"] == m and r["lam"] == l], "mpc_success_rate")[1] for l in lams]
        ax2.errorbar(lams, ys, yerr=es, label=METHOD_LABELS[m], color=METHOD_COLORS[m], marker=marker, linestyle=ls, linewidth=lw, markersize=5.5, capsize=3)
    ax2.set_xscale("log")
    ax2.set_xticks([0.002, 0.01, 0.05, 0.15, 0.5])
    ax2.set_xticklabels(["0.002", "0.01", "0.05", "0.15", "0.5"])
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xlabel(r"Barrier weight $\lambda$")
    ax2.set_ylabel("MPC success (%)")
    ax2.set_title("(b) Over-whitening at high barrier weight", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax2.legend(frameon=False, loc="lower left", fontsize=8.5)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(os.path.join(fig_dir, "fig3_stress_and_ow.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig4_tau_and_scaling(data_up, fig_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.05))

    ts = [r for r in data_up if r["tag"] == "tau_sweep"]
    taus = sorted(set(r["tau"] for r in ts))
    mp_m = [100.0 * agg([r for r in ts if abs(r["tau"] - t) < 1e-6], "mpc_success_rate")[0] for t in taus]
    mp_s = [100.0 * agg([r for r in ts if abs(r["tau"] - t) < 1e-6], "mpc_success_rate")[1] for t in taus]

    ax1.errorbar(taus, mp_m, yerr=mp_s, color=C_CSB, marker="o", linewidth=2.3, markersize=5.5, capsize=3, label="CSB MPC (%)")
    ax1.axhline(91.0, color=C_VICREG, linestyle=":", linewidth=1.7, label="VICReg (91%)")
    ax1.axhline(72.0, color=C_LOGDET, linestyle="--", linewidth=1.7, label="Log-det (72%)")
    ax1.set_xscale("log")
    ax1.set_xticks([0.002, 0.005, 0.01, 0.05, 0.15, 0.3])
    ax1.set_xticklabels(["0.002", "0.005", "0.01", "0.05", "0.15", "0.3"])
    ax1.set_ylim(40, 108)
    ax1.set_yticks([40, 60, 80, 100])
    ax1.set_xlabel(r"Spectral floor $\tau$")
    ax1.set_ylabel("MPC success (%)")
    ax1.set_title(r"(a) Floor $\tau$ control on MuJoCo Reacher", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax1.legend(frameon=False, loc="lower left", fontsize=8.8)

    ds = [r for r in data_up if r["tag"] == "d_scaling"]
    dims = [16, 64, 128]
    x = np.arange(len(dims))
    width = 0.24
    for offset, (m, lbl) in zip([-width, 0.0, width], [("vicreg", "VICReg"), ("sdb", "Log-det"), ("csb", "CSB (ours)")]):
        ys = [100.0 * agg([r for r in ds if r["latent_dim"] == d and r["method"] == m], "mpc_success_rate")[0] for d in dims]
        es = [100.0 * agg([r for r in ds if r["latent_dim"] == d and r["method"] == m], "mpc_success_rate")[1] for d in dims]
        ax2.bar(x + offset, ys, yerr=es, width=width, color=METHOD_COLORS[m], edgecolor="#000000", linewidth=0.65, capsize=2.5, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["d = 16", "d = 64", "d = 128"])
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Latent dimension $d$")
    ax2.set_ylabel("MPC success (%)")
    ax2.set_title("(b) Latent scaling on MuJoCo Reacher", pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.25, color="#888888")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.8)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(os.path.join(fig_dir, "fig4_tau_and_scaling.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_figA1_full_spectra(data_up, fig_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.05))

    sub64 = [r for r in data_up if r["tag"] == "d_scaling" and r["latent_dim"] == 64]
    ks64 = np.arange(1, 65)
    for m, ls, lw in [("vicreg", ":", 2.0), ("sdb", "--", 2.0), ("csb", "-", 2.3)]:
        rows = [r for r in sub64 if r["method"] == m]
        spec = np.mean([r["eigs_desc"][:64] for r in rows], axis=0)
        ax1.plot(ks64, np.maximum(spec, 1e-6), label=METHOD_LABELS[m], color=METHOD_COLORS[m], linestyle=ls, linewidth=lw)
    ax1.axhline(0.01, color="#000000", linestyle=":", linewidth=0.95, label=r"CSB floor $\tau=0.01$")
    ax1.set_yscale("log")
    ax1.set_xlim(1, 64)
    ax1.set_xticks([1, 16, 32, 48, 64])
    ax1.set_ylim(1e-5, 2.0)
    ax1.set_xlabel("Eigenvalue index $k$")
    ax1.set_ylabel(r"Eigenvalue $\sigma_k$")
    ax1.set_title("(a) Full 64D spectrum on Reacher-v5", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax1.legend(frameon=False, loc="lower left", fontsize=8.5)

    sub32 = [r for r in data_up if r["tag"] == "loco_hopper_state"]
    ks32 = np.arange(1, 33)
    for m, ls, lw in [
        ("naive", ":", 1.5), ("ema_tuned", ":", 1.5), ("scalar", "-.", 1.8),
        ("vicreg", ":", 1.9), ("sdb", "--", 2.0), ("csb", "-", 2.3),
    ]:
        rows = [r for r in sub32 if r["method"] == m]
        spec = np.mean([r["eigs_desc"][:32] for r in rows], axis=0)
        ax2.plot(ks32, np.maximum(spec, 1e-7), label=METHOD_LABELS[m], color=METHOD_COLORS[m], linestyle=ls, linewidth=lw)
    ax2.set_yscale("log")
    ax2.set_xlim(1, 32)
    ax2.set_xticks([1, 8, 16, 24, 32])
    ax2.set_ylim(1e-7, 2.0)
    ax2.set_xlabel("Eigenvalue index $k$")
    ax2.set_ylabel(r"Eigenvalue $\sigma_k$")
    ax2.set_title("(b) Full 32D spectrum on Hopper-v5", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax2.legend(frameon=False, ncol=2, loc="lower left", fontsize=8.0)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(os.path.join(fig_dir, "figA1_spectra.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_figA2_dynamics(data_main, fig_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.0))
    sub = [r for r in data_main if r["tag"] == "main_distractor"]
    for m, ls, lw in [
        ("naive", ":", 1.5), ("ema_tuned", ":", 1.5), ("scalar", "-.", 1.8),
        ("vicreg", ":", 1.9), ("sdb", "--", 2.0), ("csb", "-", 2.3),
    ]:
        rows = [r for r in sub if r["method"] == m and r.get("history")]
        epochs = [h["epoch"] for h in rows[0]["history"]]
        er = np.array([[h["erank"] for h in r["history"]] for r in rows])
        ax1.plot(epochs, er.mean(0), label=METHOD_LABELS[m], color=METHOD_COLORS[m], linestyle=ls, marker="o", markersize=4, linewidth=lw)
    ax1.set_xticks([1, 10, 20, 30, 45])
    ax1.set_ylim(0, 16.5)
    ax1.set_yticks([0, 4, 8, 12, 16])
    ax1.set_xlabel("Training epoch")
    ax1.set_ylabel("Effective rank (/16)")
    ax1.set_title("(a) Rank evolution on DistractorMaze", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax1.legend(frameon=False, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.48), fontsize=8.2)

    abl = [r for r in data_main if r["tag"] == "ablation_ow"]
    lams = sorted(set(r["lam"] for r in abl))
    for m, marker, ls, lw in [("sdb", "^", "--", 2.0), ("csb", "o", "-", 2.3)]:
        ys = [agg([r for r in abl if r["method"] == m and r["lam"] == l], "sigma_min")[0] for l in lams]
        es = [agg([r for r in abl if r["method"] == m and r["lam"] == l], "sigma_min")[1] for l in lams]
        ax2.errorbar(lams, ys, yerr=es, label=METHOD_LABELS[m], color=METHOD_COLORS[m], marker=marker, linestyle=ls, linewidth=lw, markersize=5.5, capsize=3)
    ax2.axhline(0.05, color="#000000", linestyle=":", linewidth=1.0, label=r"CSB floor $\tau = 0.05$")
    ax2.set_xscale("log")
    ax2.set_xticks([0.002, 0.01, 0.05, 0.15, 0.5])
    ax2.set_xticklabels(["0.002", "0.01", "0.05", "0.15", "0.5"])
    ax2.set_ylim(0.0, 0.32)
    ax2.set_yticks([0.0, 0.05, 0.10, 0.20, 0.30])
    ax2.set_xlabel(r"Barrier weight $\lambda$")
    ax2.set_ylabel(r"Min eigenvalue $\sigma_{\min}(\Sigma)$")
    ax2.set_title(r"(b) Spectral floor capping at $\tau = 0.05$", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax2.legend(frameon=False, loc="upper left")

    plt.tight_layout(w_pad=1.8)
    plt.savefig(os.path.join(fig_dir, "figA2_dynamics.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_figA3_cheetah_and_kappa(data_main, data_up, fig_dir: str):
    """Appendix Figure A3: (a) Full 32D spectrum on HalfCheetah-v5; (b) Gradient-transfer kappa across alpha_pred."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.0))

    sub32 = [r for r in data_up if r["tag"] == "loco_cheetah_state"]
    ks32 = np.arange(1, 33)
    for m, ls, lw in [
        ("naive", ":", 1.5), ("ema_tuned", ":", 1.5), ("scalar", "-.", 1.8),
        ("vicreg", ":", 1.9), ("sdb", "--", 2.0), ("csb", "-", 2.3),
    ]:
        rows = [r for r in sub32 if r["method"] == m]
        spec = np.mean([r["eigs_desc"][:32] for r in rows], axis=0)
        ax1.plot(ks32, np.maximum(spec, 1e-7), label=METHOD_LABELS[m], color=METHOD_COLORS[m], linestyle=ls, linewidth=lw)
    ax1.set_yscale("log")
    ax1.set_xlim(1, 32)
    ax1.set_xticks([1, 8, 16, 24, 32])
    ax1.set_ylim(1e-7, 2.0)
    ax1.set_xlabel("Eigenvalue index $k$")
    ax1.set_ylabel(r"Eigenvalue $\sigma_k$")
    ax1.set_title("(a) Full 32D spectrum on HalfCheetah-v5", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax1.legend(frameon=False, ncol=2, loc="lower left", fontsize=8.0)

    stress = [r for r in data_main if r["tag"] == "stress_pw"]
    pws = sorted(set(r["pred_weight"] for r in stress))
    for m, marker, ls, lw in [("vicreg", "s", ":", 2.0), ("sdb", "^", "--", 2.0), ("csb", "o", "-", 2.3)]:
        ys = [agg([r for r in stress if r["method"] == m and r["pred_weight"] == pw], "kappa")[0] for pw in pws]
        es = [agg([r for r in stress if r["method"] == m and r["pred_weight"] == pw], "kappa")[1] for pw in pws]
        ax2.errorbar(pws, np.maximum(ys, 1e-3), yerr=es, label=METHOD_LABELS[m], color=METHOD_COLORS[m], marker=marker, linestyle=ls, linewidth=lw, markersize=5.5, capsize=3)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([1, 10, 50, 200])
    ax2.set_xticklabels(["1", "10", "50", "200"])
    ax2.set_xlabel(r"Prediction loss weight $\alpha_{\mathrm{pred}}$")
    ax2.set_ylabel(r"Gradient transfer $\kappa$")
    ax2.set_title(r"(b) Empirical $\kappa$ under prediction stress", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax2.legend(frameon=False, loc="lower left", fontsize=8.5)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(os.path.join(fig_dir, "figA3_cheetah_kappa.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_tables(data_main, data_up, data_sig, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    # Appendix Table: SIGReg (LeJEPA) tuning & over-whitening sweep (lam in {1, 5, 20})
    tsig = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Environment & $\lambda_{\mathrm{SIGReg}}$ & $\sigma_{\min}(\Sigma)$ & Eff.\ rank & Probe $R^2$ & MPC (\%) \\",
        r"\midrule",
    ]
    for e_idx, (env_k, lbl) in enumerate([("tworoom", "TwoRoomMaze"), ("distractor", "DistractorMaze"), ("reacher", "MuJoCo Reacher")]):
        for l_idx, lam in enumerate([1.0, 5.0, 20.0]):
            rows = [r for r in data_sig if r["tag"] == "sig_tune" and r["env"] == env_k and r["lam"] == lam]
            sm_m, sm_s = agg(rows, "sigma_min")
            er_m, er_s = agg(rows, "erank")
            r2_m, r2_s = agg(rows, "probe_r2")
            mp_m, mp_s = agg(rows, "mpc_success_rate")
            el = lbl if l_idx == 0 else ""
            tsig.append(f"{el} & {lam:g} & ${sm_m:.4f} \\pm {sm_s:.4f}$ & ${er_m:.1f} \\pm {er_s:.1f}$ & ${r2_m:.3f} \\pm {r2_s:.3f}$ & ${100*mp_m:.1f} \\pm {100*mp_s:.1f}$ \\\\")
        if e_idx < 2:
            tsig.append(r"\midrule")
    tsig += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out_dir, "table_sigreg.tex"), "w") as f:
        f.write("\n".join(tsig) + "\n")

    # Appendix Table A2: Full d-scaling table (mean +- std)
    ds = [r for r in data_up if r["tag"] == "d_scaling"]
    ta2 = [
        r"\begin{tabular}{clccccc}",
        r"\toprule",
        r"Latent $d$ & Method & $\sigma_{\min}(\Sigma)$ & Eff.\ rank & Probe $R^2$ & 4-Step NMSE & MPC (\%) \\",
        r"\midrule",
    ]
    for d_idx, d in enumerate([16, 64, 128]):
        for m_idx, m in enumerate(["vicreg", "sdb", "csb"]):
            rows = [r for r in ds if r["latent_dim"] == d and r["method"] == m]
            sm_m, sm_s = agg(rows, "sigma_min")
            er_m, er_s = agg(rows, "erank")
            r2_m, r2_s = agg(rows, "probe_r2")
            nm_m, nm_s = agg(rows, "nmse_h4")
            mp_m, mp_s = agg(rows, "mpc_success_rate")
            dl = str(d) if m_idx == 0 else ""
            ta2.append(
                f"{dl} & {METHOD_LABELS[m]} & ${sm_m:.4f} \\pm {sm_s:.4f}$ & ${er_m:.1f} \\pm {er_s:.1f}$ "
                f"& ${r2_m:.3f} \\pm {r2_s:.3f}$ & ${nm_m:.3f} \\pm {nm_s:.3f}$ & ${100*mp_m:.1f} \\pm {100*mp_s:.1f}$ \\\\"
            )
        if d_idx < 2:
            ta2.append(r"\midrule")
    ta2 += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out_dir, "table_dscaling.tex"), "w") as f:
        f.write("\n".join(ta2) + "\n")

    # Appendix Table A3: Full mean +- std for main 4 benchmarks
    env_specs = [
        ("main_tworoom", "TwoRoomMaze"),
        ("main_distractor", "DistractorMaze"),
        ("main_pendulum", "PixelPendulum"),
        ("main_reacher", "MuJoCo Reacher"),
    ]
    ta3 = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Environment & Method & $\sigma_{\min}(\Sigma)$ & Eff.\ rank & Probe $R^2$ & MPC (\%) \\",
        r"\midrule",
    ]
    for e_idx, (tag, lbl) in enumerate(env_specs):
        sub = [r for r in data_main if r["tag"] == tag]
        for m_idx, m in enumerate(METHOD_ORDER):
            rows = [r for r in sub if r["method"] == m]
            sm_m, sm_s = agg(rows, "sigma_min")
            er_m, er_s = agg(rows, "erank")
            r2_m, r2_s = agg(rows, "probe_r2")
            mp_m, mp_s = agg(rows, "mpc_success_rate")
            el = lbl if m_idx == 0 else ""
            ta3.append(
                f"{el} & {METHOD_LABELS[m]} & ${sm_m:.4f} \\pm {sm_s:.4f}$ & ${er_m:.1f} \\pm {er_s:.1f}$ "
                f"& ${r2_m:.3f} \\pm {r2_s:.3f}$ & ${100*mp_m:.1f} \\pm {100*mp_s:.1f}$ \\\\"
            )
        if e_idx < len(env_specs) - 1:
            ta3.append(r"\midrule")
    ta3 += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out_dir, "table_main_fullstd.tex"), "w") as f:
        f.write("\n".join(ta3) + "\n")


def main():
    data_main = json.load(open("results/final_all.json"))
    data_up = json.load(open("results/upgrade_state.json"))
    data_sig = json.load(open("results/sigreg_tuned.json"))
    os.makedirs("figures", exist_ok=True)
    make_fig1_mechanism("figures")
    make_fig2_mujoco_and_mpc(data_main, "figures")
    make_fig3_stress_and_ow(data_main, data_sig, "figures")
    make_fig4_tau_and_scaling(data_up, "figures")
    make_figA1_full_spectra(data_up, "figures")
    make_figA2_dynamics(data_main, "figures")
    make_figA3_cheetah_and_kappa(data_main, data_up, "figures")
    make_tables(data_main, data_up, data_sig, "results/tables")
    print("Rebuilt all 7 figures + SIGReg (LeJEPA) comparison tables.")


if __name__ == "__main__":
    main()
