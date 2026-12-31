"""Generate equal-budget tuning table, dim-scaling + corrected PCA table, and fig5_polish.pdf for ICWM1."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
data = json.load(open(ROOT / "results" / "icwm1_polish.json"))
pca_fix = json.load(open(ROOT / "results" / "icwm1_pca_fix.json"))

groups = defaultdict(list)
for r in data:
    groups[(r["tag"], r["env"], r["method"], r["cfg_id"], r["latent_dim"])].append(r)

pca_groups = defaultdict(list)
for r in pca_fix:
    pca_groups[r["cfg_id"]].append(r)

method_names = {"logdet": "Log-det", "csb": "CSB (Ours)", "vicreg": "VICReg", "sigreg": "SIGReg"}

def fmt_cfg(m: str, cid: str) -> str:
    if m == "sigreg":
        return {"lam05": r"$\lambda=0.5$", "lam10": r"$\lambda=1.0$", "lam50": r"$\lambda=5.0$", "lam20": r"$\lambda=20$"}[cid]
    return {
        "lam002": r"$\lambda=0.002$", "lam01": r"$\lambda=0.01$", "lam05": r"$\lambda=0.05$", "lam20": r"$\lambda=0.20$",
        "lam01_t005": r"$\lambda=0.01,\tau=0.005$", "lam05_t005": r"$\lambda=0.05,\tau=0.005$",
        "lam05_t02": r"$\lambda=0.05,\tau=0.02$", "lam05_t05": r"$\lambda=0.05,\tau=0.05$",
        "vw01": r"$w_v=0.1$", "vw05": r"$w_v=0.5$", "vw10": r"$w_v=1.0$", "vw50": r"$w_v=5.0$",
    }[cid]

# 1. table_eq_tune.tex
lines = [
    r"\begin{tabular}{@{}llccccc@{}}",
    r"\toprule",
    r"Env & Method & Best Config (of 4) & Best MPC (\%) & Range (4 cfgs) & Probe $R^2$ & Dist.\ $\rho_s$ \\",
    r"\midrule",
]
for env_k, env_lbl in [("tworoom", r"\texttt{TwoRoomMaze}"), ("reacher", r"\texttt{Reacher-v5}")]:
    for idx_m, m in enumerate(["logdet", "csb", "vicreg", "sigreg"]):
        cands = []
        for (tag, env, meth, cid, d), rs in groups.items():
            if tag == "eq_tune" and env == env_k and meth == m:
                mpcs = [r["mpc_success_rate"] * 100 for r in rs]
                cands.append((
                    float(np.mean(mpcs)), float(np.std(mpcs)), cid,
                    float(np.mean([r["probe_r2"] for r in rs])),
                    float(np.mean([r["dist_spearman"] for r in rs])),
                ))
        cands.sort(key=lambda x: x[0], reverse=True)
        best = cands[0]
        lo = min(c[0] for c in cands)
        hi = max(c[0] for c in cands)
        env_cell = env_lbl if idx_m == 0 else ""
        best_mpc_s = f"{best[0]:.1f} $\\pm$ {best[1]:.1f}"
        if (env_k == "tworoom" and m == "logdet") or (env_k == "reacher" and m == "vicreg"):
            best_mpc_s = r"\textbf{" + best_mpc_s + "}"
        lines.append(
            f"{env_cell} & {method_names[m]} & {fmt_cfg(m, best[2])} & {best_mpc_s} & "
            f"{lo:.1f}--{hi:.1f} & {best[3]:.3f} & {best[4]:.3f} \\\\"
        )
    if env_k == "tworoom":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "results" / "tables" / "table_eq_tune.tex").write_text("\n".join(lines) + "\n")

# 2. table_dim_pca.tex (using strictly matched corrected PCA results; zero-action baseline = 0.0%)
lines2 = [
    r"\begin{tabular}{@{}llccccc@{}}",
    r"\toprule",
    r"Dim $d$ & Method & Full-Space MPC (\%) & Top-6 PCA MPC (\%) & Probe $R^2$ & Dist.\ $\rho_s$ & Eff.\ Rank \\",
    r"\midrule",
]
rows_spec = [
    (16, "logdet", "eq_tune", "lam20", "logdet_d16", r"Log-det ($\lambda=0.2$)"),
    (16, "csb", "eq_tune", "lam05_t05", "csb_d16", r"CSB ($\tau=0.05$)"),
    (64, "logdet", "dim_adapt", "adapt_d64", None, r"Log-det (adapt.)"),
    (64, "csb", "dim_adapt", "adapt_d64", None, r"CSB (adapt.)"),
    (64, "vicreg", "dim_adapt", "base_d64", None, r"VICReg"),
    (128, "logdet", "dim_adapt", "adapt_d128", "logdet_d128", r"Log-det (adapt.)"),
    (128, "csb", "dim_adapt", "adapt_d128", "csb_d128", r"CSB (adapt.)"),
    (128, "vicreg", "dim_adapt", "base_d128", "vicreg_d128", r"VICReg"),
    (256, "logdet", "dim_adapt", "adapt_d256", None, r"Log-det (adapt.)"),
    (256, "csb", "dim_adapt", "adapt_d256", None, r"CSB (adapt.)"),
    (256, "vicreg", "dim_adapt", "base_d256", None, r"VICReg"),
]
prev_d = None
for d, m, tag, cid, pca_key, lbl in rows_spec:
    if prev_d is not None and d != prev_d:
        lines2.append(r"\midrule")
    rs = groups[(tag, "reacher", m, cid, d)]
    if pca_key is not None:
        prs = pca_groups[pca_key]
        mpc = float(np.mean([r["full_space"]["success_rate"] * 100 for r in prs]))
        mpc_s = float(np.std([r["full_space"]["success_rate"] * 100 for r in prs]))
        pca_m = float(np.mean([r["pca"]["k6"]["success_rate"] * 100 for r in prs]))
        pca_s = float(np.std([r["pca"]["k6"]["success_rate"] * 100 for r in prs]))
        pca_cell = f"{pca_m:.1f} $\\pm$ {pca_s:.1f}"
        if pca_m > mpc + 10.0:
            pca_cell = r"\textbf{" + pca_cell + "}"
    else:
        mpc = float(np.mean([r["mpc_success_rate"] * 100 for r in rs]))
        mpc_s = float(np.std([r["mpc_success_rate"] * 100 for r in rs]))
        pca_cell = "--"
    r2 = float(np.mean([r["probe_r2"] for r in rs]))
    sp = float(np.mean([r["dist_spearman"] for r in rs]))
    er = float(np.mean([r["erank"] for r in rs]))
    d_cell = str(d) if d != prev_d else ""
    lines2.append(f"{d_cell} & {lbl} & {mpc:.1f} $\\pm$ {mpc_s:.1f} & {pca_cell} & {r2:.3f} & {sp:.3f} & {er:.1f} \\\\")
    prev_d = d
lines2 += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "results" / "tables" / "table_dim_pca.tex").write_text("\n".join(lines2) + "\n")

# 3. fig5_polish.pdf
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))

ax = axes[0]
methods = ["logdet", "csb", "vicreg", "sigreg"]
mlbls = ["Log-det", "CSB", "VICReg", "SIGReg"]
colors = ["#2b5c8f", "#d95f02", "#1b9e77", "#7570b3"]
x = np.arange(len(methods))
w = 0.34
for ei, (env_k, env_lbl, hatch) in enumerate([("tworoom", "TwoRoomMaze", ""), ("reacher", "Reacher-v5", "//")]):
    bests, los = [], []
    for m in methods:
        vals = [
            float(np.mean([r["mpc_success_rate"] * 100 for r in rs]))
            for (tag, env, meth, cid, d), rs in groups.items()
            if tag == "eq_tune" and env == env_k and meth == m
        ]
        bests.append(max(vals))
        los.append(min(vals))
    offs = x + (-w / 2 if ei == 0 else w / 2)
    ax.bar(
        offs, bests, width=w, color=colors, alpha=0.88 if ei == 0 else 0.45,
        edgecolor="black", linewidth=0.7, hatch=hatch, label=env_lbl,
    )
    for xi, b, lo in zip(offs, bests, los):
        ax.plot([xi, xi], [lo, b], color="#222222", lw=1.3)
        ax.plot([xi - 0.06, xi + 0.06], [lo, lo], color="#222222", lw=1.3)
ax.set_xticks(x)
ax.set_xticklabels(mlbls)
ax.set_ylabel("MPC Success Rate (%)")
ax.set_ylim(0, 112)
ax.set_title("(a) Equal-Budget Tuning (Best & 4-Config Range)")
ax.legend(frameon=False, loc="upper right", fontsize=8.5)
ax.grid(axis="y", alpha=0.25)

ax = axes[1]
cats = ["Log-det\n($d$=16, $\\lambda$=0.2)", "CSB\n($d$=16, $\\tau$=0.05)", "Log-det\n($d$=128)", "CSB\n($d$=128)", "VICReg\n($d$=128)"]
pkeys = ["logdet_d16", "csb_d16", "logdet_d128", "csb_d128", "vicreg_d128"]
full_v = [float(np.mean([r["full_space"]["success_rate"] * 100 for r in pca_groups[k]])) for k in pkeys]
pca_v = [float(np.mean([r["pca"]["k6"]["success_rate"] * 100 for r in pca_groups[k]])) for k in pkeys]
x2 = np.arange(len(cats))
ax.bar(x2 - 0.18, full_v, width=0.35, color="#b0c4de", edgecolor="black", lw=0.7, label="Full-Space CEM")
ax.bar(x2 + 0.18, pca_v, width=0.35, color="#d95f02", edgecolor="black", lw=0.7, label="Top-6 PCA CEM")
for xi, fv, pv in zip(x2, full_v, pca_v):
    ax.text(xi - 0.18, fv + 2, f"{fv:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax.text(xi + 0.18, pv + 2, f"{pv:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if pv > fv + 10 else "normal")
ax.set_xticks(x2)
ax.set_xticklabels(cats, fontsize=7.8)
ax.set_ylabel("Reacher MPC Success (%)")
ax.set_ylim(0, 102)
ax.set_title("(b) Matched PCA Planning (Zero-Action = 0%)")
ax.legend(frameon=False, loc="upper right", fontsize=8.2)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(ROOT / "figures" / "fig5_polish.pdf", bbox_inches="tight")
print("Regenerated ICWM1 tables and fig5_polish.pdf with corrected PCA results!")
