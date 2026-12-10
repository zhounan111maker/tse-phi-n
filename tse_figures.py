# -*- coding: utf-8 -*-
"""
TSE-Φ_N v0.2 — 出版级图表生成（v3，多种子统计版）
================================================================
Figure 1  动态自信涌现（单跑示例 k=0.8, β=0.6）
Figure 2  认识论相图（七联热图，mean ± s.d.，N=30 种子，含接口存活率面板 g）
Figure 3  假世界幻觉热图（金三角黑框标注，mean ± s.d.）

运行：python3 tse_figures.py
依赖：tse_v02_multiseed.csv（先跑 tse_multiseed.py）
================================================================
"""

import csv
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from tse_v02 import run_v02, SHOCKS
from tse_prototype import EPS_LO, DT

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
})

K_VALUES = [0.2, 0.8, 2.0]
BETA_VALUES = [0.1, 0.6, 1.2]
OUT = "."


def fig1_dynamics():
    s, hist, nz = run_v02(0.8, 0.6, outdir=OUT)
    t = np.arange(1, len(hist["phi"]) + 1) * DT
    fig, ax = plt.subplots(3, 1, figsize=(7.0, 6.6), sharex=True)

    ax[0].plot(t, hist["phi"], color="#1f77b4", lw=1.2)
    ax[0].set_ylabel(r"Integration $\Phi_N(t)$")

    ax[1].plot(t, hist["r"], color="#ff7f0e", lw=1.2)
    ax[1].set_ylabel(r"Synchrony $r(t)$")

    ax[2].fill_between(t, EPS_LO, hist["thr"], color="gray", alpha=0.35,
                       label="F2 undecidable band")
    ax[2].plot(t, hist["thr"], color="dimgray", lw=1.0,
               label=r"Endogenous threshold $\theta(t)$")
    ax[2].plot(t, hist["err"], color="#d62728", lw=0.5,
               label="Prediction error")
    nz_arr = np.array(nz)
    ax[2].scatter(t[nz_arr], np.array(hist["err"])[nz_arr], s=7,
                  color="purple", zorder=3, label="Sensory noise burst")
    for tick, kind in SHOCKS.items():
        c = "black" if kind == "far" else "darkorange"
        for a in ax:
            a.axvline(tick * DT, color=c, ls=":", alpha=0.45)
    ax[2].set_ylabel("Attribution layer")
    ax[2].set_xlabel("Time (s)")
    ax[2].legend(loc="upper right", ncol=2)
    fig.align_ylabels(ax)
    fig.tight_layout()
    p = os.path.join(OUT, "tse_fig1_dynamics.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def _load_scan():
    with open(os.path.join(OUT, "tse_v02_multiseed.csv"),
              encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def _grid(rows, metric, suffix="_mean"):
    return np.array([[r[metric + suffix] for r in rows if r["beta"] == b]
                     for b in BETA_VALUES])


def _heat(ax, rows, metric, title, box=False):
    M = _grid(rows, metric, "_mean")
    S = _grid(rows, metric, "_std")
    im = ax.imshow(M, origin="lower", cmap="viridis", aspect="auto",
                   extent=(-0.5, 2.5, -0.5, 2.5))
    for i in range(3):
        for j in range(3):
            ax.text(j, i + 0.10, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="w", fontsize=9.5, fontweight="bold")
            ax.text(j, i - 0.18, f"±{S[i, j]:.2f}", ha="center", va="center",
                    color="w", fontsize=7)
    if box:  # 金三角：k ∈ {0.8, 2.0}（列 1–2），β = 0.6（行 1）
        ax.add_patch(Rectangle((0.5, 0.5), 2, 1, fill=False,
                               edgecolor="black", lw=2.5))
    ax.set_xticks(range(3)); ax.set_xticklabels(K_VALUES)
    ax.set_yticks(range(3)); ax.set_yticklabels(BETA_VALUES)
    ax.set_xlabel(r"Coupling strength $k$")
    ax.set_ylabel(r"Broadcast gain $\beta$")
    ax.set_title(title)
    return im


def fig2_phase(rows):
    metrics = [("r_sync", r"(a) Synchrony $r$"),
               ("mean_Phi_N", r"(b) Integration $\Phi_N$"),
               ("mean_thr", r"(c) Endogenous F2 threshold $\bar{\theta}$"),
               ("F2_ratio", "(d) F2 undecidable rate"),
               ("acc_normal", "(e) Attribution accuracy"),
               ("false_world_rate", "(f) False-world hallucination"),
               ("interface_alive_ratio", "(g) Interface survival rate")]
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.0))
    for ax, (m, title) in zip(axes.ravel(), metrics):
        im = _heat(ax, rows, m, title, box=(m == "false_world_rate"))
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Epistemic phase diagram of the TSE-$\\Phi_N$ network "
                 "(mean ± s.d., $N$ = 30 seeds)", y=0.995)
    fig.tight_layout()
    p = os.path.join(OUT, "tse_fig2_phase.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def fig3_hallucination(rows):
    M = _grid(rows, "false_world_rate", "_mean")
    S = _grid(rows, "false_world_rate", "_std")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(M, origin="lower", cmap="viridis", aspect="auto",
                   extent=(-0.5, 2.5, -0.5, 2.5))
    for i in range(3):
        for j in range(3):
            ax.text(j, i + 0.10, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="w", fontsize=10, fontweight="bold")
            ax.text(j, i - 0.18, f"±{S[i, j]:.2f}", ha="center", va="center",
                    color="w", fontsize=7.5)
    ax.add_patch(Rectangle((0.5, 0.5), 2, 1, fill=False,
                           edgecolor="black", lw=2.5))
    ax.set_xticks(range(3)); ax.set_xticklabels(K_VALUES)
    ax.set_yticks(range(3)); ax.set_yticklabels(BETA_VALUES)
    ax.set_xlabel(r"Coupling strength $k$")
    ax.set_ylabel(r"Broadcast gain $\beta$")
    ax.set_title("False-world hallucination rate")
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("Hallucination rate")
    ax.annotate("golden triangle\n(acc $\\geq$ 0.999, halluc. $\\leq$ 3.3%)",
                xy=(1.0, 0.55), xytext=(1.0, -0.32), fontsize=8,
                ha="center", color="white",
                arrowprops=dict(arrowstyle="->", lw=1.0, color="white"))
    fig.tight_layout()
    p = os.path.join(OUT, "tse_fig3_hallucination.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


if __name__ == "__main__":
    rows = _load_scan()
    for p in (fig1_dynamics(), fig2_phase(rows), fig3_hallucination(rows)):
        print("saved ->", p)
