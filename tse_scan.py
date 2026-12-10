# -*- coding: utf-8 -*-
"""
TSE-Φ_N v0.1.1 — k-β 参数扫描（Observer 敏感度实验）
================================================================
扫描 k ∈ {0.2, 0.8, 2.0} × β ∈ {0.1, 0.6, 1.2}，共 9 组
稳态统计取后半段（6s–12s），同时保留完整时序。

输出：
  tse_scan_results.csv    9 组指标（均值 ± 方差、存活率、归因准确度）
  tse_phase_diagram.png   相图（Φ_N / r / F2 / SE 四联热图）
  tse_sync_dynamics.png   9 组同步动力学时序（r-t 曲线）
  tse_scan_histories.npz  全部时序原始数据（供后续画图/写论文）

运行：python3 tse_scan.py
================================================================
"""

import csv
import itertools
import os

import numpy as np

from tse_prototype import InterfaceLayer, GridWorld, SetLayer, SHOCK_TICKS, DT

K_VALUES = [0.2, 0.8, 2.0]
BETA_VALUES = [0.1, 0.6, 1.2]
STEPS = 600


def run_variant(k, beta, steps=STEPS, n=1000, seed=42):
    """与 v0.1 相同的协议，但额外记录方差与接口存活率，不写账本。"""
    layer = InterfaceLayer(n=n, seed=seed)
    env = GridWorld(seed=seed + 1)
    ag = SetLayer()
    act = np.zeros(n)  # 各接口累计活动量（存活率统计用）
    for t in range(1, steps + 1):
        shocked = t in SHOCK_TICKS
        action = env.policy()
        obs = env.step(action, shock=shocked)
        drive = layer.encode(obs)                        # ① 观测
        layer.step(drive, ag.broadcast, k, beta)         # I 接口动力学
        phi, r = ag.aggregate(layer)                     # ② 聚合 → ③ 广播
        err, f2 = ag.feedback(obs, action, shocked)      # ④ 反馈 + F2 判定
        act += np.abs(layer.x)
        for key, val in zip(("phi", "r", "err", "f2"), (phi, r, err, f2)):
            ag.hist[key].append(val)

    phi = np.array(ag.hist["phi"])
    r = np.array(ag.hist["r"])
    f2 = np.array(ag.hist["f2"], dtype=float)
    late = slice(steps // 2, steps)                      # 稳态区间
    return {
        "k": k, "beta": beta,
        "mean_Phi_N": round(float(phi[late].mean()), 4),
        "std_Phi_N": round(float(phi[late].std()), 4),
        "r_sync": round(float(r[late].mean()), 4),
        "std_r": round(float(r[late].std()), 4),
        "F2_ratio": round(float(f2.mean()), 4),
        "accuracy": round(ag.correct / max(1, ag.decided), 4),
        "interface_alive_ratio": round(float(np.mean(act / steps > 0.01)), 4),
        "SE_index": round(float((phi[late] * r[late]).mean()), 4),
    }, ag.hist


def plot_phase(results, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("mean_Phi_N", "Phi_N (steady state)"),
               ("r_sync", "synchrony r (steady state)"),
               ("F2_ratio", "F2 undecidable rate"),
               ("SE_index", "self-experience index")]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
    for ax, (m, title) in zip(axes, metrics):
        M = np.array([[row[m] for row in results if row["beta"] == b]
                      for b in BETA_VALUES])  # 行=β升序，列=k升序
        im = ax.imshow(M, origin="lower", cmap="viridis", aspect="auto")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="w", fontsize=10, fontweight="bold")
        ax.set_xticks(range(3)); ax.set_xticklabels(K_VALUES)
        ax.set_yticks(range(3)); ax.set_yticklabels(BETA_VALUES)
        ax.set_xlabel("k (coupling)"); ax.set_ylabel("beta (broadcast gain)")
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("TSE-Phi_N phase diagram — 9-point k-beta scan", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "tse_phase_diagram.png"), dpi=130)


def plot_dynamics(histories, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True, sharey=True)
    t = np.arange(1, STEPS + 1) * DT
    for i, b in enumerate(BETA_VALUES):
        for j, k in enumerate(K_VALUES):
            ax = axes[i][j]
            ax.plot(t, histories[(k, b)], lw=0.8, color="tab:orange")
            for s in SHOCK_TICKS:
                ax.axvline(s * DT, color="k", ls=":", alpha=0.3)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"k={k}, beta={b}", fontsize=10)
            if i == 2:
                ax.set_xlabel("time (s)")
            if j == 0:
                ax.set_ylabel("r")
    fig.suptitle("Synchronization dynamics r(t) across the k-beta grid", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "tse_sync_dynamics.png"), dpi=130)


def main(outdir="."):
    results, histories = [], {}
    print(f"{'k':<5}{'beta':<6}{'r_sync':<9}{'Phi_N':<9}{'F2':<8}"
          f"{'acc':<7}{'alive':<7}{'SE':<7}")
    for k, beta in itertools.product(K_VALUES, BETA_VALUES):
        row, hist = run_variant(k, beta)
        results.append(row)
        histories[(k, beta)] = np.array(hist["r"])
        print(f"{k:<5}{beta:<6}{row['r_sync']:<9}{row['mean_Phi_N']:<9}"
              f"{row['F2_ratio']:<8}{row['accuracy']:<7}"
              f"{row['interface_alive_ratio']:<7}{row['SE_index']:<7}")

    csv_path = os.path.join(outdir, "tse_scan_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    np.savez(os.path.join(outdir, "tse_scan_histories.npz"),
             **{f"k{k}_b{b}": v for (k, b), v in histories.items()})
    plot_phase(results, outdir)
    plot_dynamics(histories, outdir)
    print("\nsaved ->", csv_path)


if __name__ == "__main__":
    main()
