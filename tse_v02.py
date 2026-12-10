# -*- coding: utf-8 -*-
"""
TSE-Φ_N v0.2 — 内生 F2 边界 + 广播归一化 + 对抗冲击
================================================================
相对 v0.1 的三处手术：
  1. F2 内生：不可判定带上界 thr 被同步度 r 与整合度 Φ 实时调制
     thr = clip(0.30 + 0.15·(1−r) − 0.25·tanh(Φ), 0.12, 0.55)
     → 低同步 = 不自信（灰区扩张）；高整合 = 自大（灰区坍缩）
  2. 广播归一化：broadcast = tanh(Φ)，堵死 β≥1 的兴奋性毒性
  3. 对抗冲击三类：
     far   —— 远距离瞬移（应被判为外生）
     near  —— 1–2 格近距瞬移（应被灰区诚实捕获）
     noise —— 感觉噪声爆发 σ=0.1（"什么都没发生"；高 β 系统会
              把噪声幻觉成外力 → false_world，acc 被打下 1.0）

运行：
  python3 tse_v02.py              # 单跑 k=0.8 β=0.6，出账本 + 动态边界图
  python3 tse_v02.py --scan       # 9 组 k-β 扫描，出相图 + CSV
================================================================
"""

import argparse
import csv
import itertools
import json
import os

import numpy as np

from tse_prototype import (InterfaceLayer, Ledger, GRID, N,
                           EPS_LO, ACTIONS, DT)

# ---------------- v0.2 超参数 ----------------
BASE_THR, GAMMA, DELTA = 0.30, 0.15, 0.25   # 内生阈值：基线 / r 调制 / Φ 调制
THR_MIN, THR_MAX = 0.12, 0.55
SHOCKS = {150: "far", 250: "near", 350: "far",
          450: "near", 500: "near", 550: "far"}
NOISE_P, NOISE_SIGMA = 0.05, 0.10           # 感觉噪声爆发概率与强度
K_VALUES = [0.2, 0.8, 2.0]
BETA_VALUES = [0.1, 0.6, 1.2]
STEPS = 600


class GridWorldV2:
    """在 v0.1 基础上新增近距瞬移冲击。"""

    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.agent = np.array([GRID // 2, GRID // 2])
        self.stim = self.rng.integers(0, GRID, 2)

    def policy(self):
        if self.rng.random() < 0.2:
            return int(self.rng.integers(0, 4))
        d = self.stim - self.agent
        if abs(d[0]) > abs(d[1]):
            return 3 if d[0] > 0 else 2
        return 1 if d[1] > 0 else 0

    def step(self, action, shock=None):
        self.agent = np.clip(self.agent + ACTIONS[action], 0, GRID - 1)
        if shock == "far":
            while True:
                cand = self.rng.integers(0, GRID, 2)
                if np.linalg.norm(cand - self.stim) > GRID / 2:
                    break
            self.stim = cand
        elif shock == "near":                                # 对抗：1–2 格瞬移
            cand = np.clip(self.stim + self.rng.integers(-2, 3, 2), 0, GRID - 1)
            if not np.array_equal(cand, self.stim):
                self.stim = cand
        elif self.rng.random() < 0.05:
            self.stim = np.clip(self.stim + ACTIONS[int(self.rng.integers(0, 4))],
                                0, GRID - 1)
        return (self.stim - self.agent) / (GRID - 1)


class SetLayerV2:
    """集合层 v2：归一化广播 + 内生 F2 阈值 + 分事件类型计分。"""

    def __init__(self):
        self.broadcast = 0.0
        self.prev_obs = None
        self.r = 0.0
        self.hist = {"phi": [], "r": [], "err": [], "f2": [], "thr": []}
        self.decided = 0
        self.correct = 0
        self.shock_stats = {"far": [0, 0], "near": [0, 0]}   # [总数, 正确处理]
        self.noise_total = 0
        self.noise_false_world = 0                           # 把噪声幻觉成外力

    def aggregate(self, layer):
        phi = float(np.mean(np.abs(layer.x)))
        self.r = float(np.abs(np.mean(np.exp(1j * layer.phase))))
        self.broadcast = float(np.tanh(phi))                 # 手术二
        return phi, self.r

    def feedback(self, obs, action, shock, noise):
        pred = (self.prev_obs - ACTIONS[action] / (GRID - 1)
                if self.prev_obs is not None else obs)
        err = float(np.linalg.norm(obs - pred))
        thr = float(np.clip(BASE_THR + GAMMA * (1 - self.r)
                            - DELTA * self.broadcast,        # 手术一
                            THR_MIN, THR_MAX))
        f2 = EPS_LO < err < thr
        if shock is not None:
            self.shock_stats[shock][0] += 1
            if shock == "far" and err > thr:                 # 识别为外生
                self.shock_stats["far"][1] += 1
            elif shock == "near" and f2:                     # 灰区诚实捕获
                self.shock_stats["near"][1] += 1
        elif noise:
            self.noise_total += 1
            if err > thr:                                    # 幻觉性外因归因
                self.noise_false_world += 1
        elif not f2:
            self.decided += 1
            if err <= EPS_LO:
                self.correct += 1
        self.prev_obs = obs.copy()
        return err, f2, thr


def run_v02(k, beta, steps=STEPS, n=N, seed=42, outdir=".", write_ledger=False):
    layer = InterfaceLayer(n=n, seed=seed)
    env = GridWorldV2(seed=seed + 1)
    ag = SetLayerV2()
    ledger = None
    if write_ledger:
        ledger = Ledger(os.path.join(outdir, "tse_ledger_v02.jsonl"))
        ledger.commit(0, "genesis", {"version": "0.2", "k": k, "beta": beta,
                                     "thr_rule": "0.30+0.15(1-r)-0.25*tanh(Phi)"})

    act = np.zeros(n)
    noise_flags = []
    for t in range(1, steps + 1):
        shock = SHOCKS.get(t)
        action = env.policy()
        obs = env.step(action, shock=shock)
        noise = shock is None and env.rng.random() < NOISE_P
        if noise:                                            # 对抗：感觉噪声爆发
            obs = obs + env.rng.normal(0, NOISE_SIGMA, 2)
        drive = layer.encode(obs)                            # ① 观测
        layer.step(drive, ag.broadcast, k, beta)             # I 接口动力学
        phi, r = ag.aggregate(layer)                         # ② 聚合 → ③ 广播
        err, f2, thr = ag.feedback(obs, action, shock, noise)  # ④ 反馈
        act += np.abs(layer.x)
        noise_flags.append(noise)
        for key, val in zip(("phi", "r", "err", "f2", "thr"),
                            (phi, r, err, f2, thr)):
            ag.hist[key].append(val)
        if ledger and (t % 10 == 0 or f2 or shock or noise):
            ledger.commit(t, shock or ("noise" if noise else "tick"),
                          {"phi": round(phi, 4), "r": round(r, 4),
                           "err": round(err, 4), "thr": round(thr, 4),
                           "f2": bool(f2)})

    phi_a = np.array(ag.hist["phi"]); r_a = np.array(ag.hist["r"])
    f2_a = np.array(ag.hist["f2"], dtype=float)
    thr_a = np.array(ag.hist["thr"])
    late = slice(steps // 2, steps)
    rate = lambda a, b: round(a / b, 4) if b else None
    summary = {
        "k": k, "beta": beta,
        "mean_Phi_N": round(float(phi_a[late].mean()), 4),
        "std_Phi_N": round(float(phi_a[late].std()), 4),
        "r_sync": round(float(r_a[late].mean()), 4),
        "std_r": round(float(r_a[late].std()), 4),
        "F2_ratio": round(float(f2_a.mean()), 4),
        "mean_thr": round(float(thr_a.mean()), 4),
        "acc_normal": rate(ag.correct, ag.decided),
        "far_detect_rate": rate(*reversed(ag.shock_stats["far"])),
        "near_capture_rate": rate(*reversed(ag.shock_stats["near"])),
        "false_world_rate": rate(ag.noise_false_world, ag.noise_total),
        "interface_alive_ratio": round(float(np.mean(act / steps > 0.01)), 4),
        "SE_index": round(float((phi_a[late] * r_a[late]).mean()), 4),
    }
    if ledger:
        ledger.commit(steps, "seal", summary)
        ledger.close()
    return summary, ag.hist, noise_flags


def plot_run(hist, noise_flags, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(1, len(hist["phi"]) + 1) * DT
    fig, ax = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    ax[0].plot(t, hist["phi"], color="tab:blue")
    ax[0].set_ylabel("Phi_N (integration)")
    ax[1].plot(t, hist["r"], color="tab:orange")
    ax[1].set_ylabel("synchrony r")
    # 动态 F2 边界：灰区随 r 与 Φ 呼吸
    ax[2].fill_between(t, EPS_LO, hist["thr"], color="gray", alpha=0.35,
                       label="F2 band (breathing)")
    ax[2].plot(t, hist["thr"], color="dimgray", lw=1.0, label="thr(t)")
    ax[2].plot(t, hist["err"], color="tab:red", lw=0.6, label="prediction error")
    for s, kind in SHOCKS.items():
        c = "k" if kind == "far" else "darkorange"
        for a in ax:
            a.axvline(s * DT, color=c, ls=":", alpha=0.5)
    nz = np.array(noise_flags)
    ax[2].scatter(t[nz], np.array(hist["err"])[nz], s=8, color="purple",
                  zorder=3, label="noise burst")
    ax[2].set_ylabel("attribution layer")
    ax[2].set_xlabel("time (s)")
    ax[2].legend(loc="upper right", fontsize=8)
    fig.suptitle("TSE-Phi_N v0.2 — endogenous F2 boundary + normalized broadcast")
    fig.tight_layout()
    path = os.path.join(outdir, "tse_v02_run.png")
    fig.savefig(path, dpi=130)
    return path


def plot_phase(results, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("r_sync", "synchrony r"),
               ("mean_Phi_N", "Phi_N"),
               ("mean_thr", "F2 threshold (endogenous)"),
               ("F2_ratio", "F2 undecidable rate"),
               ("acc_normal", "attribution accuracy"),
               ("false_world_rate", "false-world hallucination")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    for ax, (m, title) in zip(axes.ravel(), metrics):
        M = np.array([[row[m] if row[m] is not None else np.nan
                       for row in results if row["beta"] == b]
                      for b in BETA_VALUES])
        im = ax.imshow(M, origin="lower", cmap="viridis", aspect="auto")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="w", fontsize=10, fontweight="bold")
        ax.set_xticks(range(3)); ax.set_xticklabels(K_VALUES)
        ax.set_yticks(range(3)); ax.set_yticklabels(BETA_VALUES)
        ax.set_xlabel("k"); ax.set_ylabel("beta")
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("TSE-Phi_N v0.2 phase diagram — endogenous F2 now coupled "
                 "to dynamics", fontsize=13)
    fig.tight_layout()
    path = os.path.join(outdir, "tse_v02_phase_diagram.png")
    fig.savefig(path, dpi=130)
    return path


def main():
    ap = argparse.ArgumentParser(description="TSE-Phi_N v0.2")
    ap.add_argument("--scan", action="store_true", help="跑 9 组 k-β 扫描")
    ap.add_argument("--k", type=float, default=0.8)
    ap.add_argument("--beta", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    if not a.scan:
        s, hist, nz = run_v02(a.k, a.beta, a.steps, outdir=a.out,
                              write_ledger=True)
        plot_run(hist, nz, a.out)
        print(json.dumps(s, indent=2, ensure_ascii=False))
        return

    results = []
    print(f"{'k':<5}{'beta':<6}{'r':<7}{'Phi':<7}{'thr':<7}{'F2':<7}"
          f"{'acc':<7}{'falseW':<8}{'alive':<7}{'SE':<7}")
    for k, beta in itertools.product(K_VALUES, BETA_VALUES):
        row, _, _ = run_v02(k, beta, a.steps, outdir=a.out)
        results.append(row)
        print(f"{k:<5}{beta:<6}{row['r_sync']:<7}{row['mean_Phi_N']:<7}"
              f"{row['mean_thr']:<7}{row['F2_ratio']:<7}{row['acc_normal']:<7}"
              f"{row['false_world_rate']!s:<8}{row['interface_alive_ratio']:<7}"
              f"{row['SE_index']:<7}")
    csv_path = os.path.join(a.out, "tse_v02_scan_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    plot_phase(results, a.out)
    print("\nsaved ->", csv_path)


if __name__ == "__main__":
    main()
