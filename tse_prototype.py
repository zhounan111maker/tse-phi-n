# -*- coding: utf-8 -*-
"""
TSE-Φ_N 最小原型 v0.1
================================================================
热力学自我体验模型（TSE）集合层仿真

架构：N=1000 个 I 接口（τ=400ms 漏积分器）
协议：观测 → 聚合 → 广播 → 反馈（闭环）
环境：10×10 网格世界，刺激源随机漂移 + 定时外生冲击
账本：追加式哈希链 JSONL（tse_ledger.jsonl）
指标：Φ_N 整合度 / 同步序参量 r / F2 不可判定率 / 自我归因准确度

运行：  python3 tse_prototype.py
扫描：  python3 tse_prototype.py --k 1.5 --beta 0.9   # Observer 敏感度扫描
依赖：  numpy（必需）、matplotlib（可选，画图用）
================================================================
"""

import argparse
import hashlib
import json
import os

import numpy as np

# ---------------- 超参数 ----------------
TAU          = 0.4              # s，漏积分时间常数（400ms）
DT           = 0.02             # s，仿真步长（20ms）
N            = 1000             # I 接口数量
GRID         = 10               # 网格边长
BETA         = 0.6              # 全局广播反馈增益
K_COUPLING   = 0.8              # 接口间相位耦合强度（k 值）
OMEGA        = 2 * np.pi * 8.0  # 本征角频率（8 Hz）
THETA_FIRE   = 0.9              # 点火阈值
EPS_LO       = 0.08             # F2 下界：小于此误差 → 判定"自我导致"
EPS_HI       = 0.40             # F2 上界：大于此误差 → 判定"外生冲击"
SHOCK_TICKS  = {150, 300, 450}  # 外生冲击时刻
ACTIONS      = {0: np.array([0, -1]), 1: np.array([0, 1]),
                2: np.array([-1, 0]), 3: np.array([1, 0])}


class Ledger:
    """追加式哈希链账本：任何历史记录被篡改，链条即刻断裂。"""

    def __init__(self, path):
        self.path = path
        self.prev = "GENESIS"
        self._f = open(path, "w", encoding="utf-8")

    def commit(self, tick, event, payload):
        rec = {"tick": int(tick), "event": event,
               "payload": payload, "prev": self.prev}
        body = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        rec["hash"] = hashlib.sha256(body.encode()).hexdigest()[:16]
        self.prev = rec["hash"]
        self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def close(self):
        self._f.close()


class InterfaceLayer:
    """N 个 I 接口：τ=400ms 漏积分 + 相位耦合动力学。"""

    def __init__(self, n=N, seed=7):
        rng = np.random.default_rng(seed)
        self.n = n
        self.gain = rng.uniform(0.6, 1.4, n)          # 接口异质性
        self.pref = rng.uniform(-1.0, 1.0, (n, 2))    # 自我中心感受野
        self.x = np.zeros(n)                          # 膜电位 analog
        self.phase = rng.uniform(0, 2 * np.pi, n)     # 相位

    def encode(self, obs):
        """观测：对自我中心相对位置的高斯调谐编码。"""
        d = np.linalg.norm(self.pref - obs[None, :], axis=1)
        return np.exp(-0.5 * (d / 0.2) ** 2)

    def step(self, drive, broadcast, k, beta):
        u = self.gain * drive + beta * broadcast
        self.x += DT * (-self.x + u) / TAU                        # 漏积分
        mean_phase = np.angle(np.mean(np.exp(1j * self.phase)))
        self.phase += DT * (OMEGA + k * np.sin(mean_phase - self.phase))
        fired = self.x > THETA_FIRE
        self.x[fired] *= 0.3                                      # 软复位
        return int(fired.sum())


class GridWorld:
    """玩具环境：agent 追逐漂移的刺激源，偶尔遭受外生冲击。"""

    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.agent = np.array([GRID // 2, GRID // 2])
        self.stim = self.rng.integers(0, GRID, 2)

    def policy(self):
        """贪心追刺激 + 20% 随机探索。"""
        if self.rng.random() < 0.2:
            return int(self.rng.integers(0, 4))
        d = self.stim - self.agent
        if abs(d[0]) > abs(d[1]):
            return 3 if d[0] > 0 else 2
        return 1 if d[1] > 0 else 0

    def step(self, action, shock=False):
        self.agent = np.clip(self.agent + ACTIONS[action], 0, GRID - 1)
        if shock:  # 外生冲击：刺激源远距离瞬移（不可由自身动作解释）
            while True:
                cand = self.rng.integers(0, GRID, 2)
                if np.linalg.norm(cand - self.stim) > GRID / 2:
                    break
            self.stim = cand
        elif self.rng.random() < 0.05:  # 自然漂移（制造 F2 区间的模糊误差）
            self.stim = np.clip(self.stim + ACTIONS[int(self.rng.integers(0, 4))],
                                0, GRID - 1)
        return (self.stim - self.agent) / (GRID - 1)  # 自我中心观测


class SetLayer:
    """集合层：观测 → 聚合 → 广播 → 反馈，内含 F2 不可判定边界。"""

    def __init__(self):
        self.broadcast = 0.0
        self.prev_obs = None
        self.hist = {"phi": [], "r": [], "err": [], "f2": [], "fires": []}
        self.correct = 0
        self.decided = 0

    def aggregate(self, layer):
        """聚合 + 广播：Φ_N 为全局整合活动，r 为同步序参量。"""
        phi = float(np.mean(np.abs(layer.x)))
        r = float(np.abs(np.mean(np.exp(1j * layer.phase))))
        self.broadcast = phi
        return phi, r

    def feedback(self, obs, action, shocked):
        """反馈：一阶前向模型做自我归因，中段误差落入 F2 不可判定区。"""
        pred = self.prev_obs - ACTIONS[action] / (GRID - 1) if self.prev_obs is not None else obs
        err = float(np.linalg.norm(obs - pred))
        f2 = EPS_LO < err < EPS_HI
        if not f2:
            self.decided += 1
            verdict_self = err <= EPS_LO
            if verdict_self != shocked:
                self.correct += 1
        self.prev_obs = obs.copy()
        return err, f2


def run(steps=600, n=N, seed=42, k=K_COUPLING, beta=BETA, outdir="."):
    layer = InterfaceLayer(n=n, seed=seed)
    env = GridWorld(seed=seed + 1)
    ag = SetLayer()
    ledger = Ledger(os.path.join(outdir, "tse_ledger.jsonl"))
    ledger.commit(0, "genesis", {"n": n, "tau_ms": TAU * 1000, "k": k, "beta": beta})

    for t in range(1, steps + 1):
        shocked = t in SHOCK_TICKS
        action = env.policy()
        obs = env.step(action, shock=shocked)              # 环境推进
        drive = layer.encode(obs)                          # ① 观测
        fires = layer.step(drive, ag.broadcast, k, beta)   # I 接口动力学
        phi, r = ag.aggregate(layer)                       # ② 聚合 → ③ 广播
        err, f2 = ag.feedback(obs, action, shocked)        # ④ 反馈 + F2 判定

        for key, val in zip(("phi", "r", "err", "f2", "fires"),
                            (phi, r, err, f2, fires)):
            ag.hist[key].append(val)
        if t % 10 == 0 or f2 or shocked:
            ledger.commit(t, "shock" if shocked else "tick",
                          {"phi": round(phi, 4), "r": round(r, 4),
                           "err": round(err, 4), "f2": bool(f2), "fires": fires})

    phi_arr = np.array(ag.hist["phi"])
    r_arr = np.array(ag.hist["r"])
    summary = {
        "mean_Phi_N": round(float(phi_arr.mean()), 4),
        "mean_synchrony_r": round(float(r_arr.mean()), 4),
        "F2_undecidable_rate": round(float(np.mean(ag.hist["f2"])), 4),
        "self_attribution_accuracy": round(ag.correct / max(1, ag.decided), 4),
        "self_experience_index": round(float(np.mean(phi_arr * r_arr)), 4),
    }
    ledger.commit(steps, "seal", summary)
    ledger.close()
    png = plot(ag.hist, outdir)
    return summary, png


def plot(hist, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] matplotlib not found, skip plotting (pip install matplotlib)")
        return None
    t = np.arange(1, len(hist["phi"]) + 1) * DT
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(t, hist["phi"], color="tab:blue")
    ax[0].set_ylabel("Phi_N (integration)")
    ax[1].plot(t, hist["r"], color="tab:orange")
    ax[1].set_ylabel("synchrony r")
    ax[2].plot(t, hist["err"], color="tab:red", lw=0.8)
    ax[2].axhspan(EPS_LO, EPS_HI, color="gray", alpha=0.3, label="F2 undecidable band")
    for s in SHOCK_TICKS:
        for a in ax:
            a.axvline(s * DT, color="k", ls=":", alpha=0.4)
    ax[2].set_ylabel("prediction error")
    ax[2].set_xlabel("time (s)")
    ax[2].legend(loc="upper right")
    fig.suptitle("TSE-Phi_N minimal prototype: observe-aggregate-broadcast-feedback")
    fig.tight_layout()
    path = os.path.join(outdir, "tse_phi_run.png")
    fig.savefig(path, dpi=130)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TSE-Phi_N minimal prototype")
    ap.add_argument("--steps", type=int, default=600, help="仿真步数（20ms/步）")
    ap.add_argument("--n", type=int, default=N, help="I 接口数量")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=float, default=K_COUPLING, help="相位耦合强度（k 值校准）")
    ap.add_argument("--beta", type=float, default=BETA, help="全局广播反馈增益")
    ap.add_argument("--out", default=".", help="账本与图表输出目录")
    a = ap.parse_args()
    s, _ = run(a.steps, a.n, a.seed, a.k, a.beta, a.out)
    print(json.dumps(s, indent=2, ensure_ascii=False))
