# -*- coding: utf-8 -*-
"""
TSE-Φ_N v0.2 — 多种子统计稳健性实验（P1-3 整改）
================================================================
9 组 (k, β) × 30 个独立随机种子 = 270 次仿真
输出 tse_v02_multiseed.csv：每个指标 mean ± std

运行：python3 tse_multiseed.py
================================================================
"""

import csv
import itertools
import os

import numpy as np

from tse_v02 import run_v02, K_VALUES, BETA_VALUES, STEPS

SEEDS = list(range(30))
METRICS = ["r_sync", "mean_Phi_N", "mean_thr", "F2_ratio", "acc_normal",
           "far_detect_rate", "near_capture_rate", "false_world_rate",
           "interface_alive_ratio", "SE_index"]


def main(outdir="."):
    rows_out = []
    for k, beta in itertools.product(K_VALUES, BETA_VALUES):
        acc = {m: [] for m in METRICS}
        for s in SEEDS:
            row, _, _ = run_v02(k, beta, steps=STEPS, seed=1000 + s)
            for m in METRICS:
                if row[m] is not None:
                    acc[m].append(row[m])
        out = {"k": k, "beta": beta}
        for m in METRICS:
            v = np.asarray(acc[m], dtype=float)
            out[m + "_mean"] = round(float(v.mean()), 4)
            out[m + "_std"] = round(float(v.std()), 4)
        rows_out.append(out)
        print(f"k={k:<4} beta={beta:<4} "
          f"r={out['r_sync_mean']:.3f}±{out['r_sync_std']:.3f} "
          f"F2={out['F2_ratio_mean']:.3f}±{out['F2_ratio_std']:.3f} "
          f"acc={out['acc_normal_mean']:.3f}±{out['acc_normal_std']:.3f} "
          f"falseW={out['false_world_rate_mean']:.3f}±{out['false_world_rate_std']:.3f} "
          f"alive={out['interface_alive_ratio_mean']:.3f}")

    path = os.path.join(outdir, "tse_v02_multiseed.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print("saved ->", path)


if __name__ == "__main__":
    main()
