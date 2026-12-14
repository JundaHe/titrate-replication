"""主指标：预测新 agent 的全题库通过率（分数误差，与其他 agent 无关）。

  ours      score_pred_nocap/<tag>.json 的 mix 估计（已做题用实测，未做题用预测概率）
  Random    score_baselines.json（Fluid 官方 random_accuracy，随机子集原始通过率）
  PTA-IRT   score_baselines.json（官方包 pred_full）
指标：平均绝对误差（×100 = 百分点；乘以题数 N 即"平均差几道题"），30 次划分；与我们逐划分配对的 95% 自助区间。
输出 results/score_compare.json（供论文表格）并打印。
"""
from budgetcert.paths import RESULTS
import json
import numpy as np
from pathlib import Path

NR = RESULTS
TAGS = [("indep_verified", "SWE-bench Verified"), ("indep_lite", "SWE-bench Lite"), ("hal:corebench_hard", "CORE-bench Hard"),
        ("hal:taubench_airline", "τ-bench airline"), ("tb2", "Terminal-Bench 2.0")]


def per_split_mae(rows):
    return np.array([np.mean(np.abs(np.array(r["pred"]) - np.array(r["truth"]))) if r else np.nan for r in rows])


def main():
    SB = json.loads((NR / "score_baselines.json").read_text())
    out = {}
    for tag, label in TAGS:
        f = NR / f"score_pred_v12/{tag.replace(':', '')}.json"
        if not f.exists():
            continue
        O = json.loads(f.read_text()); N = O["N"]
        rec = {"N": N, "cells": {}}
        for K in O["Ks"]:
            ours = np.array([np.mean(np.abs(np.array(r["K"][str(K)]["mix"]) - np.array(r["truth"]))) for r in O["rows"]])
            cell = {"K": K, "Ours": {"mae": float(ours.mean())}}
            for m, key in (("Random", "random"), ("PTA-IRT", "pta")):
                v = per_split_mae(SB[tag][key][str(K)])
                if np.isnan(v).all():
                    continue
                d = ours - v; d = d[np.isfinite(d)]
                g = np.random.default_rng(0); bs = [g.choice(d, len(d)).mean() for _ in range(4000)]
                cell[m] = {"mae": float(np.nanmean(v)), "diff": float(d.mean()),
                           "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
            rec["cells"][str(K)] = cell
        out[label] = rec
        print(f"\n{label}（N={N}）")
        for K, c in rec["cells"].items():
            s = f"  {K:>4} 题: 我们 {100*c['Ours']['mae']:.2f}（≈{c['Ours']['mae']*N:.1f} 题）"
            for m in ("Random", "PTA-IRT"):
                if m in c:
                    x = c[m]; s += f" | {m} {100*x['mae']:.2f}，差 {100*x['diff']:+.2f} [{100*x['lo']:+.2f},{100*x['hi']:+.2f}]"
            print(s)
    (NR / "score_compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
