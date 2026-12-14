"""汇总失配检测（E2）的全部设定，供论文表格使用：TB 2.0 主设定、TB 2.1 跨版本、TB 2.1 版本内、TB 3.0、TB 4.0。
输出 results/gate_summary.json：每个设定每个预算的 uniform / ours / gated 的分数 MAE 与配对区间（gated − uniform、gated − ours）。
"""
from budgetcert.paths import RESULTS
import json, glob
import numpy as np
from pathlib import Path

R = RESULTS
SET = [("dyn_gated", "TB 2.0, same release"), ("dyn_tb21_gated", "TB 2.1, items from TB 2.0"),
       ("dyn_tb21_within_gated", "TB 2.1, same release"), ("dyn_tb3_within_gated", "TB 3.0, same release"),
       ("dyn_tb4_within_gated", "TB 4.0, same release")]


def ci(d):
    g = np.random.default_rng(0)
    bs = [d[g.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    out = {}
    for d, label in SET:
        rows = []
        for f in glob.glob(str(R / d / "*.json")):
            rows += json.loads(Path(f).read_text())
        if not rows:
            continue
        Cs = sorted(rows[0]["arms"]["uniform"], key=int)
        rec = {"n": len(rows), "budgets": [int(c) for c in Cs], "cells": {}}
        for C in Cs:
            u = np.array([r["arms"]["uniform"][C]["mae"] for r in rows])
            o = np.array([r["arms"]["ours"][C]["mae"] for r in rows])
            g = np.array([r["arms"]["gated"][C]["mae"] for r in rows])
            rec["cells"][C] = dict(uniform=float(u.mean()), ours=float(o.mean()), gated=float(g.mean()),
                                   gu=ci(g - u), go=ci(g - o), d_gu=float((g - u).mean()), d_go=float((g - o).mean()))
        out[label] = rec
        print(label, " | ".join(f"{C}: u {rec['cells'][C]['uniform']*100:.2f} o {rec['cells'][C]['ours']*100:.2f} g {rec['cells'][C]['gated']*100:.2f}" for C in Cs), flush=True)
    (R / "gate_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
