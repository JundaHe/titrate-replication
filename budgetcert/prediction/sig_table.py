"""实验 1 主表：固定预算下各方法的 Kendall τ，以及每个 baseline 与我们的逐划分配对差（95% 自助区间）。

预算 K = round(f·N)，f ∈ {10%, 20%, 30%, 50%}。所有方法用同一 K：
  我们      cert_eval_nocap 的 obs_tau[K]（无曝光上限，固定 K，不用证书）
  Fluid 系列  fluid_official 输出里 K 必须恰好存在（新版已加入 10/20/30/50% 预算点），否则该格记为缺失
  ATLAS     官方出题路径截到前 K 道
  PTA-IRT   n_calib_items == K 的那一档；没有恰好相等的，取最近一档并记下实际题数
输出 results/sig_table.json，供 paper/iclr/make_tables.py 生成 tables/fixed_budget.tex。
"""
import json
import numpy as np
from budgetcert.core.compare_all import load, ours, fluid, atlas_paths, pta, tau, BENCH, NR

FR = (0.10, 0.20, 0.30, 0.50)


def boot(d, B=4000, seed=0):
    g = np.random.default_rng(seed)
    m = [g.choice(d, len(d)).mean() for _ in range(B)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    out = []
    for tag, label, name in BENCH:
        Y, full = load(tag); n, N = Y.shape
        O, F, A, P = ours(tag), fluid(tag), atlas_paths(tag, Y), pta(name, tag, Y, full)
        rec = dict(bench=label, N=N, cells={})
        for f in FR:
            K = max(2, int(round(f * N)))
            per = {}
            if O:
                per["Ours"] = np.array([O[r]["obs_tau"][K - 1] for r in range(30)])
            if F and K in F["ks"]:
                for m, lab in (("random_acc", "Random"), ("random_irt", "Random + IRT"), ("fluid", "Fluid")):
                    per[lab] = np.array(F["tau"][f"{m}|{K}"])
            if len(A) >= 28:                                             # ATLAS 官方代码在 τ-bench 的 2 次划分上拟合报错：缺的记 NaN，只在有结果的划分上配对
                per["ATLAS"] = np.array([tau(full[A[r]["tst"]], np.array([A[r]["at"](i, K=K)[0] for i in A[r]["tst"]])) if r in A else np.nan
                                         for r in range(30)])
            ptaK = None
            if P:
                fr = min(P, key=lambda x: abs(P[x][0][1] - K))
                ptaK = P[fr][0][1]
                per["PTA-IRT"] = np.array([P[fr][r][0] for r in range(30)])
            cell = {"K": K, "pta_K": ptaK, "atlas_splits": len(A)}
            for m, v in per.items():
                c = {"mean": float(np.nanmean(v))}
                if m != "Ours" and "Ours" in per:
                    d = per["Ours"] - v
                    d = d[np.isfinite(d)]
                    lo, hi = boot(d)
                    c.update(diff=float(d.mean()), lo=lo, hi=hi)
                cell[m] = c
            rec["cells"][str(f)] = cell
        out.append(rec)
    (NR / "sig_table.json").write_text(json.dumps(out, indent=1))
    for r in out:
        print(f"\n{r['bench']} (N={r['N']})")
        for f, c in r["cells"].items():
            s = "  ".join(f"{m} {v['mean']:.3f}" + (f" [{v['diff']:+.3f} ({v['lo']:+.3f},{v['hi']:+.3f})]" if "diff" in v else "")
                          for m, v in c.items() if isinstance(v, dict))
            print(f"  {float(f):.0%} K={c['K']}: {s}")


if __name__ == "__main__":
    main()
