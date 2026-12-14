"""每个方法要把平均排名准确度做到目标（Kendall τ = 0.80 / 0.85 / 0.90）需要多少道题。

对每个方法算"平均 τ 随题数 K 的曲线"（对划分取平均），找第一次达到目标的 K（在网格点之间线性插值）。
区间：对划分做自助重抽（2000 次），每次重算平均曲线与所需题数，取 2.5% / 97.5% 分位。
描述性比较：所有方法同一口径，不调任何方法的参数。
  我们      cert_eval_nocap 的 obs_tau（每个 K 都有）
  Fluid     fluid_official 的 fluid|K（官方网格上的 K）
  Random    fluid_official 的 random_acc|K
  ATLAS     官方出题路径截到前 K 道（每个 K 都能算，K ≤ 路径长度）
输出 results/tasks_to_target.json 并打印。
"""
import json, glob, sys
import numpy as np
from budgetcert.core.compare_all import load, fluid, atlas_paths, tau, NR, OURS_DIR, WORK
from budgetcert.core.splits import n_reps

import os
OURS_SRC = os.environ.get("OURS_SRC", "ability")   # score: rank by predicted full-bank score (score_pred_v12_dense_full)
TG = (0.80, 0.85, 0.90, 0.95)   # 0.95 added 2026-09-13 (user); the curve now runs to the whole bank, not 150
BENCH = [("indep_verified", "SWE-bench Verified"), ("indep_lite", "SWE-bench Lite"), ("hal:corebench_hard", "CORE-bench Hard"),
         ("hal:taubench_airline", "τ-bench airline"), ("tb2", "Terminal-Bench 2.0"),
         ("indep_verified@chrono", "Verified (time split)"),
         ("indep_lite@chrono", "Lite (time split)"), ("tb2@chrono", "TB 2.0 (time split)")]


def first_k(Ks, curve, t):
    for i, (k, v) in enumerate(zip(Ks, curve)):
        if v >= t:
            if i == 0:
                return float(k)
            k0, v0 = Ks[i - 1], curve[i - 1]
            return float(k0 + (t - v0) / (v - v0) * (k - k0))
    return np.nan


def need(Ks, M, t, B=2000):
    """M: (划分数, len(Ks)) 每次划分的 τ。"""
    pt = first_k(Ks, np.nanmean(M, 0), t)
    g = np.random.default_rng(0); bs = []
    for _ in range(B):
        idx = g.integers(0, M.shape[0], M.shape[0])
        bs.append(first_k(Ks, np.nanmean(M[idx], 0), t))
    # A resample whose mean curve never reaches the target counts as +inf, so an interval whose upper end is not
    # reached shows as [lo, inf] instead of being computed from the reaching resamples only (which put the upper
    # end below the point estimate for Fluid on Lite at 0.95).
    bs = np.where(np.isnan(np.array(bs, dtype=float)), np.inf, np.array(bs, dtype=float))
    # order statistics rather than interpolation: interpolating between a finite value and +inf gives nan
    lo, hi = float(np.percentile(bs, 2.5, method="lower")), float(np.percentile(bs, 97.5, method="higher"))
    return pt, lo, hi, float(np.isfinite(bs).mean())


def main():
    out = {}
    for tag, label in BENCH:
        Y, full = load(tag); n, N = Y.shape; R = n_reps(tag)
        rows = {}
        for f in glob.glob(str(NR / f"{OURS_DIR}/{tag.replace(':', '')}_r*.json")):
            for r in json.loads(open(f).read()):
                rows[r["rep"]] = r
        curves = {}
        Kgrid = list(range(1, N + 1))
        if OURS_SRC == "score" and (NR / f"score_pred_v12_dense_full/{tag.replace(':', '')}.json").exists():
            # 2026-09-13: rank new agents by the predicted full-bank score (observed outcomes on the administered
            # tasks plus model probabilities on the rest), the same quantity the score tables use, instead of by
            # ability.  At K = N the prediction equals the truth, as the random subset's pass rate does.
            sp = json.loads((NR / f"score_pred_v12_dense_full/{tag.replace(':', '')}.json").read_text())
            Kgrid = sorted(int(k) for k in sp["rows"][0]["K"])
            curves["Ours"] = (Kgrid, np.array([[tau(np.array(r["truth"]), np.array(r["K"][str(K)]["mix"])) for K in Kgrid] for r in sp["rows"]]))
        elif len(rows) == R:
            curves["Ours"] = (Kgrid, np.array([[rows[k]["obs_tau"][K - 1] for K in Kgrid] for k in range(R)]))
        F = fluid(tag)
        if F:
            ks = list(F["ks"])
            fl_ab = (ks, np.array([[F["tau"][f"fluid|{k}"][r] for k in ks] for r in range(R)]))
            curves["Random"] = (ks, np.array([[F["tau"][f"random_acc|{k}"][r] for k in ks] for r in range(R)]))
            # "Fluid" is what its replication package outputs (the paper's row).  "Fluid (score)" ranks by the
            # predicted full-bank score fluid_official.py also stores (observed outcomes on the administered tasks
            # plus its 2PL probability on the rest); kept in the JSON for reference, not used in the paper.
            curves["Fluid"] = fl_ab
            if OURS_SRC == "score" and "est" in F:
                E = F["est"]; ksc = sorted(int(k) for k in E["score"])
                curves["Fluid (score)"] = (ksc, np.array([[tau(np.array(E["truth"][r]), np.array(E["score"][str(k)][r])) for k in ksc] for r in range(R)]))
        # ATLAS's own p-IRT predicted full-bank score on the dense grid (reference only).
        PB = {}
        # pirt_dense.json (5% steps to the whole bank) where it exists, else pirt.json (5/10/20/30/50%)
        pf = "pirt_dense.json" if glob.glob(str(WORK / f"atlas_work/{tag.replace(':', '')}_r*/pirt_dense.json")) else "pirt.json"
        for f in glob.glob(str(WORK / f"atlas_work/{tag.replace(':', '')}_r*/{pf}")):
            d_ = json.loads(open(f).read()); PB[d_["rep"]] = d_["K"]
        if len(PB) >= R - 2:
            kp = sorted({int(k) for v in PB.values() for k in v})
            Mp = np.full((R, len(kp)), np.nan)
            for r_, Kd in PB.items():
                for j, K in enumerate(kp):
                    if str(K) in Kd:
                        v_ = Kd[str(K)]
                        Mp[r_, j] = tau(np.array(v_["truth"]), np.array(v_["pred"]), J=4)
            curves["ATLAS (score)"] = (kp, Mp)        # reference only, not used in the paper
        # "ATLAS" is what its replication package outputs (the paper's row).
        A = atlas_paths(tag, Y)
        if len(A) >= R - 2:
            ka = [k for k in Kgrid if k <= 100 or k % 5 == 0]
            M = np.full((R, len(ka)), np.nan)
            for r in A:
                for j, K in enumerate(ka):
                    M[r, j] = tau(full[A[r]["tst"]], np.array([A[r]["at"](i, K=K)[0] for i in A[r]["tst"]]), J=4)
            curves["ATLAS"] = (ka, M)
        rec = {}
        for m, (Ks, M) in curves.items():
            rec[m] = {str(t): need(Ks, M, t) for t in TG}
        # 配对自助：同一组重抽的划分上，基线所需题数 − 我们所需题数；达不到记为无穷。
        # 记录差值的 2.5% / 97.5% 分位（下界 > 0 即我们显著更少）
        if "Ours" in curves:
            Ko, Mo = curves["Ours"]; g = np.random.default_rng(1); R_ = Mo.shape[0]
            idxs = [g.integers(0, R_, R_) for _ in range(2000)]
            rec["paired"] = {}
            for m, (Ks, M) in curves.items():
                if m == "Ours": continue
                rec["paired"][m] = {}
                for t in TG:
                    d = []
                    for idx in idxs:
                        a = first_k(Ks, np.nanmean(M[idx], 0), t); o = first_k(Ko, np.nanmean(Mo[idx], 0), t)
                        a = np.inf if a != a else a; o = np.inf if o != o else o
                        d.append(0.0 if (a == np.inf and o == np.inf) else a - o)
                    d = np.array(d)
                    rec["paired"][m][str(t)] = [float(np.percentile(d, 2.5, method="lower")), float(np.percentile(d, 97.5, method="higher")), float((d > 0).mean())]
        out[label] = rec
        print(f"\n{label}（N={N}）")
        for t in TG:
            print(f"  τ={t}: " + "  ".join(f"{m} {v[str(t)][0]:.1f} [{v[str(t)][1]:.1f},{v[str(t)][2]:.1f}]" if np.isfinite(v[str(t)][0]) else f"{m} 达不到"
                                         for m, v in rec.items() if m != "paired"), flush=True)
            if "paired" in rec:
                print("     配对差(基线−我们): " + "  ".join(f"{m} [{v[str(t)][0]:.1f},{v[str(t)][1]:.1f}] P={v[str(t)][2]:.2f}" for m, v in rec["paired"].items()), flush=True)
    (NR / ("tasks_to_target.json" if OURS_SRC != "score" else "tasks_to_target_score.json")).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
