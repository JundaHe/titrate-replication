"""E4（IMPROVE_PLAN 预注册；B1 修正来源：我们的曲线改用 score_pred_v12_dense，与固定预算分数表同源）：主指标版的"达到目标所需题数"——把全题库通过率的 MAE 做到 4 / 3 / 2 个百分点各要多少题。
规则与 tasks_to_target.py（排名版）完全一致：对划分取平均得到 MAE 随 K 的曲线，读出首次 ≤ 目标的 K（网格间线性插值），
对划分自助 2000 次给区间，并对"基线题数 − 我们题数"做配对自助（同一组重抽的划分）。
  我们      results/cert_score/<tag>.json 的 real 曲线（每个 K 都有；已做题实测 + 未做题后验预测）
  Random    Fluid 官方 random_accuracy（results/score_baselines.json，官方 5 档预算）
  ATLAS     官方 04 的 p-IRT（atlas_work/<tag>_rXX/pirt.json，官方 5 档预算）
输出 results/tasks_to_score.json 并打印。
"""
from budgetcert.paths import RESULTS, WORK, EXTERNAL, REPO_LEGACY_ROOT
import json, glob
import numpy as np
from pathlib import Path
from budgetcert.prediction.tasks_to_target import first_k, need

ROOT = REPO_LEGACY_ROOT; NR = RESULTS
TG = (0.04, 0.03, 0.02)
BENCH = [("indep_verified", "SWE-bench Verified", False), ("indep_lite", "SWE-bench Lite", False),
         ("halcorebench_hard", "CORE-bench Hard", False), ("haltaubench_airline", "τ-bench airline", False), ("tb2", "TB 2.0", False),
         ("indep_verified@chrono", "Verified (time split)", True), ("indep_lite@chrono", "Lite (time split)", True),
         ("tb2@chrono", "TB 2.0 (time split)", True)]
FR = (0.05, 0.10, 0.20, 0.30, 0.50)
SB = {"halcorebench_hard": "hal:corebench_hard", "haltaubench_airline": "hal:taubench_airline"}


def main():
    out = {}
    for tag, label, chrono in BENCH:
        curves = {}
        f_ = NR / f"score_pred_v12_dense/{tag.replace(':', '')}.json"      # B1：与固定预算分数表同一条曲线
        if f_.exists():
            d_ = json.loads(f_.read_text()); Ks_ = d_["Ks"]
            M = np.array([[np.mean(np.abs(np.array(r["K"][str(K)]["mix"]) - np.array(r["truth"]))) for K in Ks_]
                          for r in d_["rows"]])
            curves["Ours"] = (Ks_, M)
        else:
            f_ = NR / f"cert_score_v11/{tag}.json"
            if not f_.exists():
                f_ = NR / f"cert_score/{tag}.json"
            rows = json.loads(f_.read_text())
            M = np.array([r["real"] for r in rows]); curves["Ours"] = (list(range(1, M.shape[1] + 1)), M)
        if chrono:                       # 时间划分：用 Fluid 官方 random_accuracy 现算随机子集曲线（与 chrono_compare.py 同一排列）
            import sys
            sys.path.insert(0, str(EXTERNAL / "fluid-benchmarking"))
            from fluid_benchmarking import evaluation
            from budgetcert.core.compare_all import load as cload
            from budgetcert.core.splits import get_split, n_reps
            Y, full = cload(tag.split("@")[0] if not tag.startswith("hal") else tag); n, N = Y.shape
            Ks = sorted({max(2, int(round(f * N))) for f in FR}); R_ = n_reps(tag)
            MR = np.zeros((R_, len(Ks)))
            for rep in range(R_):
                trn, tst = get_split(tag, n, rep); perm = np.random.default_rng(90000 + rep).permutation(N)
                for j, K in enumerate(Ks):
                    MR[rep, j] = np.mean([abs(evaluation.random_accuracy(Y[i], perm[:K]) - full[i]) for i in tst])
            curves["Random"] = (Ks, MR)
        else:
            SBj = json.loads((NR / "score_baselines.json").read_text())[SB.get(tag, tag)]
            Ks = SBj["Ks"]
            curves["Random"] = (Ks, np.array([[np.mean(np.abs(np.array(SBj["random"][str(K)][r]["pred"]) - np.array(SBj["random"][str(K)][r]["truth"]))) for K in Ks] for r in range(30)]))
        A = {}
        for f in glob.glob(str(WORK / f"atlas_work/{tag.replace('@', '@')}_r*/pirt.json")):
            d = json.loads(Path(f).read_text()); A[d["rep"]] = d
        if len(A) >= (6 if chrono else 28):
            ka = sorted(int(k) for k in next(iter(A.values()))["K"])
            MA = np.full((M.shape[0], len(ka)), np.nan)
            for r, d in A.items():
                for j, K in enumerate(ka):
                    MA[r, j] = np.mean(np.abs(np.array(d["K"][str(K)]["pred"]) - np.array(d["K"][str(K)]["truth"])))
            curves["ATLAS"] = (ka, MA)
        rec = {}
        for m, (Ks_, Mm) in curves.items():
            rec[m] = {str(t): need(Ks_, -Mm, -t) for t in TG}        # 取负号：need 找的是"首次 ≥ 目标"
        Ko, Mo = curves["Ours"]; g = np.random.default_rng(1); R_ = Mo.shape[0]
        idxs = [g.integers(0, R_, R_) for _ in range(2000)]
        rec["paired"] = {}
        for m, (Ks_, Mm) in curves.items():
            if m == "Ours":
                continue
            rec["paired"][m] = {}
            for t in TG:
                d = []
                for idx in idxs:
                    a = first_k(Ks_, -np.nanmean(Mm[idx], 0), -t); o = first_k(Ko, -np.nanmean(Mo[idx], 0), -t)
                    a = np.inf if a != a else a; o = np.inf if o != o else o
                    d.append(0.0 if (a == np.inf and o == np.inf) else a - o)
                d = np.array(d)
                rec["paired"][m][str(t)] = [float(np.percentile(d, 2.5, method="lower")), float(np.percentile(d, 97.5, method="higher")), float((d > 0).mean())]
        out[label] = rec
        print(f"\n{label}")
        for t in TG:
            print(f"  MAE ≤ {t*100:.0f} 点: " + "  ".join(f"{m} {v[str(t)][0]:.1f} [{v[str(t)][1]:.1f},{v[str(t)][2]:.1f}]" if np.isfinite(v[str(t)][0]) else f"{m} 达不到"
                                                         for m, v in rec.items() if m != "paired"), flush=True)
            print("     配对差(基线−我们): " + "  ".join(f"{m} [{v[str(t)][0]:.1f},{v[str(t)][1]:.1f}]" for m, v in rec["paired"].items()), flush=True)
    (NR / "tasks_to_score.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
