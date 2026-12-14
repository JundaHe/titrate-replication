"""J5（IMPROVE_PLAN 预注册）：把 W1 的"每题跑几次"换成**朴素平均**估计量再测一遍。
随机选题（协议不自适应），估计 = 已 administer 题的通过率均值。真值 = 官方 5 次全量通过率。
用法：python attempts_protocol.py <2|2_1|3|4>；输出 results/attempts_proto/tb<v>.json
"""
from budgetcert.paths import RESULTS, DATA, REPO_LEGACY_ROOT
import sys, json
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau

ROOT = REPO_LEGACY_ROOT
V = sys.argv[1]
S = np.load(DATA / f"indep_tbench{V}/successes.npy").astype(int)
T = np.load(DATA / f"indep_tbench{V}/trials.npy").astype(int)
n, N = S.shape
FR = (0.5, 1.0, 2.0, 3.0, 4.0)
RS = (1, 2, 3, 5)
REPS = 30


def main():
    truth = (S / T).mean(1)
    rows = []
    for rep in range(REPS):
        rng = np.random.default_rng(95500 + rep)
        pm = np.random.default_rng(20000 + rep).permutation(n); tst = pm[int(.75 * n):]
        recs = {}
        for i in tst:
            tmax = int(T[i].max()); rr = np.zeros((N, tmax), int)
            for j in range(N):
                rr[j, :T[i, j]] = rng.permutation(np.r_[np.ones(S[i, j]), np.zeros(T[i, j] - S[i, j])])
            recs[i] = rr
        rec = {"rep": rep, "B": {}}
        for f in FR:
            B = int(round(f * N)); cell = {}
            for R in RS:
                k = max(1, B // R)
                if k > N:
                    continue
                est = []
                for i in tst:
                    picks = np.random.default_rng(600 + rep * 91 + int(i)).permutation(N)[:k]
                    v = []
                    for j in picks:
                        rj = int(min(R, T[i, j]))
                        v.append(recs[i][j, :rj].mean())
                    est.append(float(np.mean(v)))               # 朴素平均：administer 的题的通过率均值
                est = np.array(est)
                cell[f"R{R}"] = dict(k=int(k), mae=float(np.mean(np.abs(est - truth[tst]))),
                                     tau=float(np.mean([kendalltau(truth[tst], est + rng.normal(0, 1e-9, len(est)))[0] for _ in range(8)])))
            rec["B"][str(B)] = cell
        rows.append(rec)
    d = RESULTS / "attempts_proto"; d.mkdir(parents=True, exist_ok=True)
    (d / f"tb{V}.json").write_text(json.dumps({"N": int(N), "rows": rows}))
    print(f"\ntb{V}（朴素平均估计，随机选题）分数 MAE（点）与最优 R:")
    for f in FR:
        B = str(int(round(f * N)))
        ks = list(rows[0]["B"][B])
        m = {k: np.mean([r["B"][B][k]["mae"] for r in rows]) * 100 for k in ks}
        best = min(m, key=m.get)
        print(f"  B={B:>4}（{f:.1f}N）: " + "  ".join(f"{k}:{m[k]:.2f}" for k in ks) + f"  → 最优 {best}")


if __name__ == "__main__":
    main()
