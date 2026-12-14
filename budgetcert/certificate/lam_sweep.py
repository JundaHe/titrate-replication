"""E6（IMPROVE_PLAN 预注册；E2 的推广）：五个榜单上的固定 λ 扫描。
λ ∈ {1,3,10,30,100}，同一套 30 次划分，K = 9/18/27/44，报分数 MAE 与排名 τ。
用法：python lam_sweep.py <tag>；输出 results/lam_sweep_<tag>.json
"""
from budgetcert.paths import RESULTS
import json
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau
from budgetcert.core.method_v1 import P2
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.compare_all import load, ROOT
from budgetcert.core.splits import get_split, n_reps

G = np.linspace(-4, 4, 161)

LAMS = (1.0, 3.0, 10.0, 30.0, 100.0)


def run(Y, full, trn, tst, lam, N):
    a, b, th = fit_2pl_lam(Y[trn], lam)
    mu, sd = float(th.mean()), max(float(th.std()), .2)
    PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    lg, l1 = np.log(PG), np.log(1 - PG)
    used = [[] for _ in tst]; thh = [mu] * len(tst)
    ll = np.tile(-.5 * ((G - mu) / sd) ** 2, (len(tst), 1))
    out = {}
    for K in range(1, max(KS) + 1):
        for i, ag in enumerate(tst):
            free = np.setdiff1d(np.arange(N), used[i])
            Q = P2(a[free], b[free], thh[i]); I = a[free] ** 2 * Q * (1 - Q)
            j = int(free[np.argmax(I)]); used[i].append(j)
            y = Y[ag, j]; ll[i] += y * lg[:, j] + (1 - y) * l1[:, j]
            w = np.exp(ll[i] - ll[i].max()); w /= w.sum(); thh[i] = float((w * G).sum())
        if K in KS:
            est = []
            for i, ag in enumerate(tst):
                w = np.exp(ll[i] - ll[i].max()); w /= w.sum()
                p = (w[:, None] * PG).sum(0)
                u = np.array(used[i]); rest = np.setdiff1d(np.arange(N), u)
                est.append((Y[ag, u].sum() + p[rest].sum()) / N)
            est = np.array(est)
            out[K] = (float(np.mean(np.abs(est - full[tst]))), float(kendalltau(full[tst], est).statistic))
    return out


def main(tag):
    global KS
    Y, full = load(tag); n, N = Y.shape
    KS = tuple(sorted({max(2, int(round(f * N))) for f in (0.10, 0.20, 0.30, 0.50)}))
    rows = []
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        rec = {"rep": rep, "lam": {}}
        for lam in LAMS:
            o = run(Y, full, trn, tst, lam, N)
            rec["lam"][str(lam)] = {str(K): {"mae": o[K][0], "tau": o[K][1]} for K in KS}
        rows.append(rec)
        if rep % 10 == 0:
            Kmax = max(KS)
            print(f"rep {rep}: " + "  ".join(f"λ={l:g} K{Kmax} {rec['lam'][str(l)][str(Kmax)]['mae']*100:.2f}" for l in LAMS), flush=True)
    (RESULTS / f"lam_sweep_{tag.replace(':', '')}.json").write_text(json.dumps({"KS": list(KS), "LAMS": list(LAMS), "rows": rows}))
    print(f"\n{tag} 分数 MAE（点）:")
    for lam in LAMS:
        print(f"  λ={lam:6g} " + "  ".join(f"K={K}: {np.mean([r['lam'][str(lam)][str(K)]['mae'] for r in rows])*100:.2f}" for K in KS))
    print("排名 τ:")
    for lam in LAMS:
        print(f"  λ={lam:6g} " + "  ".join(f"K={K}: {np.mean([r['lam'][str(lam)][str(K)]['tau'] for r in rows]):.3f}" for K in KS))


if __name__ == "__main__":
    import sys; main(sys.argv[1])
