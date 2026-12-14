"""W1（IMPROVE_PLAN 预注册）：固定运行总数，每题该跑几次。
对每个 R ∈ {1,2,3,5}：取 ⌊B/R⌋ 道题、每题跑 R 次；估计一律用重复感知模型的后验均值。
选题：ours（按分数方差期望下降贪心选题，再对选中的题各跑 R 次）/ rand（随机选题）。
用法：~/envs-ptacpu/bin/python attempts_tradeoff.py <2|2_1|3|4>；输出 results/attempts/tb<v>.json
"""
from budgetcert.paths import RESULTS, DATA, REPO_LEGACY_ROOT
import sys, json
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau
from budgetcert.core import repeat_irt as RI
from budgetcert.reruns import dyn_repeat as D

ROOT = REPO_LEGACY_ROOT
V = sys.argv[1]
S = np.load(DATA / f"indep_tbench{V}/successes.npy").astype(int)
T = np.load(DATA / f"indep_tbench{V}/trials.npy").astype(int)
n, N = S.shape
D.N = N
FR = (0.5, 1.0, 2.0, 3.0, 4.0)
RS = (1, 2, 3, 5)
REPS = 30


def tau_tb(t, p, rng, J=12):
    return float(np.mean([kendalltau(t, p + rng.normal(0, 1e-9, len(p)))[0] for _ in range(J)]))


def main():
    truth = (S / T).mean(1)
    rows = []
    for rep in range(REPS):
        rng = np.random.default_rng(94000 + rep)
        pm = np.random.default_rng(20000 + rep).permutation(n); trn, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
        a, b, sg = RI.fit_items(S[trn], T[trn], True)
        mdl = D.Model(a.numpy(), b.numpy(), sg.numpy())
        rec = {"rep": rep, "B": {}}
        recs = {}
        for i in tst:
            tmax = int(T[i].max()); rr = np.zeros((N, tmax), int)
            for j in range(N):
                rr[j, :T[i, j]] = rng.permutation(np.r_[np.ones(S[i, j]), np.zeros(T[i, j] - S[i, j])])
            recs[i] = rr
        for f in FR:
            B = int(round(f * N)); cell = {}
            for R in RS:
                k = max(1, B // R)
                if k > N:
                    continue
                for sel in ("ours", "rand"):
                    est = []
                    for i in tst:
                        t_i = T[i].astype(float)
                        y = np.zeros(N); r = np.zeros(N)
                        if sel == "rand":
                            picks = np.random.default_rng(500 + rep * 97 + int(i)).permutation(N)[:k]
                        else:                                  # 按方差下降贪心选 k 道题（每题只算一次增益）
                            _, W = mdl.estimate(y, r, t_i)
                            g = mdl.gain(W, r, t_i)
                            picks = np.argsort(-g)[:k]
                        for j in picks:
                            rj = int(min(R, t_i[j]))
                            y[j] = recs[i][j, :rj].sum(); r[j] = rj
                        est.append(mdl.estimate(y, r, t_i)[0])
                    est = np.array(est)
                    cell[f"{sel}_R{R}"] = dict(k=int(k), mae=float(np.mean(np.abs(est - truth[tst]))),
                                               tau=tau_tb(truth[tst], est, rng))
            rec["B"][str(B)] = cell
        rows.append(rec)
        if rep % 10 == 0:
            c = rec["B"][str(int(round(FR[1] * N)))]
            print(f"tb{V} rep {rep}: B=N " + " ".join(f"{kk}:{vv['mae']*100:.2f}" for kk, vv in c.items() if kk.startswith("ours")), flush=True)
    d = RESULTS / "attempts"; d.mkdir(parents=True, exist_ok=True)
    (d / f"tb{V}.json").write_text(json.dumps({"N": int(N), "rows": rows}))
    print(f"\ntb{V}（{n} agents × {N} 题）分数 MAE（点）：")
    for f in FR:
        B = str(int(round(f * N)))
        ks = [k for k in rows[0]["B"][B]]
        line = f"  B={B:>4}（{f:.1f}N）"
        for k in ks:
            line += f"  {k}:{np.mean([r['B'][B][k]['mae'] for r in rows])*100:.2f}"
        print(line)


if __name__ == "__main__":
    main()
