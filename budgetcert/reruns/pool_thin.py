"""Y1（IMPROVE_PLAN 预注册）：在 TB 2.0 内部把校准池抽稀，直接检验"池子大小"这个解释。
题目集不变、留出的被测 agent 不变，只把校准池抽稀到 m ∈ {9,13,17,30,95}，每个 m 抽 30 次。
成本的真实单位是运行次数 = 题数 × 重复次数。之前的重跑实验规定第一轮每题各跑一次，
所以从未考察低于"完整跑一遍单次评测"的预算。这里把两件事放进同一把尺子。

臂（同一套 30 次划分、同一批记录顺序；真值 = 官方 5 次全量通过率）：
  rand1       随机抽 B 道题各跑 1 次，估计 = 子集经验均值
  uniform     官方协议家族，按随机题序一轮一轮跑（B = N 时恰好是"完整跑一遍单次评测"）
  tasks_only  按模型的分数方差期望下降选题，但每题只跑一次（论文主流程的口径）
  ours        同一个准则在所有格上贪心，未跑过的格与已跑过的格同一把尺子
用法：~/envs-ptacpu/bin/python pool_thin.py 2；输出 results/pool_thin/tb2.json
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
FRAC = (0.5, 1.0, 2.0)
CHECK = sorted({max(1, int(round(N * f))) for f in FRAC})
ARMS = ("uniform", "ours")
MS = (9, 13, 17, 30, 95)
REPS = 30
BATCH = max(1, N // 20)


def tau_tb(t, p, rng, J=12):
    return float(np.mean([kendalltau(t, p + rng.normal(0, 1e-9, len(p)))[0] for _ in range(J)]))


def run_agent(arm, rec, t, mdl, order, rng):
    """单个新 agent，返回每个检查点的分数估计。rec: (N, max_t) 打乱后的记录。"""
    r = np.zeros(N, int); y = np.zeros(N, int); used = 0; out = {}
    sub = []                                           # rand1 用：已抽到的题
    prm = rng.permutation(N)
    for C in CHECK:
        while used < C:
            k = min(BATCH, C - used)
            if arm == "rand1":
                picks = [int(j) for j in prm[used:used + k]]
            elif arm == "uniform":
                picks = []
                lv = 1
                while len(picks) < k:
                    cand = [int(j) for j in order if r[j] < lv and r[j] < t[j] and j not in picks]
                    if not cand:
                        lv += 1
                        if lv > int(t.max()):
                            break
                        continue
                    picks.extend(cand[:k - len(picks)])
            else:
                _, W = mdl.estimate(y.astype(float), r.astype(float), t.astype(float))
                g = mdl.gain(W, r.astype(float), t.astype(float))
                if arm == "tasks_only":
                    g = np.where(r == 0, g, -np.inf)
                picks = [int(j) for j in np.argsort(-g)[:k] if np.isfinite(g[j])]
            if not picks:
                break
            for j in picks:
                if r[j] < t[j]:
                    y[j] += int(rec[j, r[j]]); r[j] += 1; used += 1
        if arm == "rand1":
            m = r > 0
            out[C] = float(np.mean(y[m] / r[m])) if m.any() else 0.5
        elif arm == "uniform":
            m = r > 0
            out[C] = float(np.mean(y[m] / r[m])) if m.any() else 0.5
        else:
            out[C] = mdl.estimate(y.astype(float), r.astype(float), t.astype(float))[0]
    return out


def main():
    truth = (S / T).mean(1)
    rows = []
    for rep in range(REPS):
        rng = np.random.default_rng(97000 + rep)
        pm = np.random.default_rng(20000 + 0).permutation(n)          # 留出的被测 agent 固定，不随 rep 变
        pool, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
        order = rng.permutation(N)
        est = {(m, arm): {C: [] for C in CHECK} for m in MS for arm in ARMS}
        mdls = {}
        for m in MS:
            sub = pool if m >= len(pool) else np.random.default_rng(7700 + rep * 13 + m)\
                .choice(pool, m, replace=False)
            a, b, sg = RI.fit_items(S[sub], T[sub], True)
            mdls[m] = D.Model(a.numpy(), b.numpy(), sg.numpy())
        for i in tst:
            tmax = int(T[i].max()); rec = np.zeros((N, tmax), int)
            for j in range(N):
                rec[j, :T[i, j]] = rng.permutation(np.r_[np.ones(S[i, j]), np.zeros(T[i, j] - S[i, j])])
            for m in MS:
                for arm in ARMS:
                    o = run_agent(arm, rec, T[i], mdls[m], order, np.random.default_rng(rep * 1000 + int(i)))
                    for C in CHECK:
                        est[(m, arm)][C].append(o[C])
        rec_row = {"rep": rep, "arms": {}}
        for m in MS:
            for arm in ARMS:
                rec_row["arms"][f"m{m}_{arm}"] = {str(C): dict(
                    mae=float(np.mean(np.abs(np.array(est[(m, arm)][C]) - truth[tst]))),
                    tau=tau_tb(truth[tst], np.array(est[(m, arm)][C]), rng)) for C in CHECK}
        rows.append(rec_row)
        print(f"tb{V} rep {rep}: " + " | ".join(
            f"m={m} " + " ".join(f"{C}:{rec_row['arms'][f'm{m}_ours'][str(C)]['mae']*100:.2f}/{rec_row['arms'][f'm{m}_uniform'][str(C)]['mae']*100:.2f}"
                                 for C in CHECK) for m in MS), flush=True)
    agg = {k: {str(C): {kk: float(np.mean([r["arms"][k][str(C)][kk] for r in rows])) for kk in ("mae", "tau")}
               for C in CHECK} for k in rows[0]["arms"]}
    d = RESULTS / "pool_thin"; d.mkdir(parents=True, exist_ok=True)
    (d / f"tb{V}.json").write_text(json.dumps({"N": int(N), "CHECK": CHECK, "MS": list(MS), "agg": agg, "rows": rows}, indent=1))
    print(f"\ntb{V}：把校准池抽稀（题目与被测 agent 固定）分数 MAE（点）")
    for m in MS:
        line = f"  m={m:3d} "
        for C in CHECK:
            o = agg[f"m{m}_ours"][str(C)]["mae"] * 100; u = agg[f"m{m}_uniform"][str(C)]["mae"] * 100
            dif = np.array([r["arms"][f"m{m}_ours"][str(C)]["mae"] - r["arms"][f"m{m}_uniform"][str(C)]["mae"] for r in rows]) * 100
            bo = np.array([dif[np.random.default_rng(61 + q).integers(0, len(dif), len(dif))].mean() for q in range(2000)])
            lo, hi = np.quantile(bo, .025), np.quantile(bo, .975)
            line += f" | {C}: ours {o:.2f} 单跑 {u:.2f} 差 {dif.mean():+.2f}" + ("*" if hi < 0 else ("!" if lo > 0 else ""))
        print(line)


if __name__ == "__main__":
    main()
