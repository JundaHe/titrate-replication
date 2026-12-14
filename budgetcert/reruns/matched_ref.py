"""X1（IMPROVE_PLAN 预注册）：匹配参照系的评测。每格 5 次尝试切成采集池（2 次）与参照池（3 次），
互不相交；参照 = 参照池上的通过率（一次独立的三次评测），所有臂只能从采集池取运行。
成本的真实单位是运行次数 = 题数 × 重复次数。之前的重跑实验规定第一轮每题各跑一次，
所以从未考察低于"完整跑一遍单次评测"的预算。这里把两件事放进同一把尺子。

臂（同一套 30 次划分、同一批记录顺序；真值 = 官方 5 次全量通过率）：
  rand1       随机抽 B 道题各跑 1 次，估计 = 子集经验均值
  uniform     官方协议家族，按随机题序一轮一轮跑（B = N 时恰好是"完整跑一遍单次评测"）
  tasks_only  按模型的分数方差期望下降选题，但每题只跑一次（论文主流程的口径）
  ours        同一个准则在所有格上贪心，未跑过的格与已跑过的格同一把尺子
用法：~/envs-ptacpu/bin/python matched_ref.py <2|2_1|3|4>；输出 results/matched_ref/tb<v>.json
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
FRAC = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)   # 采集池只有 2N 次运行
CHECK = sorted({max(1, int(round(N * f))) for f in FRAC})
ARMS = ("rand1", "uniform", "tasks_only", "ours")   # uniform 在 B=N / 2N 处即 ceiling1 / ceiling2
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
    rows = []
    for rep in range(REPS):
        rng = np.random.default_rng(97000 + rep)
        pm = np.random.default_rng(20000 + rep).permutation(n); trn, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
        a, b, sg = RI.fit_items(S[trn], T[trn], True)
        mdl = D.Model(a.numpy(), b.numpy(), sg.numpy())
        order = rng.permutation(N)
        est = {arm: {C: [] for C in CHECK} for arm in ARMS}
        truth = np.zeros(n)                                  # 参照池上的通过率（每个被测 agent 各自切）
        acq = {}
        for i in tst:
            rec = np.zeros((N, 2), int); ref = np.zeros(N)
            for j in range(N):
                v = rng.permutation(np.r_[np.ones(S[i, j]), np.zeros(T[i, j] - S[i, j])])
                nacq = min(2, max(1, len(v) - 1))            # 采集池 2 次（记录不足时至少留 1 次给参照）
                rec[j, :nacq] = v[:nacq]
                ref[j] = v[nacq:].mean() if len(v) > nacq else v[:nacq].mean()
            acq[i] = rec; truth[i] = ref.mean()
            for arm in ARMS:
                o = run_agent(arm, acq[i], np.full(N, 2.0), mdl, order, np.random.default_rng(rep * 1000 + int(i)))
                for C in CHECK:
                    est[arm][C].append(o[C])
        rec_row = {"rep": rep, "arms": {}}
        for arm in ARMS:
            rec_row["arms"][arm] = {str(C): dict(
                mae=float(np.mean(np.abs(np.array(est[arm][C]) - truth[tst]))),
                tau=tau_tb(truth[tst], np.array(est[arm][C]), rng)) for C in CHECK}
        rows.append(rec_row)
        print(f"tb{V} rep {rep}: " + " | ".join(
            f"{arm} " + " ".join(f"{C}:{rec_row['arms'][arm][str(C)]['mae']*100:.2f}" for C in CHECK) for arm in ARMS), flush=True)
    agg = {arm: {str(C): {k: float(np.mean([r["arms"][arm][str(C)][k] for r in rows])) for k in ("mae", "tau")} for C in CHECK} for arm in ARMS}
    # 关键比较：ours 在各档 vs uniform 在 B = N（完整跑一遍单次评测）
    base = np.array([r["arms"]["uniform"][str(min(CHECK, key=lambda c: abs(c - N)))]["mae"] for r in rows])  # ceiling1
    cmp_ = {}
    for C in CHECK:
        for arm in ("ours", "tasks_only", "rand1"):
            dif = np.array([r["arms"][arm][str(C)]["mae"] for r in rows]) - base
            bo = np.array([dif[np.random.default_rng(400 + q).integers(0, len(dif), len(dif))].mean() for q in range(2000)])
            cmp_[f"{arm}@{C}-full1pass"] = [float(dif.mean() * 100), float(np.quantile(bo, .025) * 100), float(np.quantile(bo, .975) * 100)]
    d = RESULTS / "matched_ref"; d.mkdir(parents=True, exist_ok=True)
    (d / f"tb{V}.json").write_text(json.dumps({"N": int(N), "n_agents": int(n), "CHECK": CHECK, "agg": agg, "vs_full1pass": cmp_, "rows": rows}, indent=1))
    print(f"\ntb{V}（{n} agents × {N} 题；参照 = 独立的 3 次评测；采集池 2 次/格）分数 MAE（百分点）:")
    for arm in ARMS:
        print(f"  {arm:11s} " + " ".join(f"{C}:{agg[arm][str(C)]['mae']*100:.2f}" for C in CHECK))
    print("  ours 相对 ceiling1（全题库各跑一次）的 MAE 差（负 = 更准）:")
    for C in CHECK:
        v = cmp_[f"ours@{C}-full1pass"]
        print(f"    {C} 次运行（{C/N:.2f}N）: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" + ("  显著更准" if v[2] < 0 else ""))


if __name__ == "__main__":
    main()
