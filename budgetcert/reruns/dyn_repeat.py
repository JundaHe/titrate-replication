"""实验 6（第 2 步，预注册见 RESULTS §119 与论文附录 app:prereg）：动态重跑能否省钱。

设定：Terminal-Bench 2.0，同一套 30 次划分。已有 agent 用全部尝试拟合模型；新 agent 先把 89 题各跑 1 次，
之后每轮每个 agent 发 8 次运行，直到 356 次。每次运行 = 从该格尚未用过的真实记录里不放回抽一条
（每格记录的顺序在每次划分里随机打乱一次，所有方法共用同一顺序）。记录用完的格不能再跑。
真值 = 官方分数：每格全部记录的通过率，对 89 题取平均。

五个方法（同一预算下实花运行次数逐档断言相等）：
  uniform        均匀分配：第 2 轮每题一次（题序随机），第 3 轮……；估计 = 每格已见记录的均值
  uniform+model  同样的分配；估计 = 认识重跑的 IRT 的后验均值
  disagree       优先给已出现有过有挂、且还有记录的格（已跑次数少的先）；没有则按均匀顺序；估计 = 经验均值
  binom-2PL      按二项 2PL（σ=0，重跑当独立）的"分数方差期望下降"分配；估计 = 该模型的后验均值
  ours           按认识重跑的 IRT 的"分数方差期望下降"分配；估计 = 该模型的后验均值
  hedge          对冲（E1）：每批一半按模型的方差下降、一半按均匀顺序；估计 = 认识重跑的 IRT 的后验均值
  gated          失配检测（E2）：第一轮后算该 agent 的平均对数似然，低于校准集内部 5% 分位则按 hedge，否则按 ours
指标：分数平均绝对误差（主）、新 agent 间 Kendall τ、官方分差 < 0.03 的近邻对判序正确率、我们 90% 区间覆盖率。
用法：~/envs-ptacpu/bin/python dyn_repeat.py <rep_from> <rep_to>；输出 results/dyn_repeat/r<from>-<to>.json
"""
from budgetcert.paths import RESULTS, REPO_LEGACY_ROOT
import sys, json, math, time, os
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau

from budgetcert.core import repeat_irt as RI  # fit_items：同一套拟合代码（第 1 步已验证）

ROOT = REPO_LEGACY_ROOT
_A = os.environ.get("DYN_ARMS", "")
SIGMA = os.environ.get("SIGMA", "per_task")   # P5：shared = 把每题 σ_j 换成它们的均值
# 变体臂另存，绝不覆盖主实验（实验 6）的结果
OUT = RESULTS / ("dyn_" + ("gated" if "gated" in _A else "hedge") if ("gated" in _A or "hedge" in _A) else "dyn_repeat")
if os.environ.get("SIG_PRIOR"):                                       # σ_j 先验尺度敏感性：另存，不覆盖主实验
    OUT = RESULTS / f"dyn_repeat_sigprior{os.environ['SIG_PRIOR']}"
if SIGMA == "shared":
    OUT = Path(str(OUT) + "_sharedsigma")
if RI.REPEAT_TAG != "indep_tbench2":                                   # another benchmark, separate output
    OUT = RESULTS / f"dyn_repeat_{RI.REPEAT_TAG}"
OUT.mkdir(parents=True, exist_ok=True)
S, T = RI.S, RI.T
n, N = S.shape
CHECK = (89, 134, 178, 214, 223, 267, 356) if N == 89 else tuple(sorted({int(round(f * N)) for f in (1, 1.5, 2, 2.4, 2.5)} & set(range(N, int(T.sum(1).min())))))   # the last runs of a full census are not comparable across arms
BATCH = 8
GT = np.linspace(-4, 4, 81); LPT = -.5 * GT ** 2
GX, GW = np.polynomial.hermite.hermgauss(21); GX = GX * math.sqrt(2.0); LW = np.log(GW / math.sqrt(math.pi))
ARMS = tuple(os.environ.get("DYN_ARMS", "uniform,uniform+model,disagree,binom-2PL,ours").split(","))


def tau_tb(t, p, rng, J=12):
    return float(np.mean([kendalltau(t, p + rng.normal(0, 1e-9, len(p)))[0] for _ in range(J)]))


class Model:
    """在网格 θ × 高斯-埃尔米特节点 ε 上的后验。σ=0 时退化为二项 2PL。"""
    def __init__(self, a, b, sig):
        z = a[None, :, None] * (GT[:, None, None] - b[None, :, None]) + sig[None, :, None] * GX[None, None, :]
        self.p = 1 / (1 + np.exp(-z))                                   # (81, N, 21)
        self.lp = np.log(np.clip(self.p, 1e-12, 1)); self.lq = np.log(np.clip(1 - self.p, 1e-12, 1))

    def post(self, y, r):
        """y, r: (N,) 已见成功数与已跑次数。返回联合权重 W (81, N, 21)（每格内对 θ×节点归一）与 θ 权重。"""
        ln = LW[None, None, :] + y[None, :, None] * self.lp + (r - y)[None, :, None] * self.lq
        Lc = np.logaddexp.reduce(ln, axis=2)                              # (81, N)
        lt = LPT + Lc.sum(1); wt = np.exp(lt - lt.max()); wt /= wt.sum()   # θ 的后验
        wk = np.exp(ln - Lc[:, :, None])                                  # 给定 θ，格内节点后验
        return wt[:, None, None] * wk, wt

    def estimate(self, y, r, t):
        W, _ = self.post(y, r)
        Ep = (W * self.p).sum((0, 2))
        return float(np.mean((y + (t - r) * Ep) / t)), W

    def gain(self, W, r, t):
        """每格再跑一次，剩余记录成功数的方差期望下降（除以 t²，即对该格官方均值的贡献）。"""
        p = self.p; m = (t - r).astype(float)
        def var_rem(Wx, mm):
            Ep = (Wx * p).sum((0, 2)); Ep2 = (Wx * p * p).sum((0, 2)); Epq = Ep - Ep2
            return mm * Epq + mm * mm * (Ep2 - Ep * Ep)
        v0 = var_rem(W, m)
        P1 = (W * p).sum((0, 2))
        W1 = W * p; W1 = W1 / np.maximum(W1.sum((0, 2), keepdims=True), 1e-300)
        W0 = W * (1 - p); W0 = W0 / np.maximum(W0.sum((0, 2), keepdims=True), 1e-300)
        v1 = P1 * var_rem(W1, m - 1) + (1 - P1) * var_rem(W0, m - 1)
        g = (v0 - v1) / t ** 2
        g[m <= 0] = -np.inf
        return g


def fit_stat(mdl, y1):
    """一次作答向量在模型下的平均对数似然（对 θ 与格内节点积分）。"""
    r = np.ones(len(y1))
    ln = LW[None, None, :] + y1[None, :, None] * mdl.lp + (r - y1)[None, :, None] * mdl.lq
    Lc = np.logaddexp.reduce(ln, axis=2)
    lt = LPT + Lc.sum(1)
    return float((np.logaddexp.reduce(lt) - np.logaddexp.reduce(LPT)) / len(y1))


def run_arm(arm, rec, t, models, order, rng, gate=None):
    """单个新 agent。rec: (N, max_t) 打乱后的记录；t: (N,) 记录数。返回每个检查点的 (估计, 区间) 与实花次数。"""
    r = np.ones(N, int); y = rec[:, 0].astype(int).copy()            # 第一轮：每题 1 次
    if arm == "gated":                                               # E2：按第一轮的失配统计量决定后续分配
        arm = "hedge" if fit_stat(models["rep"], y.astype(float)) < gate else "ours"
    used = N; out = {}; lvl_pos = 0
    ptr = {"level": 2, "idx": 0}
    def est():
        if arm in ("uniform", "disagree"):
            return float(np.mean(y / r)), None
        mdl = models["rep"] if arm in ("uniform+model", "ours", "hedge") else models["bin"]
        return mdl.estimate(y.astype(float), r.astype(float), t.astype(float))
    def next_uniform(k):
        picks = []
        while len(picks) < k:
            if ptr["idx"] >= N:
                ptr["level"] += 1; ptr["idx"] = 0
                if ptr["level"] > t.max():
                    break
            j = order[ptr["level"]][ptr["idx"]]; ptr["idx"] += 1
            if r[j] < ptr["level"] and r[j] < t[j] and j not in picks:
                picks.append(j)
        return picks
    s, W = est(); out[N] = (s, W, y.copy(), r.copy())
    for C in CHECK[1:]:
        while used < C:
            k = min(BATCH, C - used)
            if arm in ("uniform", "uniform+model"):
                picks = next_uniform(k)
            elif arm == "disagree":
                cand = np.where((y > 0) & (y < r) & (r < t))[0]
                cand = cand[np.lexsort((rng.random(len(cand)), r[cand]))]
                picks = list(cand[:k])
                while len(picks) < k:                                  # 不足时按均匀顺序补，跳过本轮已选的格
                    extra = next_uniform(1)
                    if not extra:
                        break
                    if extra[0] not in picks:
                        picks.append(extra[0])
            elif arm == "hedge":                                    # E1：一半模型、一半均匀
                mdl = models["rep"]
                _, W = mdl.estimate(y.astype(float), r.astype(float), t.astype(float))
                g = mdl.gain(W, r.astype(float), t.astype(float))
                picks = [j for j in np.argsort(-g)[:k // 2] if np.isfinite(g[j])]
                while len(picks) < k:
                    extra = next_uniform(1)
                    if not extra:
                        break
                    if extra[0] not in picks:
                        picks.append(extra[0])
                if len(picks) < k:                                   # 均匀顺序用尽时，继续按模型补
                    for j in np.argsort(-g):
                        if len(picks) == k:
                            break
                        if np.isfinite(g[j]) and j not in picks:
                            picks.append(int(j))
            else:
                mdl = models["rep"] if arm == "ours" else models["bin"]
                _, W = mdl.estimate(y.astype(float), r.astype(float), t.astype(float))
                g = mdl.gain(W, r.astype(float), t.astype(float))
                picks = list(np.argsort(-g)[:k]); picks = [j for j in picks if np.isfinite(g[j])]
            assert len(picks) == k, (arm, C, used, len(picks))
            for j in picks:
                y[j] += rec[j, r[j]]; r[j] += 1
            used += k
        s, W = est(); out[C] = (s, W, y.copy(), r.copy())
        assert int(r.sum()) == C, (arm, C, int(r.sum()))
    assert int(r.sum()) == CHECK[-1]
    return out, r


def interval(mdl, W, y, r, t, rng, B=300):
    """我们的 90% 区间：按后验抽 θ、格内节点与剩余记录。"""
    wt = W.sum((1, 2)) / N                                                # θ 边际（各格同一 θ 权重）
    th = rng.choice(len(GT), size=B, p=wt / wt.sum())
    sc = np.zeros(B)
    for b_, g in enumerate(th):
        wk = W[g] / np.maximum(W[g].sum(1, keepdims=True), 1e-300)        # (N, 21)
        k = (wk.cumsum(1) > rng.random((N, 1))).argmax(1)
        p = mdl.p[g, np.arange(N), k]
        rem = rng.binomial((t - r).astype(int), p)
        sc[b_] = np.mean((y + rem) / t)
    return np.percentile(sc, [5, 95])


def calib_gate(Sc, Tc, rng, q=5.0):
    """校准集内部 75/25 切一次：A 上拟合，B 的每个 agent 抽一次尝试算平均对数似然，取 q% 分位作为失配阈值。"""
    m = len(Sc); pm = rng.permutation(m); A, B = pm[: int(.75 * m)], pm[int(.75 * m):]
    a, b, sg = RI.fit_items(Sc[A], Tc[A], True)
    mdl = Model(a.numpy(), b.numpy(), sg.numpy())
    st = [fit_stat(mdl, (rng.random(Sc.shape[1]) < Sc[i] / Tc[i]).astype(float)) for i in B]
    return float(np.percentile(st, q))


def run(rep):
    rng = np.random.default_rng(71000 + rep)
    pm = np.random.default_rng(20000 + rep).permutation(n); trn, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
    truth = (S / T).mean(1)
    a, b, sg = RI.fit_items(S[trn], T[trn], True)
    if SIGMA == "shared":                      # P5：每题 σ_j 换成均值（仍由校准 agent 估出）
        import torch as _t
        sg = _t.full_like(sg, float(sg.mean()))
    a0, b0, _ = RI.fit_items(S[trn], T[trn], False)
    models = {"rep": Model(a.numpy(), b.numpy(), sg.numpy()), "bin": Model(a0.numpy(), b0.numpy(), np.zeros(N))}
    order = {lv: rng.permutation(N) for lv in range(2, int(T.max()) + 1)}  # 均匀分配的题序（各臂共用）
    gate = calib_gate(S[trn], T[trn], rng)                                 # E2 阈值：只由校准 agent 决定
    est = {arm: {C: [] for C in CHECK} for arm in ARMS}; cover = {C: [] for C in CHECK}; width = {C: [] for C in CHECK}
    for i in tst:
        tmax = int(T[i].max())
        rec = np.zeros((N, tmax), int)
        for j in range(N):
            rec[j, :T[i, j]] = rng.permutation(np.r_[np.ones(S[i, j]), np.zeros(T[i, j] - S[i, j])])
        for arm in ARMS:
            out, r_end = run_arm(arm, rec, T[i], models, order, np.random.default_rng(rep * 1000 + int(i)), gate)
            for C in CHECK:
                est[arm][C].append(out[C][0])
            if arm == "ours":
                for C in CHECK:
                    _, W, yC, rC = out[C]
                    lo, hi = interval(models["rep"], W, yC, rC, T[i], rng)
                    cover[C].append(bool(lo <= truth[i] <= hi)); width[C].append(float(hi - lo))
    res = {"rep": rep, "arms": {}}
    tt = truth[tst]
    close = [(u, v) for u in range(len(tst)) for v in range(u + 1, len(tst)) if abs(tt[u] - tt[v]) < 0.03 and tt[u] != tt[v]]
    for arm in ARMS:
        res["arms"][arm] = {}
        for C in CHECK:
            e = np.array(est[arm][C])
            cp = float(np.mean([(e[u] - e[v]) * (tt[u] - tt[v]) > 0 for u, v in close])) if close else float("nan")
            res["arms"][arm][str(C)] = dict(mae=float(np.mean(np.abs(e - tt))), tau=tau_tb(tt, e, rng), close_pair=cp)
    res["coverage90"] = {str(C): float(np.mean(cover[C])) for C in CHECK}
    res["width90"] = {str(C): float(np.mean(width[C])) for C in CHECK}
    res["n_close_pairs"] = len(close)
    return res


if __name__ == "__main__":
    r0, r1 = int(sys.argv[1]), int(sys.argv[2])
    rows = []; t0 = time.time()
    for rep in range(r0, r1):
        rows.append(run(rep))
        print(f"rep {rep} done ({time.time()-t0:.0f}s): " + "  ".join(
            f"{a}@{CHECK[-2]} MAE {rows[-1]['arms'][a][str(CHECK[-2])]['mae']:.4f}" for a in ARMS), flush=True)
        (OUT / f"r{r0:02d}-{r1:02d}.json").write_text(json.dumps(rows))
