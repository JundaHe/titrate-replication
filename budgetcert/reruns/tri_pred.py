"""把 IRT 变成三分类：一个 agent 在一道题上是"必过"、"必挂"，还是"可能过"（有过有挂）。

真值：该格全部真实尝试（TB2 多为 5 次）全过 = 必过，全挂 = 必挂，其余 = 可能过。
预测：新 agent 在其余 88 道题上各跑一次（从真实记录里抽一条），估出能力；对留出的这一格（一次都没跑）给出三类概率：
  P(必过) = E[p^T]，P(必挂) = E[(1−p)^T]，P(可能过) = 1 − 两者，T = 该格尝试次数，期望对后验（θ 与格随机项 ε）取。
  认识重跑的 IRT：ε ~ N(0, σ_j²)；二项 2PL：σ_j = 0（各次独立）；
  只看题目：用已有 agent 在该题上的三类频率（不看新 agent）。
指标：多分类对数损失、准确率（取最大概率类）、各类的平均预测概率 vs 实际比例。30 次划分。
用法：~/envs-ptacpu/bin/python tri_pred.py <rep_from> <rep_to>；输出 results/tri_pred/r<from>-<to>.json
"""
from budgetcert.paths import RESULTS
import sys, json, math
import numpy as np
from pathlib import Path
from budgetcert.core import repeat_irt as RI

OUT = (RESULTS / "tri_pred"); OUT.mkdir(parents=True, exist_ok=True)
S, T = RI.S, RI.T; n, N = S.shape
GT = np.linspace(-4, 4, 81); LPT = -.5 * GT ** 2
GX, GW = np.polynomial.hermite.hermgauss(21); GX = GX * math.sqrt(2.0); LW = np.log(GW / math.sqrt(math.pi))


def cls(s, t):
    return np.where(s == t, 0, np.where(s == 0, 1, 2))            # 0 必过，1 必挂，2 可能过


def model_probs(a, b, sig, y1):
    """y1: (N,) 每题一次的结果。对每一格 j，用其余格估 θ（留一格），返回 (N, 3) 三类概率。"""
    z = a[None, :, None] * (GT[:, None, None] - b[None, :, None]) + sig[None, :, None] * GX[None, None, :]
    p = 1 / (1 + np.exp(-z)); lp = np.log(np.clip(p, 1e-12, 1)); lq = np.log(np.clip(1 - p, 1e-12, 1))
    Lc = np.logaddexp.reduce(LW + y1[None, :, None] * lp + (1 - y1)[None, :, None] * lq, axis=2)   # (81, N)
    tot = Lc.sum(1)
    out = np.zeros((N, 3))
    for j in range(N):
        lt = LPT + tot - Lc[:, j]; w = np.exp(lt - lt.max()); w /= w.sum()
        tj = T_i[j]
        pa = (np.exp(LW)[None, :] * p[:, j, :] ** tj).sum(1); pn = (np.exp(LW)[None, :] * (1 - p[:, j, :]) ** tj).sum(1)
        out[j, 0] = (w * pa).sum(); out[j, 1] = (w * pn).sum(); out[j, 2] = max(1 - out[j, 0] - out[j, 1], 1e-9)
    return out


def run(rep):
    global T_i
    rng = np.random.default_rng(88000 + rep)
    pm = np.random.default_rng(20000 + rep).permutation(n); trn, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
    a, b, sg = RI.fit_items(S[trn], T[trn], True); a0, b0, _ = RI.fit_items(S[trn], T[trn], False)
    a, b, sg, a0, b0 = a.numpy(), b.numpy(), sg.numpy(), a0.numpy(), b0.numpy()
    ctr = cls(S[trn], T[trn]); freq = np.stack([(ctr == k).mean(0) for k in range(3)], 1) * 0.98 + 0.02 / 3   # (N, 3)
    res = {k: {"ll": [], "hit": [], "pred": np.zeros(3), "obs": np.zeros(3), "cm": np.zeros((3, 3))} for k in ("repeat-IRT", "binomial-2PL", "task-frequency")}
    cnt = 0
    for i in tst:
        T_i = T[i]
        y1 = (rng.random(N) < S[i] / T[i]).astype(float)
        c = cls(S[i], T[i])
        for name, P in (("repeat-IRT", model_probs(a, b, sg, y1)), ("binomial-2PL", model_probs(a0, b0, np.zeros(N), y1)), ("task-frequency", freq)):
            P = P / P.sum(1, keepdims=True)
            res[name]["ll"].append(float(-np.mean(np.log(P[np.arange(N), c]))))
            res[name]["hit"].append(float(np.mean(P.argmax(1) == c)))
            pr = P.argmax(1)
            for a_, b_ in zip(c, pr):
                res[name]["cm"][int(a_), int(b_)] += 1
            res[name]["pred"] += P.sum(0); res[name]["obs"] += np.bincount(c, minlength=3)
        cnt += N
    return {"rep": rep, **{k: {"logloss": float(np.mean(v["ll"])), "acc": float(np.mean(v["hit"])),
                               "pred_share": (v["pred"] / cnt).tolist(), "obs_share": (v["obs"] / cnt).tolist(), "cm": v["cm"].tolist()} for k, v in res.items()}}


if __name__ == "__main__":
    r0, r1 = int(sys.argv[1]), int(sys.argv[2]); rows = []
    for rep in range(r0, r1):
        rows.append(run(rep)); x = rows[-1]
        print(f"rep {rep}: " + "  ".join(f"{k} ll {x[k]['logloss']:.3f} acc {x[k]['acc']:.3f}" for k in ("repeat-IRT", "binomial-2PL", "task-frequency")), flush=True)
        (OUT / f"r{r0:02d}-{r1:02d}.json").write_text(json.dumps(rows))
