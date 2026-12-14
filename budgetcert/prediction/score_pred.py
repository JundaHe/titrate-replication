"""我们的方法从子集预测全题库通过率：自适应选题 K 道后，
    预测分 = (已做题的实际结果之和 + 未做题的模型预测概率之和) / N
与主实验同一套划分、同一种自适应选题（2PL + Fisher + 曝光上限 + 有界网格 EAP）；预算 = 题库的 10/20/30/50%。
另存纯模型版（全部题用预测概率平均），用来区分"混入实测"带来的收益。
输出 results/score_pred/<tag>.json：每次划分每档预算的新 agent 预测分与真值。
"""
from budgetcert.paths import RESULTS
import sys, json, os
import numpy as np
from budgetcert.core.splits import get_split, n_reps      # 随机划分或按时间划分（tag@chrono）
from pathlib import Path

from budgetcert.core.method_v1 import fit_2pl, P2
from budgetcert.core.fit_auto import fit_cal, AUTO
from budgetcert.certificate.cert_eval import load, G, CAP, ROOT, SEL_INFO

PRED = os.environ.get("PRED", "point")                                 # R5：post = 预测量用后验均值 E_θ[p]
RASCH = bool(os.environ.get("RASCH"))                                  # 消融：1PL（所有 a_j = 1），只拟 b 与 θ，选题与估分不变
SEL_RULE = os.environ.get("SEL_RULE", "info")                          # 消融：voi = 首轮按"分数误差方差的期望缩减"选题，而非 Fisher 信息
_DENSE = ("_dense" if os.environ.get("SP_DENSE") else "") + ("_full" if os.environ.get("SP_FULL") else "") \
    + ("_selmae" if os.environ.get("SEL") == "mae" else "") \
    + ("_post" if os.environ.get("SEL_INFO") == "post" else "") \
    + ("_epred" if os.environ.get("PRED") == "post" else "") \
    + ("_rasch" if os.environ.get("RASCH") else "") + ("_voi" if os.environ.get("SEL_RULE") == "voi" else "") \
    + ("_" + os.environ["POOL"] if os.environ.get("POOL") else "") \
    + ("_s" + os.environ["SPLIT_BASE"] if os.environ.get("SPLIT_BASE") else "")           # Q5：后验加权选题；R5：后验均值预测
OUT = RESULTS / ("score_pred" if CAP < 1 else (("score_pred_v12" if os.environ.get("LAM_SPLIT") else ("score_pred_v11" if os.environ.get("LAM_SRC") else "score_pred_v10")) if AUTO else "score_pred_nocap")); OUT = Path(str(OUT) + _DENSE); OUT.mkdir(parents=True, exist_ok=True)   # v8：CERT_CAP=99 无曝光上限
FRACS = tuple(float(x) for x in os.environ["FRACS"].split(",")) if os.environ.get("FRACS") else (0.05, 0.10, 0.20, 0.30, 0.50)   # S5：留出榜单统一用 5/10/20%


def fit_rasch(Yt, iters=60):
    """1PL：与 method_v10.fit_2pl_lam 相同的交替牛顿步，但 a_j 固定为 1（不更新、无惩罚）。"""
    n, N = Yt.shape
    th = np.log((Yt.mean(1) + 1e-2) / (1 - Yt.mean(1) + 1e-2)); p = Yt.mean(0).clip(.01, .99)
    b = -np.log(p / (1 - p)); a = np.ones(N)
    for _ in range(iters):
        z = th[:, None] - b[None, :]; P = 1 / (1 + np.exp(-z)); W = (P * (1 - P)).clip(1e-3)
        th += (Yt - P).sum(1) / W.sum(1); th = (th - th.mean()) / th.std()
        b -= (Yt - P).sum(0) / W.sum(0)
    return a, b, th


def voi_scores(w, Qg, free):
    """每道未跑题 j 的信息价值：跑它之前与之后（对结果 y 取期望）分数误差方差之差。
    误差方差 = Var_θ(S_U) + E_θ[B_U]，S_U(θ) = Σ_{k∈U} Q_k(θ) 为未跑题的模型预测之和，B_U(θ) = Σ_{k∈U} Q_k(1−Q_k) 为
    未跑题的 Bernoulli 噪声；跑了 j 之后 U 去掉 j，θ 的后验按 y_j 更新。w 为当前 θ 后验（网格），Qg 为 (网格, 题)。"""
    Q = Qg[:, free]                                     # (网格, |U|)
    s = Q.sum(1); Bv = (Q * (1 - Q)).sum(1)             # S_U(θ), B_U(θ)
    V0 = float(w @ s ** 2 - (w @ s) ** 2 + w @ Bv)
    pbar = w @ Q                                        # 预测通过概率 (|U|,)
    out = np.full(len(free), V0)
    sj = s[:, None] - Q                                  # S_{U∖j}(θ)
    bj = Bv[:, None] - Q * (1 - Q)                       # B_{U∖j}(θ)
    for y, Wy in ((1, Q), (0, 1 - Q)):                   # 后验 ∝ w · Q_j^y (1−Q_j)^{1−y}
        py = np.maximum(pbar if y == 1 else 1 - pbar, 1e-12)
        num = w[:, None] * Wy                             # (网格, |U|) 未归一化后验权重
        m1 = (num * sj).sum(0) / py; m2 = (num * sj ** 2).sum(0) / py; e_b = (num * bj).sum(0) / py
        out -= py * (m2 - m1 ** 2 + e_b)                  # 减去 P(y)·跑后误差方差
    return out


def replay_used(Y, rows, a, b, mu, sd, N, checkpoints, seed):
    """与 cert_eval.replay 相同的施测过程，额外记录每个 agent 用过哪些题。"""
    r2 = np.random.default_rng(seed)
    M = len(rows)
    used = [[] for _ in range(M)]; th = [mu] * M; shown = np.zeros(N)
    Qg = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    lg, l1 = np.log(Qg), np.log(1 - Qg)
    IG = a[None, :] ** 2 * Qg * (1 - Qg)                               # (网格, 题)
    ll = np.tile(-.5 * ((G - mu) / sd) ** 2, (M, 1))
    out = {}
    for K in range(1, max(checkpoints) + 1):
        for i in r2.permutation(M):
            free = np.setdiff1d(np.arange(N), used[i])
            if SEL_RULE == "voi":                                      # 消融：按分数误差方差的期望缩减选题
                wi = np.exp(ll[i] - ll[i].max()); wi /= wi.sum()
                I = voi_scores(wi, Qg, free)
            elif SEL_INFO == "post":                                   # Q5：信息量对 θ 后验积分
                wi = np.exp(ll[i] - ll[i].max()); wi /= wi.sum()
                I = wi @ IG[:, free]
            else:
                Q = P2(a[free], b[free], th[i]); I = a[free] ** 2 * Q * (1 - Q)
            I = I * np.exp(-8.0 * np.maximum(shown[free] / M - CAP, 0.0))
            j = int(free[np.argmax(I)])
            used[i].append(j); shown[j] += 1
            y = Y[rows[i], j]
            ll[i] += y * lg[:, j] + (1 - y) * l1[:, j]
            w = np.exp(ll[i] - ll[i].max()); w /= w.sum()
            th[i] = float((w * G).sum())
        if K in checkpoints:
            out[K] = (np.array(th), [list(u) for u in used])
    return out


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    Ks = sorted({max(2, int(round(f * N))) for f in FRACS})
    if os.environ.get("SP_DENSE"):                                    # B1：密集网格，与"所需题数"共用同一条曲线
        Ks = list(range(2, max(4, int(round(0.5 * N))) + 1))
    if os.environ.get("SP_FULL"):                                     # 2026-09-13：一直到整个题库，排名曲线按预测分数算时要用
        Ks = list(range(2, N + 1))
    rows = []
    POOL = os.environ.get("POOL", "")                                  # T5：dedup = 每个脚手架家族留一个；matched = 同样大小的随机池
    fam = None
    if POOL:
        from budgetcert.prediction.cluster_boot import fams
        fam = fams(tag, n)
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        if POOL:                                                       # 只改校准池的构成/大小，新 agent 与其余部件不动
            seen, keep = set(), []
            for i in trn:
                if fam[i] not in seen:
                    seen.add(fam[i]); keep.append(i)
            nd = len(keep)
            trn = np.array(keep) if POOL == "dedup" else \
                np.sort(np.random.default_rng(90000 + rep).choice(trn, size=nd, replace=False))
        if RASCH:                                                        # 消融：1PL，施测与预测同一套 (a=1, b, θ)
            a, b, th_tr = fit_rasch(Y[trn])
        else:
            a, b, th_tr = fit_cal(Y, trn, rep, tag)[:3]                  # 施测用（LAM_SRC 指定时即 λ_cert）
        ap, bp, thp = (a, b, th_tr)
        if os.environ.get("LAM_SPLIT") and not RASCH:                    # G4：预测另用 λ_pred 重新拟合
            from budgetcert.core.fit_auto import pick_lambda
            from budgetcert.core.method_v10 import fit_2pl_lam
            ap, bp, thp = fit_2pl_lam(Y[trn], pick_lambda(Y, trn, rep, full=full))
        te = replay_used(Y, tst, a, b, float(th_tr.mean()), float(th_tr.std()), N, set(Ks), 40000 + rep)
        rec = {"rep": rep, "truth": full[tst].tolist(), "K": {}}
        PGp = np.clip(P2(ap[None, :], bp[None, :], G[:, None]), 1e-6, 1 - 1e-6)
        mup, sdp = float(thp.mean()), float(thp.std())
        for K in Ks:
            th, used = te[K]
            if os.environ.get("LAM_SPLIT") and not RASCH:              # G4：在已施测的题上用 λ_pred 的参数重估 θ
                W = []
                for i, ag in enumerate(tst):
                    lw = -.5 * ((G - mup) / sdp) ** 2 + sum((np.log(PGp[:, j]) if Y[ag, j] else np.log(1 - PGp[:, j])) for j in used[i])
                    w = np.exp(lw - lw.max()); W.append(w / w.sum())
                W = np.array(W)                                        # (新 agent, 网格)
                if PRED == "post":                                     # R5：预测量取后验均值 E_θ[p]，而非 p(θ̂)
                    P = W @ PGp
                else:
                    P = P2(ap[None, :], bp[None, :], (W * G).sum(1)[:, None])
            else:
                P = P2(a[None, :], b[None, :], th[:, None])               # (新 agent, N)
            mix, pure = [], []
            for i, ag in enumerate(tst):
                u = np.array(used[i]); rest = np.setdiff1d(np.arange(N), u)
                mix.append(float((Y[ag, u].sum() + P[i, rest].sum()) / N))
                pure.append(float(P[i].mean()))
            rec["K"][str(K)] = {"mix": mix, "pure": pure}
        rows.append(rec)
        print(f"{tag} rep {rep}", flush=True)
    (OUT / f"{tag.replace(':', '')}.json").write_text(json.dumps({"N": N, "Ks": Ks, "rows": rows}))


if __name__ == "__main__":
    main(sys.argv[1])
