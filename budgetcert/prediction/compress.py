"""训练集（已有 agent）压缩：我们的方法最少需要多少个已有 agent。

新 agent 与主实验相同（随机划分的后 25%）；已有 agent 只取同一排列的前 m 个（嵌套子集），m 从 5 到全部。
方法：收缩 2PL（只在这 m 个 agent 上拟合）+ 最大信息选题（无曝光上限）+ 网格 EAP，先验 N(mean, sd) 取自这 m 个 agent。
指标（预算 5% / 10% / 20%）：
  mae     全题库通过率的预测误差（已做题用实测、未做题用预测概率）
  tau     新 agent 之间对全题库通过率的 Kendall τ（随机打破平局）
  auc     对未做题成败的预测 AUC
下界：与"用全部已有 agent"逐划分配对，误差不显著变差的最小 m（见 eval_compress.py）。
输出 results/compress_<tag>.json
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from budgetcert.core.method_v1 import fit_2pl, P2
from budgetcert.core.compare_all import load
from budgetcert.core.splits import get_split

G = np.linspace(-4, 4, 161)
FR = (0.05, 0.10, 0.20)
MGRID = (5, 8, 10, 15, 20, 30, 45, 60, 90, 130)


def cat(yi, a, b, mu, sd, Ks):
    used = []; lp = -.5 * ((G - mu) / sd) ** 2
    PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    th = mu; out = {}
    for k in range(1, max(Ks) + 1):
        P = P2(a, b, th); I = a ** 2 * P * (1 - P); I[used] = -np.inf
        j = int(np.argmax(I)); used.append(j)
        lp = lp + (np.log(PG[:, j]) if yi[j] else np.log(1 - PG[:, j]))
        w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
        if k in Ks:
            out[k] = (list(used), (w[:, None] * PG).sum(0), th)
    return out


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    Ks = sorted({max(2, int(round(f * N))) for f in FR})
    ncal = int(.75 * n)
    ms = [m for m in MGRID if m < ncal] + [ncal]
    res = {str(m): {str(K): [] for K in Ks} for m in ms}
    rng = np.random.default_rng(0)
    for rep in range(30):
        trn_all, tst = get_split(tag, n, rep)
        for m in ms:
            trn = trn_all[:m]
            a, b, th = fit_2pl(Y[trn])
            mu, sd = float(th.mean()), max(float(th.std()), 1e-3)
            outs = [cat(Y[i], a, b, mu, sd, Ks) for i in tst]
            for K in Ks:
                sc, thv, ys, ps = [], [], [], []
                for i, o in zip(tst, outs):
                    used, pred, t_ = o[K]
                    rest = np.setdiff1d(np.arange(N), used)
                    sc.append((Y[i, used].sum() + pred[rest].sum()) / N); thv.append(t_)
                    ys.append(Y[i, rest]); ps.append(pred[rest])
                sc = np.array(sc); yy = np.concatenate(ys); pp = np.concatenate(ps)
                tau = float(np.mean([kendalltau(full[tst], sc + rng.normal(0, 1e-9, len(sc)))[0] for _ in range(12)]))
                res[str(m)][str(K)].append(dict(mae=float(np.mean(np.abs(sc - full[tst]))), tau=tau,
                                                auc=float(roc_auc_score(yy, pp)) if 0 < yy.mean() < 1 else float("nan")))
        print(f"{tag} rep {rep}", flush=True)
    (RESULTS / f"compress_{tag.replace(':', '')}.json").write_text(
        json.dumps({"N": N, "n_cal": ncal, "Ks": Ks, "ms": ms, "res": res}))


if __name__ == "__main__":
    main(sys.argv[1])
