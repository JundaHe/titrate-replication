"""收缩强度的敏感性：我们的优势是不是挑出来的。

我们的 2PL 拟合对区分度加惩罚 λ·(a−1)² 并截断到 [0.4, 2.5]（method_v1.fit_2pl 固定 λ=10）。这里在同一套 30 次划分上扫：
  λ ∈ {0, 1, 3, 10, 30, 100}，截断 ∈ {开, 关}（关 = 只要求 a ∈ [0.05, 20] 以保数值稳定）
其余不变（最大信息选题、无曝光上限、网格 EAP）。预算 10% / 20%。报 τ 与分数误差，并与 Fluid 官方同预算的 τ 配对比较。
输出 results/sens_shrink_<tag>.json
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau

from budgetcert.core.method_v1 import P2
from budgetcert.core.compare_all import load, fluid
from budgetcert.core.splits import get_split
from budgetcert.prediction.compress import cat

LAMS = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0)
CLIPS = {"clip": (0.4, 2.5), "noclip": (0.05, 20.0)}


def fit_2pl_l(Yt, lam, lo, hi, iters=60):
    """与 method_v1.fit_2pl 相同的交替牛顿步，只把惩罚权重与截断改成参数。"""
    n, N = Yt.shape
    th = np.log((Yt.mean(1) + 1e-2) / (1 - Yt.mean(1) + 1e-2)); p = Yt.mean(0).clip(.01, .99); b = -np.log(p / (1 - p)); a = np.ones(N)
    for _ in range(iters):
        z = a[None, :] * (th[:, None] - b[None, :]); P = 1 / (1 + np.exp(-z)); W = (P * (1 - P)).clip(1e-3)
        th += ((Yt - P) * a[None, :]).sum(1) / ((W * a[None, :] ** 2).sum(1)); th = (th - th.mean()) / th.std()
        b -= ((Yt - P) * a[None, :]).sum(0) / ((W * a[None, :] ** 2).sum(0))
        a += 0.5 * (((Yt - P) * (th[:, None] - b[None, :])).sum(0) - lam * (a - 1.0)) / ((W * (th[:, None] - b[None, :]) ** 2).sum(0) + lam + 1e-6)
        a = a.clip(lo, hi)
    return a, b, th


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    Ks = sorted({max(2, int(round(f * N))) for f in (0.10, 0.20)})
    F = fluid(tag)
    rng = np.random.default_rng(0)
    res = {f"{c}|{l}": {str(K): [] for K in Ks} for c in CLIPS for l in LAMS}
    for rep in range(30):
        trn, tst = get_split(tag, n, rep)
        for c, (lo, hi) in CLIPS.items():
            for l in LAMS:
                a, b, th = fit_2pl_l(Y[trn], l, lo, hi)
                outs = [cat(Y[i], a, b, float(th.mean()), float(th.std()), Ks) for i in tst]
                for K in Ks:
                    thv = np.array([o[K][2] for o in outs])
                    sc = np.array([(Y[i, o[K][0]].sum() + o[K][1][np.setdiff1d(np.arange(N), o[K][0])].sum()) / N for i, o in zip(tst, outs)])
                    tau = float(np.mean([kendalltau(full[tst], thv + rng.normal(0, 1e-9, len(thv)))[0] for _ in range(12)]))
                    res[f"{c}|{l}"][str(K)].append(dict(tau=tau, mae=float(np.mean(np.abs(sc - full[tst]))), amax=float(a.max())))
        print(f"{tag} rep {rep}", flush=True)
    fl = {str(K): F["tau"][f"fluid|{K}"] for K in Ks if F and K in F["ks"]}
    (RESULTS / f"sens_shrink_{tag.replace(':', '')}.json").write_text(
        json.dumps({"Ks": Ks, "res": res, "fluid": fl}))


if __name__ == "__main__":
    main(sys.argv[1])
