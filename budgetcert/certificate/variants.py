"""方法改进的变体评测（IMPROVE_PLAN.md）。与 cert_eval.py 同一套划分、同一 2PL 拟合、同一先验与网格 EAP，只改选题规则。

变体：
  anchor4   A1：前 K0=4 道为所有新 agent 共同的锚题（按"对校准 agent 能力积分的 Fisher 信息"取前 4），之后 MFI 自适应
  panel     A1 对照：全部题都是共同题（同一积分信息排序的前 K 道），即静态设计子集
  postinfo  A2：每步按后验加权 Fisher 信息选题（对当前后验积分，而不是代入点估计）
  recentprior A3：选题同 mfi，新 agent 的先验均值/标准差取按日期最近的 25% 校准 agent（只对 @chrono 有意义）
输出 results/variants/<variant>/<tag>.json：每次划分在 K = 1..min(N,150) 上的 τ（tau_tb，随机打破平局）。
用法：python variants.py <variant> <tag>
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from pathlib import Path
from budgetcert.core.method_v1 import fit_2pl, P2
from budgetcert.certificate.cert_eval import load, load_new, tau_tb, G, ROOT
from budgetcert.core.splits import get_split, n_reps
from budgetcert.certificate import cert_eval

K0 = 4
OUT = RESULTS / "variants"


def replay_var(Y, rows, a, b, mu, sd, N, KMAX, variant, th_cal):
    M = len(rows)
    Qg = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    lg, l1 = np.log(Qg), np.log(1 - Qg)
    Ig = a[None, :] ** 2 * Qg * (1 - Qg)                          # (网格, 题) 的 Fisher 信息
    Qc = P2(a[None, :], b[None, :], th_cal[:, None]); pop = (a[None, :] ** 2 * Qc * (1 - Qc)).sum(0)
    order = np.argsort(-pop)                                        # 按校准 agent 积分信息排序
    used = [[] for _ in range(M)]; th = [mu] * M
    ll = np.tile(-.5 * ((G - mu) / sd) ** 2, (M, 1))
    out = {}
    for K in range(1, KMAX + 1):
        for i in range(M):
            if variant == "panel" or (variant == "anchor4" and K <= K0):
                j = int(order[K - 1])
            else:
                free = np.setdiff1d(np.arange(N), used[i])
                if variant == "postinfo":
                    w = np.exp(ll[i] - ll[i].max()); w /= w.sum()
                    I = w @ Ig[:, free]
                else:
                    Q = P2(a[free], b[free], th[i]); I = a[free] ** 2 * Q * (1 - Q)
                j = int(free[np.argmax(I)])
            used[i].append(j)
            y = Y[rows[i], j]
            ll[i] += y * lg[:, j] + (1 - y) * l1[:, j]
            w = np.exp(ll[i] - ll[i].max()); w /= w.sum()
            th[i] = float((w * G).sum())
        out[K] = np.array(th)
    return out


def main(variant, tag):
    cert_eval.TAG = tag
    Y0, full = load(tag); n, N = Y0.shape; KMAX = min(N, 150)
    YN = load_new(tag)
    rows = []
    for rep in range(n_reps(tag)):
        rng = np.random.default_rng(555 + rep)
        trn, tst = get_split(tag, n, rep)
        Y = Y0.copy()
        if YN is not None:
            Y[tst] = YN[tst]
        a, b, th_tr = fit_2pl(Y[trn])
        mu, sd = float(th_tr.mean()), float(th_tr.std())
        if variant == "recentprior":             # @chrono 的 trn 已按日期排序
            rec_ = th_tr[-max(3, len(trn) // 4):]; mu, sd = float(rec_.mean()), float(rec_.std())
        te = replay_var(Y, tst, a, b, mu, sd, N, KMAX, variant, th_tr)
        rows.append({"rep": rep, "tau": [tau_tb(full[tst], te[K], rng) for K in range(1, KMAX + 1)]})
        print(f"{variant} {tag} rep {rep}", flush=True)
    (OUT / variant).mkdir(parents=True, exist_ok=True)
    (OUT / variant / f"{tag.replace(':', '')}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
