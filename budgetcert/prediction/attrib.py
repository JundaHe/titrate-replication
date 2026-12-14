"""为什么同一家族的方法里我们更好：逐个换零件的消融。

从我们的方法出发（自己拟合的收缩 2PL 题目参数 + 最大信息选题 + 网格 EAP + 已有 agent 的能力先验，不限曝光），
每次只把一个零件换成 baseline 的做法，看 τ 掉多少。所有 baseline 零件都用其官方产物：
  题目参数  Fluid：官方 irt/fit_irt_model.py 在同一划分上拟合的 (a, b)（fluid_official.py 已存于 irt/params/<tag>_rXX.csv）
            ATLAS：官方 01/02 脚本在同一划分上拟合的 3PL 参数（atlas_work/<tag>_rXX/ours/irt_item_parameters_combined.csv）
  估计器    Fluid 官方 estimators.ability_estimate（MAP，先验 N(0,1)，θ ∈ [−4, 4]），起点 = 已有 agent 能力均值（同其实验脚本）
  选题      ATLAS 的 randomesque：在信息量最高的 5 道题里随机选一道（catR 的做法，本质是曝光控制）
变体：
  ours            我们的参数 + EAP + 先验 N(mean, sd)（我们的能力尺度已标准化，即 N(0,1)）
  fluid_items     换成 Fluid 的参数（EAP，先验取 Fluid 尺度下已有 agent 能力的均值与标准差）
  map             换成 Fluid 的 MAP 估计器（我们的参数）
  fluid_items_map Fluid 的参数 + Fluid 的 MAP：应当复现 Fluid 官方结果（核对用）
  randomesque     我们的方法，但选题改成前 5 名里随机
  atlas_items     换成 ATLAS 的 3PL 参数（EAP，先验 N(0,1)）
预算 10% 与 20%。输出 results/attrib_<tag>.json。
"""
from budgetcert.paths import RESULTS, WORK, EXTERNAL
import sys, json
import numpy as np
import pandas as pd
from pathlib import Path

from budgetcert.core.method_v1 import fit_2pl
from budgetcert.core.compare_all import load, tau, ROOT
FB = EXTERNAL / "fluid-benchmarking"
sys.path.insert(0, str(FB))
from fluid_benchmarking import estimators, evaluation      # 官方代码

G = np.linspace(-4, 4, 161)
FR = (0.10, 0.20)


def P3(a, d, g, u, th):
    return g + (u - g) / (1 + np.exp(-(a * th + d)))


def run_cat(Y_i, prob, info, K_list, est, prior, pick, rng):
    """单个新 agent 的自适应施测。prob(θ)->(N,) 概率；info(θ)->(N,) Fisher 信息。返回各预算下的能力估计。"""
    N = len(Y_i); used = np.zeros(N, bool); items, ys = [], []
    mu, sd = prior
    lp = -.5 * ((G - mu) / sd) ** 2
    PG = np.clip(np.array([prob(g) for g in G]), 1e-6, 1 - 1e-6)       # (161, N)
    th = mu; out = {}
    for k in range(1, max(K_list) + 1):
        I = np.where(used, -np.inf, info(th))
        j = pick(I, rng)
        used[j] = True; items.append(j); ys.append(Y_i[j])
        lp = lp + (np.log(PG[:, j]) if Y_i[j] else np.log(1 - PG[:, j]))
        if est == "eap":
            w = np.exp(lp - lp.max()); th = float((w * G).sum() / w.sum())
        else:
            th = est(np.array(items), np.array(ys))
        if k in K_list:
            out[k] = th
    return out


def mfi(I, rng):
    return int(np.argmax(I))


def randomesque(I, rng, n=5):
    top = np.argsort(-I)[:n]
    top = top[np.isfinite(I[top])]
    return int(rng.choice(top))


def _resp(N, it, ys):
    r = np.full(N, np.nan); r[np.array(it)] = np.array(ys, float); return r


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    Ks = sorted({max(2, int(round(f * N))) for f in FR})
    V = ("ours", "fluid_items", "map", "fluid_items_map", "randomesque", "atlas_items")
    taus = {v: {K: [] for K in Ks} for v in V}
    p2 = lambda A, B: (lambda t: 1 / (1 + np.exp(-A * (t - B))))
    i2 = lambda A, B: (lambda t: A ** 2 * p2(A, B)(t) * (1 - p2(A, B)(t)))
    for rep in range(30):
        rng = np.random.default_rng(900 + rep)
        pm = np.random.default_rng(20000 + rep).permutation(n); trn, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
        a, b, th_tr = fit_2pl(Y[trn])
        pr_ours = (float(th_tr.mean()), float(th_tr.std()))
        F = None
        fp = FB / f"irt/params/{tag.replace(':', '')}_r{rep:02d}.csv"
        if fp.exists():
            df = pd.read_csv(fp, index_col=0)
            F = np.zeros((N, 2)); F[:, 0] = 1.0
            for iid, (fa, fb) in zip(df.index, df[["a", "b"]].to_numpy()):
                F[int(str(iid).split("_")[1])] = (fa, fb)
            thF = np.array([evaluation.full_ability(Y[i], F, "map") for i in trn])
            pr_F = (float(thF.mean()), float(thF.std()))
        A3 = None
        ap = WORK / f"atlas_work/{tag.replace(':', '')}_r{rep:02d}/ours/irt_item_parameters_combined.csv"
        if ap.exists():
            q = pd.read_csv(ap)
            keep = np.where(Y[trn].min(0) != Y[trn].max(0))[0]
            if len(q) == len(keep):
                A3 = dict(a=np.zeros(N), d=np.full(N, -50.0), g=np.zeros(N), u=np.ones(N))
                for c, col in (("a", "a1"), ("d", "d"), ("g", "g"), ("u", "u")):
                    A3[c][keep] = q[col].to_numpy()
        est = {v: {K: [] for K in Ks} for v in V}
        for i in tst:
            yi = Y[i]
            runs = [("ours", p2(a, b), i2(a, b), "eap", pr_ours, mfi),
                    ("map", p2(a, b), i2(a, b), lambda it, ys: estimators.ability_estimate(_resp(N, it, ys), np.c_[a, b], "map"), pr_ours, mfi),
                    ("randomesque", p2(a, b), i2(a, b), "eap", pr_ours, randomesque)]
            if F is not None:
                runs += [("fluid_items", p2(F[:, 0], F[:, 1]), i2(F[:, 0], F[:, 1]), "eap", pr_F, mfi),
                         ("fluid_items_map", p2(F[:, 0], F[:, 1]), i2(F[:, 0], F[:, 1]),
                          lambda it, ys: estimators.ability_estimate(_resp(N, it, ys), F, "map"), (pr_F[0], 1.0), mfi)]
            if A3 is not None:
                pr3 = lambda t: P3(A3["a"], A3["d"], A3["g"], A3["u"], t)
                def in3(t):
                    P = np.clip(pr3(t), 1e-9, 1 - 1e-9); g, u = A3["g"], A3["u"]
                    return A3["a"] ** 2 * (P - g) ** 2 * (u - P) ** 2 / ((u - g) ** 2 * P * (1 - P))
                runs += [("atlas_items", pr3, in3, "eap", (0.0, 1.0), mfi)]
            for v, pf, inf, e, pr, pk in runs:
                out = run_cat(yi, pf, inf, Ks, e, pr, pk, rng)
                for K in Ks:
                    est[v][K].append(out[K])
        for v in V:
            for K in Ks:
                if len(est[v][K]) == len(tst):
                    taus[v][K].append(tau(full[tst], np.array(est[v][K])))
        print(f"{tag} rep {rep}", flush=True)
    Path(RESULTS / f"attrib_{tag.replace(':', '')}.json").write_text(json.dumps(
        {v: {str(K): taus[v][K] for K in Ks} for v in V}))


if __name__ == "__main__":
    main(sys.argv[1])
