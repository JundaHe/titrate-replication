"""把 ATLAS 加进实验 7（预测没做过的题）。只用 ATLAS 官方输出，不重写它的任何步骤：
  题目参数  官方 01/02 拟合的 3PL（ours/irt_item_parameters_combined.csv，mirt 参数化 P = g + (u−g)/(1+exp(−(a1·θ + d)))）
  选题与能力  官方 03 的完整出题路径（ours/atlas_ours_random/selected_items_0/<agent>_items.csv，第 K 行的 theta 即做完 K 题后的能力）
  预测     没做过的题 j：P_j(θ_K)。官方清洗删掉的题（已有 agent 全对/全错）按其清洗规则预测为 1/0。
  官方 03 跳过的新 agent（全对或全错）：预测等于其真实结果（偏向 ATLAS，与分数比较的处理一致）。
题目编号：官方数据 CSV 的列名为 1..N（atlas_official.write_csv），参数文件里 X<k> 即原题 k−1。
与 predict_unseen 的我们的方法按划分配对（同一套划分、同一预算 K = 10% / 20%）。
用法：python unseen_atlas.py <tag>；输出 results/unseen_atlas_<tag>.json
"""
from budgetcert.paths import RESULTS, WORK
import sys, json
import numpy as np
import pandas as pd
from pathlib import Path
from budgetcert.core.compare_all import load, ROOT
from budgetcert.prediction.predict_unseen import metrics, FR
from budgetcert.core.splits import get_split, n_reps


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    Ks = sorted({max(2, int(round(f * N))) for f in FR})
    names = [f"a{i:03d}" for i in range(n)]
    out = {str(K): {} for K in Ks}
    for rep in range(n_reps(tag)):
        W = WORK / f"atlas_work/{tag.replace(':', '')}_r{rep:02d}"
        sel0 = W / "ours/atlas_ours_random/selected_items_0"
        if not sel0.exists():
            continue
        trn, tst = get_split(tag, n, rep)
        P = pd.read_csv(W / "ours/irt_item_parameters_combined.csv", index_col=0)
        a1 = np.zeros(N); d = np.zeros(N); g = np.zeros(N); u = np.ones(N); have = np.zeros(N, bool)
        for x, row in P.iterrows():
            j = int(str(x)[1:]) - 1; a1[j], d[j], g[j], u[j] = row["a1"], row["d"], row["g"], row["u"]; have[j] = True
        const = np.where(Y[trn].mean(0) == 1, 1.0, 0.0)
        pool = {K: ([], []) for K in Ks}
        for i in tst:
            f = sel0 / f"{names[i]}_items.csv"
            for K in Ks:
                if f.exists():
                    it = pd.read_csv(f).head(K)
                    used = [int(str(x)[1:]) - 1 for x in it["item_id"]]; th = float(it["theta"].iloc[-1])
                    p = np.where(have, g + (u - g) / (1 + np.exp(-(a1 * th + d))), const)
                else:
                    used = []; p = np.full(N, float(full[i]))
                rest = np.setdiff1d(np.arange(N), used)
                pool[K][0].append(Y[i, rest]); pool[K][1].append(p[rest])
        for K in Ks:
            out[str(K)][rep] = metrics(np.concatenate(pool[K][0]), np.concatenate(pool[K][1]))
        print(f"{tag} rep {rep}", flush=True)
    # 与我们的方法配对
    f_ = RESULTS / f"predict_unseen_v10_{tag.replace(':', '')}.json"
    if not f_.exists():
        f_ = RESULTS / f"predict_unseen_{tag.replace(':', '')}.json"
    ours = json.loads(f_.read_text())
    summ = {}
    for K in Ks:
        reps = sorted(out[str(K)])
        o = ours["per_split"][str(K)]["ours"]; fl = ours["per_split"][str(K)]["fluid"]
        summ[str(K)] = {}
        for m in ("acc", "auc", "brier", "ece"):
            A = np.array([out[str(K)][r][m] for r in reps]); O = np.array([o[r][m] for r in reps]); F = np.array([fl[r][m] for r in reps])
            dd = O - A; gg = np.random.default_rng(0)
            bs = [dd[gg.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
            summ[str(K)][m] = dict(ours=float(O.mean()), atlas=float(A.mean()), fluid=float(F.mean()), diff=float(dd.mean()),
                                   lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(reps))
        print(f"{tag} K={K} ({len(reps)} 次划分): " + "  ".join(
            f"{m} 我们 {v['ours']:.3f} ATLAS {v['atlas']:.3f} Fluid {v['fluid']:.3f} 差 {v['diff']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]" for m, v in summ[str(K)].items()))
    (RESULTS / f"unseen_atlas_{tag.replace(':', '')}.json").write_text(json.dumps({"per_split": out, "summary": summ}))


if __name__ == "__main__":
    main(sys.argv[1])
