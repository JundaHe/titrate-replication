"""v9 候选的统一评测：同一套划分、同一自适应选题（MFI + 网格 EAP，无曝光上限），只换题目校准（FIT）。
每次划分、每个预算 K 记录（主指标在前）：
  mae_plug / mae_post  全题库通过率的预测误差（已做题实测 + 未做题的预测；plug = 代入 θ 点估计，post = 对 θ 后验积分）
  acc / auc / brier / ece  未做题的逐题预测（后验预测概率），对该划分所有新 agent 汇总
  tau                  新 agent 之间的 Kendall τ（θ 排序，随机打破平局，与 cert_eval 同口径）
K = 4..9、题库的 10% 与 20%。
用法：python v9_eval.py <fit: jml|mml> <tag>；输出 results/v9/<fit>/<tag>.json
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from pathlib import Path
from budgetcert.core.method_v1 import fit_2pl, P2
from budgetcert.core.method_v9 import fit_2pl_mml
from budgetcert.certificate.cert_eval import load, load_new, tau_tb, ROOT
from budgetcert.prediction.predict_unseen import metrics
from budgetcert.core.splits import get_split, n_reps

G = np.linspace(-4, 4, 161)
FITS = {"jml": fit_2pl, "mml": fit_2pl_mml, "mmlpop": fit_2pl_mml}
# mmlpop：修正 mml 的不一致——新 agent 的先验应取模型拟合出的能力分布 N(0, 1)，而不是校准 agent EAP 的离散度
# （EAP 向均值收缩，离散度偏小，Lite 上只有 0.79）。JML 每步把 θ 标准化，等价于先验 N(0, 1)，两者由此一致。


def path(yi, a, b, mu, sd, Kmax, PG):
    used = []; lp = -.5 * ((G - mu) / sd) ** 2; th = mu; out = {}
    for k in range(1, Kmax + 1):
        P = P2(a, b, th); I = a ** 2 * P * (1 - P); I[used] = -np.inf
        j = int(np.argmax(I)); used.append(j)
        lp = lp + (np.log(PG[:, j]) if yi[j] else np.log(1 - PG[:, j]))
        w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
        out[k] = (list(used), th, (w[:, None] * PG).sum(0))
    return out


def main(fit, tag):
    Y0, full = load(tag); n, N = Y0.shape; YN = load_new(tag)
    Ks = sorted(set(range(4, 10)) | {max(4, round(.1 * N)), round(.2 * N)})
    rows = []
    for rep in range(n_reps(tag)):
        rng = np.random.default_rng(555 + rep)
        trn, tst = get_split(tag, n, rep)
        Y = Y0.copy()
        if YN is not None:
            Y[tst] = YN[tst]
        a, b, th_tr = FITS[fit](Y[trn])
        PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
        mu, sd = (0.0, 1.0) if fit == "mmlpop" else (float(th_tr.mean()), float(th_tr.std()))
        paths = [path(Y[i], a, b, mu, sd, max(Ks), PG) for i in tst]
        rec = {"rep": rep, "K": {}}
        for K in Ks:
            th = np.array([p[K][1] for p in paths]); ys, ps, e_plug, e_post = [], [], [], []
            for i, p in zip(tst, paths):
                used, t, pp = p[K]; rest = np.setdiff1d(np.arange(N), used); obs = Y[i, used].sum()
                e_plug.append(abs((obs + P2(a[rest], b[rest], t).sum()) / N - full[i]))
                e_post.append(abs((obs + pp[rest].sum()) / N - full[i]))
                ys.append(Y[i, rest]); ps.append(pp[rest])
            m = metrics(np.concatenate(ys), np.concatenate(ps))
            rec["K"][str(K)] = dict(tau=tau_tb(full[tst], th, rng), mae_plug=float(np.mean(e_plug)), mae_post=float(np.mean(e_post)),
                                    **{k: m[k] for k in ("acc", "auc", "brier", "ece")})
        rows.append(rec)
        print(f"{fit} {tag} rep {rep}", flush=True)
    d = RESULTS / f"v9/{fit}"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag.replace(':', '')}.json").write_text(json.dumps({"Ks": Ks, "rows": rows}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
