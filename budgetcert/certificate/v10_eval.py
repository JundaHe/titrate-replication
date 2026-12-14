"""G1：收缩强度 λ 由校准 agent 内部选（对数损失最小），其余流程与现方法相同。
输出 results/v10/<tag>.json，格式与 v9_eval 相同，另记每次划分选中的 λ。
用法：python v10_eval.py <tag>
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from pathlib import Path
from budgetcert.core.method_v1 import P2
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.certificate.cert_eval import load, load_new, tau_tb, ROOT
from budgetcert.prediction.predict_unseen import metrics
from budgetcert.core.splits import get_split, n_reps
from budgetcert.certificate.v9_eval import path, G

LAMS = (1.0, 3.0, 10.0, 30.0, 100.0)


def inner_pick(Y, trn, K, rep):
    """内部 3 次切分，选未做题预测对数损失最小的 λ。"""
    N = Y.shape[1]; tot = {l: [] for l in LAMS}
    for j in range(3):
        q = np.random.default_rng(7000 + 10 * rep + j).permutation(len(trn)); nB = max(3, len(trn) // 4)
        A, B = trn[q[nB:]], trn[q[:nB]]
        for l in LAMS:
            a, b, th = fit_2pl_lam(Y[A], l)
            PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
            mu, sd = float(th.mean()), float(th.std())
            for i in B:
                used, _, pp = path(Y[i], a, b, mu, sd, K, PG)[K]
                rest = np.setdiff1d(np.arange(N), used); pr = np.clip(pp[rest], 1e-6, 1 - 1e-6); y = Y[i, rest]
                tot[l].append(float(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr))))
    return min(LAMS, key=lambda l: np.mean(tot[l]))


def main(tag):
    Y0, full = load(tag); n, N = Y0.shape; YN = load_new(tag)
    Ks = sorted({max(4, round(.1 * N)), round(.2 * N)})
    rows = []
    for rep in range(n_reps(tag)):
        rng = np.random.default_rng(555 + rep)
        trn, tst = get_split(tag, n, rep)
        Y = Y0.copy()
        if YN is not None:
            Y[tst] = YN[tst]
        lam = inner_pick(Y, trn, Ks[0], rep)
        a, b, th_tr = fit_2pl_lam(Y[trn], lam)
        PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
        mu, sd = float(th_tr.mean()), float(th_tr.std())
        paths = [path(Y[i], a, b, mu, sd, max(Ks), PG) for i in tst]
        rec = {"rep": rep, "lam": lam, "K": {}}
        for K in Ks:
            th = np.array([p[K][1] for p in paths]); ys, ps, e_post = [], [], []
            for i, p in zip(tst, paths):
                used, t, pp = p[K]; rest = np.setdiff1d(np.arange(N), used)
                e_post.append(abs((Y[i, used].sum() + pp[rest].sum()) / N - full[i]))
                ys.append(Y[i, rest]); ps.append(pp[rest])
            m = metrics(np.concatenate(ys), np.concatenate(ps))
            rec["K"][str(K)] = dict(tau=tau_tb(full[tst], th, rng), mae_post=float(np.mean(e_post)),
                                    **{k: m[k] for k in ("acc", "auc", "brier", "ece")})
        rows.append(rec); print(f"v10 {tag} rep {rep} λ={lam}", flush=True)
    d = RESULTS / "v10"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag.replace(':', '')}.json").write_text(json.dumps({"Ks": Ks, "rows": rows}))


if __name__ == "__main__":
    main(sys.argv[1])
