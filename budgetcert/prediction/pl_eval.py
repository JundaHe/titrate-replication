"""K1 评测：2PL / 3PL / 4PL / cv（内部验证选形式）在同一估计方式、同一选题、同一口径下的比较。
选题用各自模型的 Fisher 信息 I = (dP/dθ)²/(P(1−P))，dP/dθ = (u−g)·a·S(1−S)。
用法：python pl_eval.py <tag>；输出 results/pl/<tag>.json
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from pathlib import Path
from budgetcert.core.method_pl import fit_pl
from budgetcert.certificate.cert_eval import load, load_new, tau_tb, ROOT
from budgetcert.prediction.predict_unseen import metrics
from budgetcert.core.splits import get_split, n_reps

G = np.linspace(-4, 4, 161)
FORMS = ("2pl", "3pl", "4pl")


def grids(a, b, g, u):
    S = 1 / (1 + np.exp(-a[None, :] * (G[:, None] - b[None, :])))
    P = (g[None, :] + (u - g)[None, :] * S).clip(1e-6, 1 - 1e-6)
    I = ((u - g)[None, :] * a[None, :] * S * (1 - S)) ** 2 / (P * (1 - P))
    return P, I


def path(yi, PG, IG, mu, sd, Kmax):
    N = PG.shape[1]; used = []; lp = -.5 * ((G - mu) / sd) ** 2; out = {}
    th_i = int(np.argmin(np.abs(G - mu)))
    for k in range(1, Kmax + 1):
        I = IG[th_i].copy(); I[used] = -np.inf
        j = int(np.argmax(I)); used.append(j)
        lp = lp + (np.log(PG[:, j]) if yi[j] else np.log(1 - PG[:, j]))
        w = np.exp(lp - lp.max()); w /= w.sum()
        th = float((w * G).sum()); th_i = int(np.argmin(np.abs(G - th)))
        out[k] = (list(used), th, (w[:, None] * PG).sum(0))
    return out


def main(tag):
    Y0, full = load(tag); n, N = Y0.shape; YN = load_new(tag)
    Ks = sorted(set(range(4, 10)) | {max(4, round(.1 * N)), round(.2 * N)})
    rows = []
    for rep in range(n_reps(tag)):
        rng = np.random.default_rng(555 + rep)
        trn, tst = get_split(tag, n, rep)
        Y = Y0.copy()
        if YN is not None:
            Y[tst] = YN[tst]
        # 内部验证选形式（只用校准 agent）
        inner = {f: [] for f in FORMS}
        for j in range(3):
            q = np.random.default_rng(7900 + 10 * rep + j).permutation(len(trn)); nB = max(3, len(trn) // 4)
            A, B = trn[q[nB:]], trn[q[:nB]]
            if len(A) < 6:
                continue
            for f in FORMS:
                a, b, g, u, th = fit_pl(Y[A], f)
                PG, IG = grids(a, b, g, u); mu, sd = float(th.mean()), float(th.std())
                for i in B:
                    used, _, pp = path(Y[i], PG, IG, mu, sd, Ks[0])[Ks[0]]
                    rest = np.setdiff1d(np.arange(N), used); pr = np.clip(pp[rest], 1e-6, 1 - 1e-6); y = Y[i, rest]
                    inner[f].append(float(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr))))
        cvf = min(FORMS, key=lambda f: np.mean(inner[f]) if inner[f] else 9e9)
        rec = {"rep": rep, "cv_form": cvf, "K": {}}
        pth = {}
        for f in FORMS:
            a, b, g, u, th = fit_pl(Y[trn], f)
            PG, IG = grids(a, b, g, u); mu, sd = float(th.mean()), float(th.std())
            pth[f] = ([path(Y[i], PG, IG, mu, sd, max(Ks)) for i in tst], g, u)
        for K in Ks:
            cell = {}
            for f in FORMS:
                ps_, g_, u_ = pth[f]
                th = np.array([p[K][1] for p in ps_]); ys, prs, e = [], [], []
                for i, p in zip(tst, ps_):
                    used, t, pp = p[K]; rest = np.setdiff1d(np.arange(N), used)
                    e.append(abs((Y[i, used].sum() + pp[rest].sum()) / N - full[i]))
                    ys.append(Y[i, rest]); prs.append(pp[rest])
                m = metrics(np.concatenate(ys), np.concatenate(prs))
                cell[f] = dict(tau=tau_tb(full[tst], th, rng), mae=float(np.mean(e)), **{k: m[k] for k in ("acc", "brier", "ece")})
            cell["cv"] = cell[cvf]
            rec["K"][str(K)] = cell
        rec["n_g"] = int((pth["4pl"][1] > 0.01).sum()); rec["n_u"] = int((pth["4pl"][2] < 0.99).sum())
        rows.append(rec)
        print(f"pl {tag} rep {rep}: cv 选 {cvf} | g>0.01 的题 {rec['n_g']} u<0.99 的题 {rec['n_u']}", flush=True)
    d = RESULTS / "pl"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag.replace(':', '')}.json").write_text(json.dumps({"Ks": Ks, "rows": rows}))


if __name__ == "__main__":
    main(sys.argv[1])
