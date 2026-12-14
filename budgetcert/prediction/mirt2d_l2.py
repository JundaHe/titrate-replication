"""M2b: the two-dimensional 2PL of mirt2d.py with its own shrinkage for the second loading, chosen by internal validation.

mirt2d.py shrinks the second loading a2 toward 0 with the same penalty λ that pulls a1 toward 1. Here a2 gets a separate
penalty λ2 ∈ {λ, 3λ, 10λ, ∞}, where λ2 = ∞ fixes a2 = 0 and is the one-dimensional model. λ2 is chosen per split by the
same kind of internal validation that chooses λ: three random splits of the calibration agents, fit on 75%, and on the
held-out 25% estimate (θ1, θ2) from the even-numbered tasks on the 41×41 grid and score the log loss on the
odd-numbered tasks. The candidate with the lowest held-out log loss is used to administer and score the new agents,
exactly as in mirt2d.py; the 1D control is unchanged. So the second dimension is kept only where the calibration pool
supports it.

Output: results/mirt2d_l2/<tag>.json (per-split predictions of the tuned 2D arm, the fixed-λ2 2D arm of mirt2d.py and
the 1D control at 10% and 20%; the chosen λ2 per split). Usage: python -m budgetcert.prediction.mirt2d_l2 <tag>
"""
import sys, json
import numpy as np
from budgetcert.paths import RESULTS
from budgetcert.core.compare_all import load
from budgetcert.core.splits import get_split, n_reps
from budgetcert.core.fit_auto import pick_lambda
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.prediction.mirt2d import administer, GG, sig

import os
SEL = os.environ.get("MIRT_SEL", "logloss")      # logloss: held-out log loss (default); mae: held-out score error from a random 10% subset
OUT = RESULTS / ("mirt2d_l2" + ("_mae" if SEL == "mae" else "")); OUT.mkdir(parents=True, exist_ok=True)
MULT = (1.0, 3.0, 10.0, np.inf)


def fit_2d(Yt, lam, lam2, iters=80):
    """mirt2d.fit_2d with a separate penalty lam2 on a2; lam2 = inf returns the 1D fit with a2 = 0."""
    n, N = Yt.shape
    a1, b, t1 = fit_2pl_lam(Yt, lam)
    if not np.isfinite(lam2):
        return a1, np.zeros(N), b, np.c_[t1, np.zeros(n)]
    a2 = np.zeros(N); t2 = np.random.default_rng(0).normal(0, 0.1, n)
    for _ in range(iters):
        z = a1[None, :] * (t1[:, None] - b[None, :]) + a2[None, :] * t2[:, None]
        P = sig(z); R = Yt - P; W = (P * (1 - P)).clip(1e-3)
        t1 += (R * a1[None, :]).sum(1) / ((W * a1[None, :] ** 2).sum(1))
        t2 += (R * a2[None, :]).sum(1) / ((W * a2[None, :] ** 2).sum(1) + 1.0)
        t1 = (t1 - t1.mean()) / t1.std()
        t2 = t2 - t2.mean(); t2 -= (t2 @ t1) / (t1 @ t1) * t1; t2 /= max(t2.std(), 1e-6)
        z = a1[None, :] * (t1[:, None] - b[None, :]) + a2[None, :] * t2[:, None]
        P = sig(z); R = Yt - P; W = (P * (1 - P)).clip(1e-3)
        b -= (R * a1[None, :]).sum(0) / ((W * a1[None, :] ** 2).sum(0))
        d1 = t1[:, None] - b[None, :]
        a1 += 0.5 * ((R * d1).sum(0) - lam * (a1 - 1.0)) / ((W * d1 ** 2).sum(0) + lam)
        a2 += 0.5 * ((R * t2[:, None]).sum(0) - lam2 * a2) / ((W * t2[:, None] ** 2).sum(0) + lam2)
        a1 = a1.clip(0.4, 2.5); a2 = a2.clip(-1.5, 1.5)
    return a1, a2, b, np.c_[t1, t2]


def heldout_logloss(Yh, a1, a2, b, mu, cov):
    """Held-out agents: posterior on the grid from even tasks, log loss on odd tasks (mean per response)."""
    N = Yh.shape[1]; ev, od = np.arange(0, N, 2), np.arange(1, N, 2)
    A = np.c_[a1, a2]
    Z = (GG[:, None, 0] - b[None, :]) * A[None, :, 0] + GG[:, None, 1] * A[None, :, 1]
    Q = np.clip(sig(Z), 1e-6, 1 - 1e-6); lg, l1 = np.log(Q), np.log(1 - Q)
    icov = np.linalg.inv(cov + 1e-6 * np.eye(2)); d = GG - mu[None, :]
    lp = -0.5 * np.einsum("gi,ij,gj->g", d, icov, d)
    tot = 0.0; cnt = 0
    for y in Yh:
        ll = lp + y[ev] @ lg[:, ev].T + (1 - y[ev]) @ l1[:, ev].T
        w = np.exp(ll - ll.max()); w /= w.sum()
        pod = w @ Q[:, od]
        tot += float((y[od] * np.log(pod) + (1 - y[od]) * np.log(1 - pod)).sum()); cnt += len(od)
    return -tot / cnt


def heldout_mae(Yh, a1, a2, b, mu, cov, rng):
    """Held-out agents: posterior from a random 10% of the tasks, error of the predicted full-bank score."""
    N = Yh.shape[1]; K = max(2, int(round(0.1 * N)))
    A = np.c_[a1, a2]
    Z = (GG[:, None, 0] - b[None, :]) * A[None, :, 0] + GG[:, None, 1] * A[None, :, 1]
    Q = np.clip(sig(Z), 1e-6, 1 - 1e-6); lg, l1 = np.log(Q), np.log(1 - Q)
    icov = np.linalg.inv(cov + 1e-6 * np.eye(2)); d = GG - mu[None, :]
    lp = -0.5 * np.einsum("gi,ij,gj->g", d, icov, d)
    errs = []
    for y in Yh:
        u = rng.choice(N, K, replace=False); rest = np.setdiff1d(np.arange(N), u)
        ll = lp + y[u] @ lg[:, u].T + (1 - y[u]) @ l1[:, u].T
        w = np.exp(ll - ll.max()); w /= w.sum(); th = w @ GG
        p = sig((th[0] - b[rest]) * A[rest, 0] + th[1] * A[rest, 1])
        errs.append(abs((y[u].sum() + p.sum()) / N - y.mean()))
    return float(np.mean(errs))


def pick_lam2(Yt, lam, rep):
    scores = {m: [] for m in MULT}
    n = Yt.shape[0]
    for j in range(3):
        q = np.random.default_rng(9700 + 100 * rep + j).permutation(n); nB = max(4, n // 4)
        A, B = q[nB:], q[:nB]
        if len(A) < 8:
            continue
        for m in MULT:
            a1, a2, b, th = fit_2d(Yt[A], lam, lam * m if np.isfinite(m) else np.inf)
            cov = np.cov(th.T) if np.isfinite(m) else np.diag([th[:, 0].var(), 1.0])
            if SEL == "mae":
                scores[m].append(heldout_mae(Yt[B], a1, a2, b, th.mean(0), cov, np.random.default_rng(9800 + 100 * rep + j)))
            else:
                scores[m].append(heldout_logloss(Yt[B], a1, a2, b, th.mean(0), cov))
    means = {m: float(np.mean(v)) if v else np.inf for m, v in scores.items()}
    if all(not np.isfinite(v) for v in means.values()):
        return np.inf, means
    return min(means, key=means.get), means


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    Ks = sorted({max(2, int(round(f * N))) for f in (0.10, 0.20)})
    rows = []
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        lam = pick_lambda(Y, trn, rep, full=full)
        m2, means = pick_lam2(Y[trn], lam, rep)
        lam2 = lam * m2 if np.isfinite(m2) else np.inf
        fits = {"2d_tuned": fit_2d(Y[trn], lam, lam2), "2d_fixed": fit_2d(Y[trn], lam, lam)}
        a1d, b1d, t1d = fit_2pl_lam(Y[trn], lam)
        rec = {"rep": rep, "lam": float(lam), "lam2_mult": (None if not np.isfinite(m2) else float(m2)),
               "val_logloss": {("inf" if not np.isfinite(k) else str(k)): v for k, v in means.items()},
               "truth": full[tst].tolist(), "K": {}}
        arms = {}
        for name, (a1, a2, b, th) in fits.items():
            two_d = bool(np.abs(a2).max() > 0)
            cov = np.cov(th.T) if two_d else np.diag([th[:, 0].var(), 1.0])
            arms[name] = (administer(Y, tst, a1, a2, b, th.mean(0), cov, N, Ks, 40000 + rep, two_d), (a1, a2, b))
        arms["1d"] = (administer(Y, tst, a1d, np.zeros(N), b1d, np.array([t1d.mean(), 0.0]), np.diag([t1d.var(), 1.0]),
                                 N, Ks, 40000 + rep, False), (a1d, np.zeros(N), b1d))
        for K in Ks:
            rec["K"][str(K)] = {}
            for name, (adm, (A1, A2, B)) in arms.items():
                th_hat, used = adm[K]
                mix = []
                for i, ag in enumerate(tst):
                    u = np.array(used[i]); rest = np.setdiff1d(np.arange(N), u)
                    p = sig((th_hat[i, 0] - B[rest]) * A1[rest] + th_hat[i, 1] * A2[rest])
                    mix.append(float((Y[ag, u].sum() + p.sum()) / N))
                rec["K"][str(K)][name] = mix
        rows.append(rec)
        print(f"{tag} rep {rep}: λ={lam:g} λ2×={rec['lam2_mult']} " + "  ".join(
            f"K={K}: " + "/".join(f"{nm} {100*np.mean(np.abs(np.array(rec['K'][str(K)][nm]) - full[tst])):.2f}" for nm in ("2d_tuned", "2d_fixed", "1d"))
            for K in Ks), flush=True)
        (OUT / f"{tag.replace(':', '')}.json").write_text(json.dumps({"N": N, "Ks": Ks, "rows": rows}))


if __name__ == "__main__":
    main(sys.argv[1])
