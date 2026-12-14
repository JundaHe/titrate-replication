"""M2 (pre-registered 2026-09-14): a two-dimensional compensatory 2PL against the one-dimensional model.

  logit p_ij = a1_j (θ1_i − b_j) + a2_j θ2_i,   θ1, θ2 standardised and orthogonalised on the calibration agents.
Fitting mirrors method_v10.fit_2pl_lam (alternating MAP updates); a1 is shrunk toward 1 with the split's λ_pred and a2
toward 0 with the same λ, so the model collapses to the 1D fit when the data do not support a second dimension.
Administration: posterior on a 41×41 grid with a Gaussian prior from the calibration abilities; task selection by
D-optimality on the accumulated Fisher information at the posterior mean; score = observed outcomes on the administered
tasks + p(θ̂) on the rest.  The 1D control in this script uses the same λ_pred, the same maximum-information rule and
the same splits, so the only difference is the second dimension.

Output: results/mirt2d/<tag>.json with per-split predictions of both arms at 10% and 20% of the bank.
Usage: python -m budgetcert.prediction.mirt2d <tag>      tag ∈ indep_verified indep_lite hal:corebench_hard hal:taubench_airline
"""
import sys, json
import numpy as np
from budgetcert.paths import RESULTS
from budgetcert.core.compare_all import load
from budgetcert.core.splits import get_split, n_reps
from budgetcert.core.fit_auto import pick_lambda
from budgetcert.core.method_v10 import fit_2pl_lam

OUT = RESULTS / "mirt2d"; OUT.mkdir(parents=True, exist_ok=True)
G1 = np.linspace(-4, 4, 41)
GG = np.array([(u, v) for u in G1 for v in G1])            # (1681, 2)
sig = lambda z: 1 / (1 + np.exp(-z))


def fit_2d(Yt, lam, iters=80):
    n, N = Yt.shape
    a1, b, t1 = fit_2pl_lam(Yt, lam)                          # start from the 1D fit
    a2 = np.zeros(N); t2 = np.random.default_rng(0).normal(0, 0.1, n)
    for _ in range(iters):
        z = a1[None, :] * (t1[:, None] - b[None, :]) + a2[None, :] * t2[:, None]
        P = sig(z); R = Yt - P; W = (P * (1 - P)).clip(1e-3)
        t1 += (R * a1[None, :]).sum(1) / ((W * a1[None, :] ** 2).sum(1))
        t2 += (R * a2[None, :]).sum(1) / ((W * a2[None, :] ** 2).sum(1) + 1.0)          # N(0,1) prior on θ2
        t1 = (t1 - t1.mean()) / t1.std()
        t2 = t2 - t2.mean(); t2 -= (t2 @ t1) / (t1 @ t1) * t1; t2 /= max(t2.std(), 1e-6)   # identify: θ2 ⟂ θ1, unit sd
        z = a1[None, :] * (t1[:, None] - b[None, :]) + a2[None, :] * t2[:, None]
        P = sig(z); R = Yt - P; W = (P * (1 - P)).clip(1e-3)
        b -= (R * a1[None, :]).sum(0) / ((W * a1[None, :] ** 2).sum(0))
        d1 = t1[:, None] - b[None, :]
        a1 += 0.5 * ((R * d1).sum(0) - lam * (a1 - 1.0)) / ((W * d1 ** 2).sum(0) + lam)
        a2 += 0.5 * ((R * t2[:, None]).sum(0) - lam * a2) / ((W * t2[:, None] ** 2).sum(0) + lam)
        a1 = a1.clip(0.4, 2.5); a2 = a2.clip(-1.5, 1.5)
    return a1, a2, b, np.c_[t1, t2]


def administer(Y, rows, a1, a2, b, mu, cov, N, Ks, seed, two_d):
    """Adaptive administration for the test rows; returns {K: (theta_hat (M,2), used)}."""
    r2 = np.random.default_rng(seed); M = len(rows)
    A = np.c_[a1, a2] if two_d else np.c_[a1, np.zeros(N)]
    Z = (GG[:, None, 0] - b[None, :]) * A[None, :, 0] + GG[:, None, 1] * A[None, :, 1]     # (grid, N)
    Qg = np.clip(sig(Z), 1e-6, 1 - 1e-6); lg, l1 = np.log(Qg), np.log(1 - Qg)
    icov = np.linalg.inv(cov + 1e-6 * np.eye(2))
    d = GG - mu[None, :]; lp = -0.5 * np.einsum("gi,ij,gj->g", d, icov, d)
    ll = np.tile(lp, (M, 1)); th = np.tile(mu, (M, 1)); used = [[] for _ in range(M)]
    info = [np.zeros((2, 2)) for _ in range(M)]
    out = {}
    for K in range(1, max(Ks) + 1):
        for i in r2.permutation(M):
            free = np.setdiff1d(np.arange(N), used[i])
            z = (th[i, 0] - b[free]) * A[free, 0] + th[i, 1] * A[free, 1]; p = sig(z); w = p * (1 - p)
            if two_d:
                # D-optimality: largest determinant of the accumulated information after adding task j
                Ij = w[:, None, None] * A[free][:, :, None] * A[free][:, None, :]
                crit = np.linalg.det(info[i][None] + Ij + 1e-3 * np.eye(2)[None])
            else:
                crit = w * A[free, 0] ** 2
            j = int(free[np.argmax(crit)])
            used[i].append(j); y = Y[rows[i], j]
            ll[i] += y * lg[:, j] + (1 - y) * l1[:, j]
            wg = np.exp(ll[i] - ll[i].max()); wg /= wg.sum(); th[i] = wg @ GG
            pj = sig((th[i, 0] - b[j]) * A[j, 0] + th[i, 1] * A[j, 1]); info[i] += pj * (1 - pj) * np.outer(A[j], A[j])
        if K in Ks:
            out[K] = (th.copy(), [list(u) for u in used])
    return out


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    Ks = sorted({max(2, int(round(f * N))) for f in (0.10, 0.20)})
    rows = []
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        lam = pick_lambda(Y, trn, rep, full=full)
        a1, a2, b, th = fit_2d(Y[trn], lam)
        a1d, b1d, t1d = fit_2pl_lam(Y[trn], lam)
        rec = {"rep": rep, "lam": float(lam), "truth": full[tst].tolist(), "a2_absmean": float(np.abs(a2).mean()),
               "a2_share_gt_0.3": float((np.abs(a2) > 0.3).mean()), "K": {}}
        arms = {"2d": administer(Y, tst, a1, a2, b, th.mean(0), np.cov(th.T), N, Ks, 40000 + rep, True),
                "1d": administer(Y, tst, a1d, np.zeros(N), b1d, np.array([t1d.mean(), 0.0]),
                                 np.diag([t1d.var(), 1.0]), N, Ks, 40000 + rep, False)}
        for K in Ks:
            rec["K"][str(K)] = {}
            for arm, (A1, A2, B) in (("2d", (a1, a2, b)), ("1d", (a1d, np.zeros(N), b1d))):
                th_hat, used = arms[arm][K]
                mix = []
                for i, ag in enumerate(tst):
                    u = np.array(used[i]); rest = np.setdiff1d(np.arange(N), u)
                    p = sig((th_hat[i, 0] - B[rest]) * A1[rest] + th_hat[i, 1] * A2[rest])
                    mix.append(float((Y[ag, u].sum() + p.sum()) / N))
                rec["K"][str(K)][arm] = mix
        rows.append(rec)
        print(f"{tag} rep {rep}: λ={lam:g} |a2| mean {rec['a2_absmean']:.2f}  " + "  ".join(
            f"K={K}: MAE 2d {100*np.mean(np.abs(np.array(rec['K'][str(K)]['2d']) - full[tst])):.2f} / 1d "
            f"{100*np.mean(np.abs(np.array(rec['K'][str(K)]['1d']) - full[tst])):.2f}" for K in Ks), flush=True)
    (OUT / f"{tag.replace(':', '')}.json").write_text(json.dumps({"N": N, "Ks": Ks, "rows": rows}))


if __name__ == "__main__":
    main(sys.argv[1])
