"""Pilot: a finite-sample guarantee for the stopping rule by conformal risk control over the whole procedure.

The paper's stopping rule is calibrated empirically and carries no guarantee, because the stopping time depends on the
data.  Conformal risk control (Angelopoulos et al., 2024) does not calibrate an interval at a fixed budget; it calibrates
one parameter of a procedure.  Here the parameter is the multiplier c of the stopping margin.  For a calibration agent i
the whole administration is replayed under multiplier c: select by maximum information, stop at the first K with
c * pred_i(K) <= eps, and record

    L_i(c) = 1{ |score estimate at the stopping time - full-bank score| > eps }.

The stopping time sits inside the loss, so its dependence on the data does not break anything.  L_i is made
non-increasing in c by taking the running maximum from the right, and

    c_hat = min{ c : (sum_i Ltilde_i(c) + 1) / (n + 1) <= alpha }

gives E[L_test(c_hat)] <= alpha when calibration and test agents are exchangeable and the item fit does not depend on
either.  Hence the pool of training agents is split: F fits the items (and picks the shrinkage), C calibrates c, and the
F-fit is what is deployed.  c = inf means "run the whole bank"; if even that does not meet the bound the cell is
reported as infeasible rather than as a success.

Variants
  split   exact: fit on F, calibrate on C, deploy the F-fit.                      (guarantee holds)
  cv      5-fold over all training agents: out-of-fold replays calibrate c, the full fit is deployed, shrinkage as in
          the paper.  Uses all the data; exchangeability is only approximate.     (no exact guarantee)
Families
  scale   adj = c * pred
  cond    adj = c * r_F(pred) * pred, r_F the binned 95th-percentile ratio of the paper's rule, learned inside F only

Criterion fixed before the run (three large banks, eps = 0.04, alpha = 0.05, variant split/scale):
  PASS if the realized miss rate over test agents is <= 0.05 + 2 SE and the mean task count is <= 1.25x the paper's rule
  (112.0 / 62.5 / 64.3 on Verified / Lite / Terminal-Bench 2.0).

Usage: python -m budgetcert.pilots.crc_stop <tag> [frac_C]; output results/pilot_crc_stop/<tag>_c<frac>.json
"""
import json
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

from budgetcert.certificate.cert_eval import load
from budgetcert.certificate.stop_rule import curves_signed, K0
from budgetcert.core.fit_auto import pick_lambda, lam_from
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.splits import get_split, n_reps
from budgetcert.paths import RESULTS

EPS = (0.04, 0.03, 0.02)
ALPHAS = (0.05, 0.10)
CGRID = np.concatenate([np.geomspace(0.25, 40.0, 240), [np.inf]])


def stop_table(pred, sgn, eps, ratio=None):
    """For every agent and every c on the grid: stopping index and loss.  pred, sgn: (agents, N)."""
    n, N = pred.shape
    base = pred if ratio is None else pred * ratio(pred)
    ks = np.full((n, len(CGRID)), N - 1, int)
    for g, c in enumerate(CGRID[:-1]):
        ok = (c * base <= eps); ok[:, :K0 - 1] = False
        has = ok.any(1); ks[has, g] = ok[has].argmax(1)
    err = np.abs(np.take_along_axis(sgn, ks, 1))
    return ks, (err > eps + 1e-12).astype(float)


def crc_pick(loss, alpha):
    """Smallest grid index whose monotonized, finite-sample-corrected risk is within alpha; None if infeasible."""
    mono = np.maximum.accumulate(loss[:, ::-1], axis=1)[:, ::-1]
    bound = (mono.sum(0) + 1.0) / (loss.shape[0] + 1.0)
    ok = np.where(bound <= alpha)[0]
    return int(ok[0]) if len(ok) else None


def ratio_fn(Y, full, F, lam, rep):
    """The paper's conditional ratio, learned by inner splits of F only."""
    N = Y.shape[1]; ss, ee = [], []
    for j in range(6):
        q = np.random.default_rng(9800 + 100 * rep + j).permutation(len(F)); nB = max(4, len(F) // 4)
        A, B = F[q[nB:]], F[q[:nB]]
        if len(A) < 8:
            continue
        a, b, th = fit_2pl_lam(Y[A], lam)
        p, s = curves_signed(Y, full, B, a, b, float(th.mean()), float(th.std()), N)
        ss.append(p[:, K0 - 1:].ravel()); ee.append(np.abs(s[:, K0 - 1:]).ravel())
    if not ss:
        return None
    ss, ee = np.concatenate(ss), np.concatenate(ee)
    edges = np.quantile(ss, np.linspace(0, 1, 11)); edges[0] = -np.inf; edges[-1] = np.inf
    idx = np.clip(np.digitize(ss, edges) - 1, 0, 9); glob = np.quantile(ee / np.maximum(ss, 1e-12), 0.95)
    rq = np.array([np.quantile(ee[idx == c] / np.maximum(ss[idx == c], 1e-12), 0.95) if (idx == c).sum() >= 20 else glob for c in range(10)])
    return lambda pred: rq[np.clip(np.digitize(pred, edges) - 1, 0, 9)]


def evaluate(cal, tst, out, name):
    (pC, sC, rC), (pT, sT, rT) = cal, tst
    for fam, rc, rt in (("scale", None, None), ("cond", rC, rT)):
        if fam == "cond" and rc is None:
            continue
        for eps in EPS:
            kC, lC = stop_table(pC, sC, eps, rc); kT, lT = stop_table(pT, sT, eps, rt)
            for al in ALPHAS:
                g = crc_pick(lC, al)
                gi = len(CGRID) - 1 if g is None else g
                out[f"{name}/{fam}/{eps}/{al}"] = dict(
                    feasible=g is not None, c=None if not np.isfinite(CGRID[gi]) else float(CGRID[gi]), n_cal=int(lC.shape[0]),
                    k_mean=float(kT[:, gi].mean() + 1), miss=float(lT[:, gi].mean()), n_test=int(lT.shape[0]),
                    cal_miss=float(lC[:, gi].mean()))


def one_rep(args):
    tag, rep, frac = args
    Y, full = load(tag); n, N = Y.shape
    trn, tst = get_split(tag, n, rep)
    out = {"rep": rep}
    # --- split (exact) ---
    q = np.random.default_rng(9700 + rep).permutation(len(trn)); nC = min(max(19, int(round(frac * len(trn)))), len(trn) - 8)
    C, F = trn[q[:nC]], trn[q[nC:]]
    lam = pick_lambda(Y, F, rep)
    a, b, th = fit_2pl_lam(Y[F], lam); mu, sd = float(th.mean()), float(th.std())
    r = ratio_fn(Y, full, F, lam, rep)
    pC, sC = curves_signed(Y, full, C, a, b, mu, sd, N); pT, sT = curves_signed(Y, full, tst, a, b, mu, sd, N)
    out["split_lam"] = lam; out["nF"] = len(F)
    evaluate((pC, sC, r), (pT, sT, r), out, "split")
    # --- cv (approximate) ---
    lam2 = lam_from(tag, rep) if os.environ.get("LAM_SRC") else None
    lam2 = lam2 if lam2 is not None else pick_lambda(Y, trn, rep)
    q2 = np.random.default_rng(9900 + rep).permutation(len(trn)); folds = np.array_split(q2, 5)
    pcs, scs = [], []
    for f in folds:
        A = trn[np.setdiff1d(np.arange(len(trn)), f)]; B = trn[f]
        aA, bA, thA = fit_2pl_lam(Y[A], lam2)
        p, s = curves_signed(Y, full, B, aA, bA, float(thA.mean()), float(thA.std()), N); pcs.append(p); scs.append(s)
    a2, b2, th2 = fit_2pl_lam(Y[trn], lam2)
    pT2, sT2 = curves_signed(Y, full, tst, a2, b2, float(th2.mean()), float(th2.std()), N)
    out["cv_lam"] = lam2
    evaluate((np.vstack(pcs), np.vstack(scs), None), (pT2, sT2, None), out, "cv")
    print(f"crc {tag} rep {rep}: split nC={nC} eps=.04 a=.05 ->", out["split/scale/0.04/0.05"], flush=True)
    return out


def main(tag, frac):
    with Pool(min(30, n_reps(tag))) as pool:
        rows = pool.map(one_rep, [(tag, rep, frac) for rep in range(n_reps(tag))])
    d = RESULTS / "pilot_crc_stop"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag.replace(':', '')}_c{frac}.json").write_text(json.dumps(rows))
    keys = [k for k in rows[0] if "/" in k]
    for k in keys:
        nt = sum(r[k]["n_test"] for r in rows); miss = sum(r[k]["miss"] * r[k]["n_test"] for r in rows) / nt
        print(f"{tag:24s} {k:28s} K={np.mean([r[k]['k_mean'] for r in rows]):6.1f}  hit={1 - miss:.3f}  feasible={np.mean([r[k]['feasible'] for r in rows]):.2f}  n_cal={rows[0][k]['n_cal']}")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5)
