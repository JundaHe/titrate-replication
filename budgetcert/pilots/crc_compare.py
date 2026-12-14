"""Same guarantee for every method: how many tasks does each need?

Every method is wrapped in the same conformal-risk-control calibration, so every method carries the same finite-sample
statement, P(|estimate - full-bank score| > eps) <= alpha over exchangeable agents.  Nothing inside a baseline changes;
only the one number its user would otherwise have to guess is calibrated:

  fixed-count methods (Random, tinyBenchmarks, CTT panel, PTA-IRT, FLUID, ATLAS, and our own model at a fixed count)
      parameter = the task count K on the grid the method was evaluated at;
      loss_i(K) = 1{|pred_i(K) - truth_i| > eps}, made non-increasing in K by a running maximum from the right.
  our per-agent rule
      parameter = the multiplier c of the stopping margin; loss at the agent's own stopping time (as in crc_stop).

Calibration agents are the other held-out agents of the same split (leave-one-out over the test set): they are
exchangeable with the agent being evaluated, and no method's fit has seen any of them, so the guarantee is exact for
every method and the item fit uses the whole training pool.  n_cal = n_test - 1; alpha = 0.05 needs n_cal >= 19.

A method whose grid ends before the guarantee is met is "not reached"; its task count is then a lower bound (> grid end).

Usage: LAM_SRC=cert_eval_nocap_v11 python -m budgetcert.pilots.crc_compare ; output results/pilot_crc_compare.json
"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

import numpy as np

from budgetcert.certificate.cert_eval import load
from budgetcert.certificate.stop_rule import curves_signed
from budgetcert.core.fit_auto import lam_from, pick_lambda
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.splits import get_split
from budgetcert.paper_tables.stop_compare import curves, BENCH, TAG_FULL
from budgetcert.pilots.crc_stop import CGRID, stop_table
from budgetcert.paths import RESULTS

EPS = (0.04, 0.03, 0.02)
ALPHAS = (0.05, 0.10)
METHODS = ["random", "tiny", "ctt", "pta", "fluid", "atlas", "ours"]


def loo_pick(loss, alpha):
    """Leave-one-out CRC.  loss: (agents, grid).  Returns the chosen grid index per agent, -1 if not reached."""
    mono = np.maximum.accumulate(loss[:, ::-1], axis=1)[:, ::-1]
    n = loss.shape[0] - 1
    bound = (mono.sum(0)[None, :] - mono + 1.0) / (n + 1.0)
    ok = bound <= alpha
    return np.where(ok.any(1), ok.argmax(1), -1)


def fixed_method(C, eps, alpha):
    """C: {K: [(pred, truth) per split]}.  Pools (split, agent) records of (K chosen or nan, miss, reached)."""
    Ks = np.array(list(C)); nsp = min(len(C[K]) for K in Ks); rec = []
    for s in range(nsp):
        P = np.stack([np.asarray(C[K][s][0], float) for K in Ks], 1); t = np.asarray(C[Ks[0]][s][1], float)
        if P.shape[0] - 1 < int(np.ceil(1 / alpha)) - 1:
            return None
        L = (np.abs(P - t[:, None]) > eps + 1e-12).astype(float)
        g = loo_pick(L, alpha)
        for i, gi in enumerate(g):
            rec.append((Ks[gi] if gi >= 0 else np.nan, L[i, gi] if gi >= 0 else np.nan, gi >= 0, s))
    return rec, int(Ks[-1])


def atlas_dense(tag):
    """ATLAS's official p-IRT estimate on a grid that runs to the whole bank (pirt_dense.json, 5% steps)."""
    from budgetcert.paths import WORK
    out = {}
    for rep in range(30):
        f = WORK / f"atlas_work/{tag}_r{rep:02d}/pirt_dense.json"
        if f.exists():
            for K, v in json.loads(f.read_text())["K"].items():
                if v:
                    out.setdefault(int(K), []).append((np.array(v["pred"]), np.array(v["truth"])))
    return dict(sorted(out.items()))


def ours_curves(args):
    tag, rep = args
    Y, full = load(tag); n, N = Y.shape; trn, tst = get_split(tag, n, rep)
    lam = lam_from(tag, rep) if os.environ.get("LAM_SRC") else None
    lam = lam if lam is not None else pick_lambda(Y, trn, rep)
    a, b, th = fit_2pl_lam(Y[trn], lam)
    return curves_signed(Y, full, tst, a, b, float(th.mean()), float(th.std()), N)


def summarize(rec):
    K = np.array([r[0] for r in rec], float); miss = np.array([r[1] for r in rec], float); ok = np.array([r[2] for r in rec])
    return dict(reached=float(ok.mean()), k_mean=float(np.nanmean(K)) if ok.any() else None,
                hit=float(1 - np.nanmean(miss)) if ok.any() else None, n=len(rec))


def per_split_lb(rec, grid_end):
    """Mean task count per split, an unreached agent charged the end of the method's grid (a lower bound on its cost)."""
    sp = np.array([r[3] for r in rec]); K = np.array([r[0] if r[2] else grid_end for r in rec], float)
    return [float(K[sp == s].mean()) for s in sorted(set(sp))]


def main():
    out = {}
    for tag, lab, N in BENCH:
        full_tag = TAG_FULL[tag]
        with Pool(30) as pool:
            oc = pool.map(ours_curves, [(full_tag, rep) for rep in range(30)])
        C = {m: curves(m, tag) for m in METHODS}
        C["atlas"] = atlas_dense(tag) or C["atlas"]
        for eps in EPS:
            for al in ALPHAS:
                key = f"{tag}|{eps}|{al}"; out[key] = {}
                ntest = oc[0][0].shape[0]
                if ntest - 1 < int(np.ceil(1 / al)) - 1:
                    out[key]["_skip"] = f"n_cal={ntest - 1} too small for alpha={al}"; continue
                for m in METHODS:
                    if not C[m]:
                        continue
                    r = fixed_method(C[m], eps, al)
                    if r:
                        out[key][m if m != "ours" else "ours_fixed"] = dict(summarize(r[0]), grid_end=r[1], k_lb_split=per_split_lb(r[0], r[1]))
                rec = []
                for si, (p, s) in enumerate(oc):
                    ks, L = stop_table(p, s, eps)
                    g = loo_pick(L, al)
                    for i, gi in enumerate(g):
                        feas = gi >= 0 and np.isfinite(CGRID[gi]); gi = gi if gi >= 0 else len(CGRID) - 1
                        rec.append((ks[i, gi] + 1, L[i, gi], bool(feas), si))
                K = np.array([r[0] for r in rec], float)
                out[key]["ours_adaptive"] = dict(reached=float(np.mean([r[2] for r in rec])), k_mean=float(K.mean()),
                                                 hit=float(1 - np.mean([r[1] for r in rec])), n=len(rec), grid_end=N,
                                                 k_lb_split=per_split_lb([(r[0], r[1], True, r[3]) for r in rec], N))
                line = f"{lab:10s} eps={eps} a={al} | " + " | ".join(
                    f"{m}: " + (f"{v['k_mean']:.0f} ({v['hit']:.2f}, r{v['reached']:.2f})" if v.get("k_mean") else "n.r.") + f"[{v['grid_end']}]"
                    for m, v in out[key].items())
                print(line, flush=True)
    (RESULTS / "pilot_crc_compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
