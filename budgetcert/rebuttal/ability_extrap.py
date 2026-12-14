"""a test agent whose ability lies outside the calibration distribution.

Split ("ability extrapolation"; nothing in budgetcert.core.splits is touched, so existing tags are unchanged):
  agents are ranked by their full-bank pass rate (ties: stable sort by agent index);
  mode top: test = the top 25% (n - int(0.75 n) agents, the same test size as the random splits),
            train = a random 90% subsample of the bottom 75%, rng(81000 + rep), rep = 0..29;
  mode bot: the mirror (test = bottom 25%, train = 90% of the top 75%), rng(82000 + rep);
  mode random: the paper's random split (budgetcert.core.splits.get_split) -- used only to check that this script
            reproduces the archived per-agent stop records and score predictions bit for bit.
Everything on the training side uses only the training agents, exactly as in the paper pipeline:
  * per-agent stopping rule: a line-by-line copy of certificate/stop_rule.main for one split, with CAL=cond,
    alpha = 0.05, eps = 4/3/2 points, K0 = 4, KMAX = min(N, 200), lambda by pick_lambda on the training agents,
    the conditional ratio and the debiasing learned on 10 inner splits of the training agents;
  * fixed-budget score (10% and 20% of the bank): a copy of prediction/score_pred.main under
    LAM_SRC=cert_eval_nocap_v11 LAM_SPLIT=1 CERT_CAP=99, i.e. administration with lambda_cert (pick_lambda_cert of
    certificate/cert_eval, computed here on the training agents because no archived cert_eval exists for this split)
    and prediction with lambda_pred = pick_lambda(..., full=full);
  * random subset: observed pass rate on the first K tasks of rng(90000 + rep).permutation(N), shared by all test
    agents of a split (as in prediction/score_baselines.py), at K = round(mean stopping count of that split and eps)
    and at K = round(0.1 N), round(0.2 N).
Diagnostics recorded per test agent at its stopping point:
  * theta_stop: posterior mean ability (EAP on the [-4, 4] grid); flag_theta = theta_stop > max training ability
    (the 2PL fit on the training agents);
  * ll_stop: mean per-task log marginal likelihood of the administered responses, ability integrated over the
    normal prior (the single-attempt analogue of the rerun misfit check, computed on the administered tasks only);
    flag_misfit = ll_stop < 5th percentile of the same statistic on the inner held-out training agents at their own
    stopping points (pooled over the 10 inner splits; training agents only).
Output: results/rebuttal/ability_extrap/raw/<tag>_<mode>.json (one record per split).
Usage: python -m budgetcert.rebuttal.ability_extrap <tag> <mode> [rep_from rep_to] [--procs P]
"""
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
OUTDIR = _REPO / "results" / "rebuttal" / "ability_extrap"
# Imported modules create result directories at import time (score_pred) -- keep any such side effect inside our
# own output folder.  Nothing here reads RESULTS; archived files are read through explicit repository paths.
os.environ["BUDGETCERT_RESULTS"] = str(OUTDIR / "_sandbox")
os.environ["CERT_CAP"] = "99"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
for v in ("LAMBDA_AUTO", "SEL", "FOLDS", "SEL_INFO", "SEL_RULE", "PRED", "RASCH", "SPLIT_BASE", "CERT_LAM",
          "CERT_INNER", "CERT_VAR", "CERT_INFO", "POOL", "MIN_INNER", "CAL", "PER_AGENT"):
    assert v not in os.environ, f"unset {v}: this script reproduces the default pipeline only"

import json
import time
from multiprocessing import Pool

import numpy as np

from budgetcert.core.method_v1 import P2
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.fit_auto import pick_lambda, AUTO
from budgetcert.core.splits import get_split
from budgetcert.certificate.cert_eval import load, load_new, pick_lambda_cert, CAP
from budgetcert.certificate.v9_eval import G
from budgetcert.prediction.score_pred import replay_used

assert AUTO and CAP > 1
EPS = (0.04, 0.03, 0.02)
ALPHA = 0.05
K0 = 4
MIN_INNER = 8
FRACS = (0.10, 0.20)


def ability_split(full, rep, mode):
    n = len(full); nt = n - int(.75 * n)
    order = np.argsort(-full, kind="stable") if mode == "top" else np.argsort(full, kind="stable")
    tst, rest = np.sort(order[:nt]), order[nt:]
    m = int(round(0.9 * len(rest)))
    trn = np.sort(np.random.default_rng((81000 if mode == "top" else 82000) + rep).choice(rest, size=m, replace=False))
    return trn, tst


def curves_ext(Y, full, agents, a, b, mu, sd, KMAX):
    """stop_rule.curves_signed plus the posterior-mean ability and the mean log marginal likelihood after each task.
    pred and sgn are computed by the identical statements (checked against the original in self_check)."""
    N = Y.shape[1]; PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6); VG = PG * (1 - PG)
    pred = np.zeros((len(agents), KMAX)); sgn = np.zeros((len(agents), KMAX))
    thp = np.zeros((len(agents), KMAX)); llm = np.zeros((len(agents), KMAX))
    lp0 = -.5 * ((G - mu) / sd) ** 2
    lz0 = float(np.log(np.exp(lp0 - lp0.max()).sum()) + lp0.max())
    for r, i in enumerate(agents):
        used = np.zeros(N, bool); lp = -.5 * ((G - mu) / sd) ** 2; th = mu; obs = 0.0
        S_all, V_all = PG.sum(1), VG.sum(1)
        for k in range(KMAX):
            P = P2(a, b, th); I = a ** 2 * P * (1 - P); I[used] = -np.inf
            j = int(np.argmax(I)); used[j] = True
            y = Y[i, j]; obs += y
            lp = lp + (np.log(PG[:, j]) if y else np.log(1 - PG[:, j]))
            w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
            S_all = S_all - PG[:, j]; V_all = V_all - VG[:, j]
            m1 = float(w @ S_all); var = float(w @ V_all + w @ S_all ** 2 - m1 ** 2)
            pred[r, k] = np.sqrt(2 / np.pi) * np.sqrt(max(var, 0.0)) / N
            sgn[r, k] = (obs + m1) / N - full[i]
            thp[r, k] = th
            llm[r, k] = (float(np.log(np.exp(lp - lp.max()).sum()) + lp.max()) - lz0) / (k + 1)
    return pred, sgn, thp, llm


def run_rep(args):
    tag, mode, rep = args
    t0 = time.time()
    Y0, full = load(tag); n, N = Y0.shape; YN = load_new(tag); KMAX = min(N, 200)
    trn, tst = get_split(tag, n, rep) if mode == "random" else ability_split(full, rep, mode)
    Y = Y0.copy()
    if YN is not None:
        Y[tst] = YN[tst]
    # ---------------- per-agent stopping rule (copy of stop_rule.main, CAL=cond) ----------------
    lam = pick_lambda(Y, trn, rep)
    a, b, th = fit_2pl_lam(Y[trn], lam); mu, sd = float(th.mean()), float(th.std())
    pairs_s = []; pairs_e = []; inner_stop = []
    for j in range(10):
        q = np.random.default_rng(9500 + 100 * rep + j).permutation(len(trn)); nB = max(4, len(trn) // 4)
        A, B = trn[q[nB:]], trn[q[:nB]]
        if len(A) < MIN_INNER:
            continue
        aA, bA, thA = fit_2pl_lam(Y[A], lam); muA, sdA = float(thA.mean()), float(thA.std())
        pB, sB, _, lB = curves_ext(Y, full, B, aA, bA, muA, sdA, KMAX)
        pairs_s.append(pB[:, K0 - 1:].ravel()); pairs_e.append(np.abs(sB[:, K0 - 1:]).ravel())
        inner_stop.append((pB, sB, lB))
    ratio_edges = ratio_q = None
    if pairs_s:
        ss = np.concatenate(pairs_s); ee = np.concatenate(pairs_e)
        ratio_edges = np.quantile(ss, np.linspace(0, 1, 11))
        ratio_edges[0] -= 1e-12; ratio_edges[-1] += 1e-12
        idx = np.clip(np.digitize(ss, ratio_edges) - 1, 0, 9)
        ratio_q = np.array([np.quantile(ee[idx == c] / np.maximum(ss[idx == c], 1e-12), 1 - ALPHA) if (idx == c).sum() >= 20 else np.nan
                            for c in range(10)])
        m_ = np.isnan(ratio_q)
        if m_.any():
            ratio_q[m_] = np.quantile(ee / np.maximum(ss, 1e-12), 1 - ALPHA)
    assert ratio_q is not None, "no inner split had enough agents; the cond rule falls back to the mean margin"
    pN, sN, thN, llN = curves_ext(Y, full, tst, a, b, mu, sd, KMAX)

    def stop_idx(pred_row, eps):
        c = np.clip(np.digitize(pred_row, ratio_edges) - 1, 0, 9)
        adj = pred_row * ratio_q[c]
        ok = [k for k in range(K0 - 1, KMAX) if adj[k] <= eps]
        return ok[0] if ok else KMAX - 1

    perm = np.random.default_rng(90000 + rep).permutation(N)          # random-subset order (score_baselines.py)
    rec = {"rep": rep, "lam": lam, "trn": trn.tolist(), "tst": tst.tolist(), "theta_trn_max": float(th.max()),
           "eps": {}, "fixed": {}}
    for eps in EPS:
        ks = np.array([stop_idx(pN[r], eps) for r in range(len(tst))])
        e_stop = np.array([sN[r, ks[r]] for r in range(len(tst))])
        bs_, bk_, bl_ = [], [], []
        for pB, sB, lB in inner_stop:
            for r2 in range(pB.shape[0]):
                k2 = stop_idx(pB[r2], eps); bs_.append(sB[r2, k2]); bk_.append(k2); bl_.append(lB[r2, k2])
        bs_, bk_ = np.array(bs_), np.array(bk_)
        edges = np.quantile(bk_, [0, .33, .67, 1.0]); edges[0] -= 1; edges[-1] += 1
        cb = np.clip(np.digitize(bk_, edges) - 1, 0, 2)
        bias_by = np.array([bs_[cb == c].mean() if (cb == c).sum() >= 10 else bs_.mean() for c in range(3)])
        cn = np.clip(np.digitize(ks, edges) - 1, 0, 2)
        e_stop = e_stop - bias_by[cn]
        ll_thr = float(np.percentile(bl_, 5))
        k_rand = int(round(ks.mean() + 1))
        rnd = Y[tst][:, perm[:k_rand]].mean(1) - full[tst]
        rec["eps"][str(eps)] = dict(
            ll_thr=ll_thr, k_rand=k_rand,
            agents=[dict(agent=int(tst[r]), truth=float(full[tst[r]]), k_stop=int(ks[r] + 1), err=float(e_stop[r]),
                         theta=float(thN[r, ks[r]]), ll=float(llN[r, ks[r]]), err_rand=float(rnd[r]))
                    for r in range(len(tst))])
    # ---------------- fixed budget: copy of score_pred.main with LAM_SRC (lambda_cert) + LAM_SPLIT ----------------
    Ks = sorted({max(2, int(round(f * N))) for f in FRACS})
    lam_c = pick_lambda_cert(Y, full, trn, rep, N, N)
    ac, bc, th_c = fit_2pl_lam(Y[trn], lam_c)
    ap, bp, thp = fit_2pl_lam(Y[trn], pick_lambda(Y, trn, rep, full=full))
    te = replay_used(Y, tst, ac, bc, float(th_c.mean()), float(th_c.std()), N, set(Ks), 40000 + rep)
    PGp = np.clip(P2(ap[None, :], bp[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    mup, sdp = float(thp.mean()), float(thp.std())
    rec["lam_cert"] = lam_c
    for K in Ks:
        _, used = te[K]
        W = []
        for i, ag in enumerate(tst):
            lw = -.5 * ((G - mup) / sdp) ** 2 + sum((np.log(PGp[:, j]) if Y[ag, j] else np.log(1 - PGp[:, j])) for j in used[i])
            w = np.exp(lw - lw.max()); W.append(w / w.sum())
        W = np.array(W)
        P = P2(ap[None, :], bp[None, :], (W * G).sum(1)[:, None])
        mix = []
        for i, ag in enumerate(tst):
            u = np.array(used[i]); rest = np.setdiff1d(np.arange(N), u)
            mix.append(float((Y[ag, u].sum() + P[i, rest].sum()) / N))
        rec["fixed"][str(K)] = dict(mix=mix, rand=Y[tst][:, perm[:K]].mean(1).tolist(), truth=full[tst].tolist())
    print(f"{tag} {mode} rep {rep} done ({time.time() - t0:.0f}s) lam={lam} lam_cert={lam_c} " +
          " ".join(f"eps={e}: K={np.mean([x['k_stop'] for x in rec['eps'][str(e)]['agents']]):.0f} "
                   f"hit={np.mean([abs(x['err']) <= e for x in rec['eps'][str(e)]['agents']]):.2f}" for e in EPS), flush=True)
    return rec


def main():
    argv = [x for x in sys.argv[1:]]
    procs = 1
    if "--procs" in argv:
        i = argv.index("--procs"); procs = int(argv[i + 1]); del argv[i:i + 2]
    tag, mode = argv[0], argv[1]
    r0, r1 = (int(argv[2]), int(argv[3])) if len(argv) > 3 else (0, 30)
    assert mode in ("top", "bot", "random")
    jobs = [(tag, mode, rep) for rep in range(r0, r1)]
    if procs > 1:
        with Pool(procs) as pool:
            rows = pool.map(run_rep, jobs, chunksize=1)
    else:
        rows = [run_rep(j) for j in jobs]
    d = OUTDIR / "raw"; d.mkdir(parents=True, exist_ok=True)
    suf = "" if (r0, r1) == (0, 30) else f"_r{r0:02d}-{r1:02d}"
    (d / f"{tag.replace(':', '')}_{mode}{suf}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
