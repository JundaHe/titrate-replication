"""Design-valid stopping for a new agent: the score is corrected by the agent's own randomly drawn runs.

History supplies the 2PL item parameters and nothing else.  For a new agent, every run is drawn at random:

  a draw picks an unfinished task with probability q_j proportional to c_j * max(sqrt(p_j (1 - p_j)), SMIN) and runs
  one attempt of it, where p_j is the predictive pass probability given everything run so far and c_j is the share
  of the task's recorded attempts not yet run (1 on a single-attempt benchmark).  Each draw gives an estimate of the
  full-benchmark score that is unbiased whatever the predictions are, because q is fixed before the draw:

      est_t = [ sum_j s_j / T_j + sum_{unfinished} c_j p_j + c_J (y_J - p_J) / q_J ] / N.

  The estimates are combined with weights 1 / v_t, v_t the model variance of est_t with p(1-p) floored at SMIN^2
  (known before the draw, so the combination is a martingale and stays unbiased although p and q change with the
  outcomes; the floor keeps a confident wrong prediction from buying weight).  SE = sqrt(max(1 / sum weights,
  weighted squared deviations of est_t from the combination)).  The ability posterior is updated after every draw.
  The rule stops at the first draw (after MINDRAW) with Z * SE <= eps.  If FULL of the bank's runs are spent before
  that, the rest is run and the score is exact: on a benchmark of 45 to 50 tasks this is what happens.

With repeated attempts (Terminal-Bench 2.0) the prediction of a task's remaining attempts is (KAPPA p + s) /
(KAPPA + n) after s successes in n attempts, KAPPA chosen on the training agents by predicting one attempt from the
others.  Cost is counted in runs and the truth is the mean attempt pass rate, as in the paper.

Variants: active_k0 is the rule above; active runs the paper's 20 maximum-information tasks first (single-attempt
benchmarks).  uniform is the same stopping test with no model.  Replayed on the archived stop records of ability_extrap
(random splits, chronological cutoffs, strongest / weakest quarter held out), S replays per agent.  The interval is
a normal approximation read at every draw, not an anytime-valid sequence; the realized share is what is reported.

Usage: python -m budgetcert.audit.active_cert [S] [NREP]     Output: results/audit/active_cert/summary.{json,md}
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from budgetcert.certificate.cert_eval import DATA, load
from budgetcert.certificate.v9_eval import G
from budgetcert.core.method_v1 import P2
from budgetcert.core.method_v10 import fit_2pl_lam

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "results" / "rebuttal" / "ability_extrap" / "raw"
OUT = REPO / "results" / "audit" / ("active_cert" + ("_" + os.environ["ACTIVE_TAG"] if os.environ.get("ACTIVE_TAG") else ""))
BANKS = [("indep_verified", "Verified"), ("indep_lite", "Lite"), ("hal:corebench_hard", "CORE"),
         ("hal:taubench_airline", "tau-bench"), ("tb2", "TB 2.0 (runs)")]
if os.environ.get("ACTIVE_TAG"):                                       # another benchmark, separate output
    BANKS = [(os.environ["ACTIVE_TAG"], os.environ.get("ACTIVE_LABEL", os.environ["ACTIVE_TAG"]))]
KINDS = [("random", "{t}_random.json"), ("chrono", "{t}@chrono_random_r00-06.json"), ("top", "{t}_top.json"), ("bot", "{t}_bot.json")]
EPS = (0.04, 0.03, 0.02)
Z = 1.959964
S = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SMIN = 0.10
MINDRAW = 20
FULL = 0.8
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 30
KAPPAS = (0.25, 0.5, 1.0, 2.0, 4.0, 1e6)
VARIANTS = {"active": 20, "active_k0": 0}          # adaptive tasks before the random draws (single-attempt benchmarks)


def attempts(tag):
    """(successes, trials) per cell; one attempt per cell on the single-attempt benchmarks."""
    if tag in ("tb2", "indep_toolathlon"):
        D = DATA / ("indep_tbench2" if tag == "tb2" else tag)
        return np.load(D / "successes.npy").astype(int), np.load(D / "trials.npy").astype(int)
    Y = load(tag)[0]
    return Y.astype(int), np.ones_like(Y, int)


def pick_kappa(succ, T, P):
    """Leave-one-attempt-out log likelihood on the training agents, over the grid KAPPAS."""
    if T.max() == 1:
        return 1.0
    best, bk = -np.inf, 1.0
    for k in KAPPAS:
        # predict a held-out attempt from the other T-1: successes among the others are succ-1 (held-out pass) or succ
        pp = np.clip((k * P + succ - 1) / (k + T - 1), 1e-4, 1 - 1e-4)       # held-out attempt passed
        pf = np.clip((k * P + succ) / (k + T - 1), 1e-4, 1 - 1e-4)           # held-out attempt failed
        ll = (succ * np.log(pp) + (T - succ) * np.log(1 - pf)).sum()
        if ll > best:
            best, bk = ll, k
    return bk


def active(succ, T, s0, n0, lp0, PG, kappa, rng):
    """One replay.  succ, T: the agent's recorded successes and attempts per task.  s0, n0: attempts already run.
    Returns (draws, estimate) per eps; the estimate is of mean_j succ_j / T_j."""
    N = len(T); s = s0.copy(); n = n0.copy(); lp = lp0.copy()
    w = np.exp(lp - lp.max()); w /= w.sum()
    sw = swe = 0.0; ests = []; ws = []
    n_stop = [-1] * len(EPS); out = [np.nan] * len(EPS); t = 0
    while True:
        un = np.where(n < T)[0]
        known = (s / T).sum()
        if len(un) == 0:
            for e in range(len(EPS)):
                if n_stop[e] < 0:
                    n_stop[e] = t; out[e] = known / N
            break
        c = (T[un] - n[un]) / T[un]
        p = np.clip((kappa * (w @ PG[:, un]) + s[un]) / (kappa + n[un]), 1e-6, 1 - 1e-6)
        sg = c * np.maximum(np.sqrt(p * (1 - p)), SMIN); q = sg / sg.sum()
        pv = c ** 2 * np.maximum(p * (1 - p), SMIN ** 2)                    # floored: a confident wrong p must not buy weight
        v = max(((pv / q).sum() - pv.sum()) / N ** 2, 1e-12)
        k = rng.choice(len(un), p=q); j = un[k]
        y = float(rng.random() < (succ[j] - s[j]) / (T[j] - n[j]))          # one of the remaining recorded attempts
        est = (known + (c * p).sum() + c[k] * (y - p[k]) / q[k]) / N
        om = 1.0 / v; sw += om; swe += om * est; ests.append(est); ws.append(om); t += 1
        s[j] += y; n[j] += 1
        lp = lp + (np.log(PG[:, j]) if y else np.log(1 - PG[:, j]))
        w = np.exp(lp - lp.max()); w /= w.sum()
        if t < MINDRAW:
            continue
        mean = swe / sw; wa = np.array(ws); ea = np.array(ests)
        se = np.sqrt(max(1.0 / sw, (wa ** 2 * (ea - mean) ** 2).sum() / sw ** 2))
        for e, eps in enumerate(EPS):
            if n_stop[e] < 0 and Z * se <= eps:
                n_stop[e] = t; out[e] = mean
        if min(n_stop) >= 0:
            break
        if t + n0.sum() >= FULL * T.sum():                                  # most of the benchmark is spent: run the rest
            for e in range(len(EPS)):
                if n_stop[e] < 0:
                    n_stop[e] = int(T.sum() - n0.sum()); out[e] = (succ / T).mean()
            break
    return n_stop, out


def uniform(succ, T, rng):
    """No model: attempts drawn uniformly without replacement from all recorded attempts, sample mean of the
    per-attempt outcomes weighted to the mean cell rate (Horvitz-Thompson with weights 1/T_j), stop at Z*SE <= eps."""
    N = len(T); cells = np.repeat(np.arange(N), T); M = len(cells)
    yy = np.concatenate([np.r_[np.ones(a), np.zeros(b - a)] for a, b in zip(succ, T)])
    x = yy / T[cells] * M / N                                              # mean of x over all attempts = mean cell rate
    o = rng.permutation(M); x = x[o]; ms = np.arange(1, M + 1)
    c1 = np.cumsum(x); c2 = np.cumsum(x ** 2); mean = c1 / ms
    var = np.maximum((c2 - c1 ** 2 / ms) / np.maximum(ms - 1, 1), 0.25 / (ms + 1))
    se = np.sqrt(var * (1 / ms - 1 / M)); truth = (succ / T).mean()
    ns, er = [], []
    for eps in EPS:
        ok = np.where((Z * se <= eps) & (ms >= 30))[0]; k = ok[0] if len(ok) else M - 1
        ns.append(k + 1); er.append(mean[k] - truth)
    return ns, er


def one(args):
    tag, kind, r = args
    Y, full = load(tag); N = Y.shape[1]; succ, T = attempts(tag); multi = T.max() > 1
    trn = np.array(r["trn"])
    a, b, th = fit_2pl_lam(Y[trn], r["lam"]); mu, sd = float(th.mean()), float(th.std())
    PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    kappa = pick_kappa(succ[trn], T[trn], P2(a[None, :], b[None, :], th[:, None])) if multi else 1.0
    rows = []
    for x04, x03, x02 in zip(*[r["eps"][str(e)]["agents"] for e in EPS]):
        i = x04["agent"]
        assert abs((succ[i] / T[i]).mean() - full[i]) < 1e-9
        rng = np.random.default_rng(990000 + 1000 * r["rep"] + i)
        row = dict(agent=i, rep=r["rep"], kappa=kappa,
                   rule=[[x["k_stop"], abs(x["err"]) <= e + 1e-12] for x, e in zip((x04, x03, x02), EPS)])
        ns = np.zeros((S, len(EPS))); er = np.zeros((S, len(EPS)))
        for q in range(S):
            ns[q], er[q] = uniform(succ[i], T[i], rng)
        row["uniform"] = dict(n=ns.mean(0).tolist(), hit=(np.abs(er) <= np.array(EPS) + 1e-12).mean(0).tolist(), bias=er.mean(0).tolist())
        lp0 = -.5 * ((G - mu) / sd) ** 2; z0 = np.zeros(N)
        for name, k1 in VARIANTS.items():
            if multi and k1:
                continue
            s0, n0, lp, t = z0.copy(), z0.copy(), lp0.copy(), mu
            for _ in range(k1):                                            # the paper's maximum-information selection
                P = P2(a, b, t); I = a ** 2 * P * (1 - P); I[n0 > 0] = -np.inf
                j = int(np.argmax(I)); n0[j] = 1; s0[j] = succ[i, j]
                lp = lp + (np.log(PG[:, j]) if succ[i, j] else np.log(1 - PG[:, j]))
                w = np.exp(lp - lp.max()); w /= w.sum(); t = float((w * G).sum())
            for q in range(S):
                n2, est = active(succ[i], T[i], s0, n0, lp, PG, kappa, rng)
                ns[q] = np.array(n2) + k1; er[q] = np.array(est) - full[i]
            row[name] = dict(n=ns.mean(0).tolist(), hit=(np.abs(er) <= np.array(EPS) + 1e-12).mean(0).tolist(), bias=er.mean(0).tolist())
        rows.append(row)
    return tag, kind, rows


def main():
    jobs = []
    for tag, _ in BANKS:
        for kind, pat in KINDS:
            f = RAW / pat.format(t=tag.replace(":", ""))
            if f.exists():
                jobs += [(tag, kind, r) for r in json.load(open(f))[:NREP]]
    with Pool(min(64, len(jobs))) as pool:
        res = pool.map(one, jobs, chunksize=1)
    summ = {}
    for tag, kind, rows in res:
        summ.setdefault(tag, {}).setdefault(kind, []).extend(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summ))
    L = [f"# Design-valid stopping (stated 0.95), S={S} replays per agent", "",
         "cell = mean runs / share within eps / 10th percentile over agents of the per-agent share.  paper rule: the "
         "calibrated rule's archived stop (one run per task; on TB 2.0 its labels are majority labels, so its runs and "
         "share are not comparable there).  uniform: no model, attempts drawn uniformly.", ""]
    for tag, lab in BANKS:
        succ, T = attempts(tag)
        for kind, _ in KINDS:
            if kind not in summ.get(tag, {}):
                continue
            rows = summ[tag][kind]; names = ["uniform"] + [k for k in VARIANTS if k in rows[0]]
            L += [f"## {lab} ({T.shape[1]} tasks, {T[0].sum()} runs), {kind}, n={len(rows)}, kappa={np.median([x['kappa'] for x in rows])}", "",
                  "| eps | paper rule | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
            for e, eps in enumerate(EPS):
                c = [f"{eps:.2f}", f"{np.mean([x['rule'][e][0] for x in rows]):.0f} / {np.mean([x['rule'][e][1] for x in rows]):.3f}"]
                for k in names:
                    h = np.array([x[k]["hit"][e] for x in rows])
                    c.append(f"{np.mean([x[k]['n'][e] for x in rows]):.0f} / {h.mean():.3f} / {np.quantile(h, .1):.2f}")
                L.append("| " + " | ".join(c) + " |")
            L += ["", "signed error at 4 pts: " + ", ".join(f"{k} {100 * np.mean([x[k]['bias'][0] for x in rows]):+.2f}" for k in names), ""]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
