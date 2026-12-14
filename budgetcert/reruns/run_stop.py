"""H4 (pre-registered 2026-09-13): stopping by runs on a leaderboard with repeated attempts.

Terminal-Bench 2.0, the same 30 agent splits and the same archived-attempt replay as experiment 6 (dyn_repeat.py).
A new agent first runs every task once (89 runs); further runs are allocated in batches of 8 by our expected variance
reduction ("ours" arm).  After every batch the posterior SD of the predicted official score is drawn from the same
posterior sampler as the 90% interval of experiment 6, and the rule stops the first time z_{0.95} · SD <= ε, for
ε in {3, 2, 1} points.  No margin is added (uncalibrated version first, as pre-registered).

Per split and new agent the script records, after every batch, the estimate and SD under our allocation and the
estimate under uniform reruns, so that the pre-registered comparisons (fixed run count at the rule's mean, and uniform
reruns) can be read off without rerunning.  Output: results/run_stop/r<from>-<to>.json.

Usage: ~/envs-ptacpu/bin/python -m budgetcert.reruns.run_stop <rep_from> <rep_to>
"""
import sys, json, time, os
import numpy as np
from budgetcert.paths import RESULTS
from budgetcert.core import repeat_irt as RI
from budgetcert.reruns.dyn_repeat import Model, S, T, n, N, BATCH, GT

CAL = os.environ.get("CAL", "none")     # cond = H5: margin factor r(s) calibrated on internal splits of the calibration pool
OUT = RESULTS / ("run_stop_cond" if CAL == "cond" else "run_stop"); OUT.mkdir(parents=True, exist_ok=True)
N_INNER = 3
Z = 1.645
ALPHA = 0.05
EPS = (0.03, 0.02, 0.01)
RMAX = 356          # same last checkpoint as experiment 6
B = 200


def post_sd(mdl, W, y, r, t, rng):
    """SD of the official score under the posterior: sample θ, the cell nodes and the remaining attempts."""
    wt = W.sum((1, 2)) / N
    th = rng.choice(len(GT), size=B, p=wt / wt.sum())
    sc = np.zeros(B)
    for b_, g in enumerate(th):
        wk = W[g] / np.maximum(W[g].sum(1, keepdims=True), 1e-300)
        k = (wk.cumsum(1) > rng.random((N, 1))).argmax(1)
        p = mdl.p[g, np.arange(N), k]
        rem = rng.binomial((t - r).astype(int), p)
        sc[b_] = np.mean((y + rem) / t)
    return float(sc.std(ddof=1))


def trajectories(rec, t, mdl, order, rng):
    """Batch-by-batch curves for our allocation (estimate, SD) and uniform reruns (estimate)."""
    tf = t.astype(float)
    # ours
    r = np.ones(N, int); y = rec[:, 0].astype(int).copy(); used = N
    s, W = mdl.estimate(y.astype(float), r.astype(float), tf)
    ours = [(used, s, post_sd(mdl, W, y, r, t, rng))]
    while used < RMAX:
        k = min(BATCH, RMAX - used)
        g = mdl.gain(W, r.astype(float), tf)
        picks = [j for j in np.argsort(-g)[:k] if np.isfinite(g[j])]
        if len(picks) < k:
            break
        for j in picks:
            y[j] += rec[j, r[j]]; r[j] += 1
        used += k
        s, W = mdl.estimate(y.astype(float), r.astype(float), tf)
        ours.append((used, s, post_sd(mdl, W, y, r, t, rng)))
    # uniform reruns with the cell mean, same batch grid
    r = np.ones(N, int); y = rec[:, 0].astype(int).copy(); used = N
    unif = [(used, float(np.mean(y / r)))]
    lvl, idx = 2, 0
    while used < RMAX:
        k = min(BATCH, RMAX - used); picks = []
        while len(picks) < k:
            if idx >= N:
                lvl += 1; idx = 0
                if lvl > t.max():
                    break
            j = order[lvl][idx]; idx += 1
            if r[j] < lvl and r[j] < t[j] and j not in picks:
                picks.append(j)
        if len(picks) < k:
            break
        for j in picks:
            y[j] += rec[j, r[j]]; r[j] += 1
        used += k
        unif.append((used, float(np.mean(y / r))))
    return ours, unif


def make_rec(i, rng):
    tmax = int(T[i].max())
    rec = np.zeros((N, tmax), int)
    for j in range(N):
        rec[j, :T[i, j]] = rng.permutation(np.r_[np.ones(S[i, j]), np.zeros(T[i, j] - S[i, j])])
    return rec


def calibrate(trn, truth, rng, rep):
    """H5: on internal splits of the calibration pool, run the H4 procedure on held-out calibration agents and collect
    (statistic s = Z·SD, realized error e) after every batch; return the decile-binned 0.95 quantile of e/s and, for
    each ε, the mean signed error at the internal agents' own stopping run (by tertile of the stopping count)."""
    pairs = []; traj = []
    for q in range(N_INNER):
        pm = rng.permutation(len(trn)); A, Bs = trn[pm[: int(.75 * len(trn))]], trn[pm[int(.75 * len(trn)):]]
        a, b, sg = RI.fit_items(S[A], T[A], True)
        mdlA = Model(a.numpy(), b.numpy(), sg.numpy())
        order = {lv: rng.permutation(N) for lv in range(2, int(T.max()) + 1)}
        for i in Bs:
            ours, _ = trajectories(make_rec(i, rng), T[i], mdlA, order, np.random.default_rng(rep * 1000 + 500 + int(i)))
            traj.append((ours, float(truth[i])))
            pairs += [(Z * sd, abs(s - truth[i])) for _, s, sd in ours]
    ss = np.array([x[0] for x in pairs]); ee = np.array([x[1] for x in pairs])
    edges = np.quantile(ss, np.linspace(0, 1, 11)); idx = np.clip(np.searchsorted(edges, ss, side="right") - 1, 0, 9)
    ratio = np.array([np.quantile(ee[idx == c] / np.maximum(ss[idx == c], 1e-12), 1 - ALPHA) if (idx == c).sum() >= 20 else np.nan for c in range(10)])
    glob_q = np.quantile(ee / np.maximum(ss, 1e-12), 1 - ALPHA); ratio = np.where(np.isnan(ratio), glob_q, ratio)
    def rhat(s):
        return float(ratio[int(np.clip(np.searchsorted(edges, s, side="right") - 1, 0, 9))])
    bias = {}
    for eps in EPS:
        st = [(u, s - tr) for ours, tr in traj for u, s, sd in [next(((u, s, sd) for u, s, sd in ours if rhat(Z * sd) * Z * sd <= eps), ours[-1])]]
        us = np.array([u for u, _ in st]); es = np.array([e for _, e in st])
        cuts = np.quantile(us, [0, 1 / 3, 2 / 3, 1.0]); cuts[0] -= 1; cuts[-1] += 1
        bias[eps] = (cuts, [float(es[(us > cuts[k]) & (us <= cuts[k + 1])].mean()) if ((us > cuts[k]) & (us <= cuts[k + 1])).any() else 0.0 for k in range(3)])
    return rhat, bias


def run(rep):
    rng = np.random.default_rng(71000 + rep)
    pm = np.random.default_rng(20000 + rep).permutation(n); trn, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
    truth = (S / T).mean(1)
    a, b, sg = RI.fit_items(S[trn], T[trn], True)
    mdl = Model(a.numpy(), b.numpy(), sg.numpy())
    order = {lv: rng.permutation(N) for lv in range(2, int(T.max()) + 1)}
    rhat, bias = (calibrate(trn, truth, np.random.default_rng(72000 + rep), rep) if CAL == "cond" else (None, None))
    agents = []
    for i in tst:
        rec = make_rec(i, rng)
        ours, unif = trajectories(rec, T[i], mdl, order, np.random.default_rng(rep * 1000 + int(i)))
        stops = {}
        for eps in EPS:
            if CAL == "cond":
                hit = next(((u, s) for u, s, sd in ours if rhat(Z * sd) * Z * sd <= eps), None)
                if hit:
                    cuts, bs = bias[eps]; k = int(np.clip(np.searchsorted(cuts, hit[0], side="left") - 1, 0, 2))
                    hit = (hit[0], hit[1] - bs[k])
            else:
                hit = next(((u, s) for u, s, sd in ours if Z * sd <= eps), None)
            stops[str(eps)] = dict(runs=hit[0] if hit else None, est=hit[1] if hit else None,
                                   err=(abs(hit[1] - truth[i]) if hit else None))
        agents.append(dict(agent=int(i), truth=float(truth[i]), ours=[(u, s, sd) for u, s, sd in ours],
                           uniform=[(u, s) for u, s in unif], stop=stops))
    return {"rep": rep, "agents": agents}


if __name__ == "__main__":
    r0, r1 = int(sys.argv[1]), int(sys.argv[2])
    rows = []; t0 = time.time()
    for rep in range(r0, r1):
        rows.append(run(rep))
        st = rows[-1]["agents"]
        print(f"rep {rep} done ({time.time()-t0:.0f}s): " + "  ".join(
            f"ε={e}: stop {np.mean([a['stop'][str(e)]['runs'] or RMAX for a in st]):.0f} runs, hit "
            f"{np.mean([(a['stop'][str(e)]['err'] is not None and a['stop'][str(e)]['err'] <= e) for a in st]):.2f}" for e in EPS), flush=True)
        (OUT / f"r{r0:02d}-{r1:02d}.json").write_text(json.dumps(rows))
