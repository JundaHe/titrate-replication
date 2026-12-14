"""The randomized stopping variant (active_cert.py) when the task pool has changed since the history was collected.

A. New tasks (SWE-bench Verified, Lite; simulated).  A random share f of the tasks is declared new: the training
   agents' outcomes on them are hidden, so the history says nothing about them.  Two treatments:
     neutral   a new task has no item parameters.  Its prediction is the running pass rate of the new tasks already
               drawn for this agent, (1 + s) / (2 + n), known before each draw; its outcome does not update the ability.
     anchor    M_ANCHOR training agents have run the new tasks.  Each new task gets a_j = 1 and a difficulty fitted on
               those agents (abilities from the old tasks, ridge toward the mean old difficulty), and is then treated
               as an old task.
   f = 0 is the unchanged pool; f = 1 has no history at all (neutral only), where the rule should reduce to uniform
   sampling.  Splits and test agents: the first NREP random splits of the archived stop records.
B. Revised tasks (Terminal-Bench 2.0 -> 2.1; real).  Item parameters from all 127 agents of release 2.0; the test
   agents are the 22 agents of release 2.1, which revised tasks and shares no agent with 2.0.  Cost in runs, truth the
   mean attempt pass rate of 2.1.  Compared with uniform draws and with the same rule calibrated inside 2.1
   (16 of its agents, 6 held out, NREP random splits).

Usage: python -m budgetcert.audit.active_pool      Output: results/audit/active_pool/summary.{json,md}
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from budgetcert.certificate.cert_eval import DATA, load
from budgetcert.certificate.v9_eval import G
from budgetcert.core.method_v1 import P2
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.audit import active_cert as AC

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "results" / "rebuttal" / "ability_extrap" / "raw"
OUT = REPO / "results" / "audit" / "active_pool"
EPS, Z, SMIN, MINDRAW, FULL = AC.EPS, AC.Z, AC.SMIN, AC.MINDRAW, AC.FULL
FS = (0.0, 0.1, 0.25, 0.5, 1.0)
M_ANCHOR = 10
NREP = 10
S = 10


def active_new(y, PG, mod, lp0, rng):
    """Single-attempt bank.  mod[j]: task j has item parameters (column j of PG is valid)."""
    N = len(y); used = np.zeros(N, bool); lp = lp0.copy(); w = np.exp(lp - lp.max()); w /= w.sum()
    sn = nn = 0.0; sobs = 0.0; sw = swe = 0.0; ests = []; ws = []
    n_stop = [-1] * len(EPS); out = [np.nan] * len(EPS); t = 0
    while True:
        un = np.where(~used)[0]
        if len(un) == 0 or t >= FULL * N:
            for e in range(len(EPS)):
                if n_stop[e] < 0:
                    n_stop[e] = N; out[e] = y.mean()
            break
        p = np.where(mod[un], w @ PG[:, un], (1 + sn) / (2 + nn)); p = np.clip(p, 1e-6, 1 - 1e-6)
        sg = np.maximum(np.sqrt(p * (1 - p)), SMIN); q = sg / sg.sum()
        pv = np.maximum(p * (1 - p), SMIN ** 2); v = max(((pv / q).sum() - pv.sum()) / N ** 2, 1e-12)
        k = rng.choice(len(un), p=q); j = un[k]
        est = (sobs + p.sum() + (y[j] - p[k]) / q[k]) / N
        om = 1.0 / v; sw += om; swe += om * est; ests.append(est); ws.append(om); t += 1
        used[j] = True; sobs += y[j]
        if mod[j]:
            lp = lp + (np.log(PG[:, j]) if y[j] else np.log(1 - PG[:, j])); w = np.exp(lp - lp.max()); w /= w.sum()
        else:
            sn += y[j]; nn += 1
        if t < MINDRAW:
            continue
        mean = swe / sw; wa = np.array(ws); ea = np.array(ests)
        se = np.sqrt(max(1.0 / sw, (wa ** 2 * (ea - mean) ** 2).sum() / sw ** 2))
        for e, eps in enumerate(EPS):
            if n_stop[e] < 0 and Z * se <= eps:
                n_stop[e] = t; out[e] = mean
        if min(n_stop) >= 0:
            break
    return n_stop, out


def part_a(args):
    tag, r = args
    Y, full = load(tag); N = Y.shape[1]; trn = np.array(r["trn"]); tst = [x["agent"] for x in r["eps"]["0.04"]["agents"]]
    res = {}
    for f in FS:
        rng = np.random.default_rng(5000 + 97 * r["rep"] + int(1000 * f))
        new = np.zeros(N, bool); new[rng.choice(N, int(round(f * N)), replace=False)] = True; old = ~new
        PG = np.full((len(G), N), 0.5); lp0 = np.zeros(len(G)); PGa = None
        if old.sum() >= 20:
            a, b, th = fit_2pl_lam(Y[trn][:, old], r["lam"]); lp0 = -.5 * ((G - th.mean()) / th.std()) ** 2
            PG[:, old] = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
            if new.any():                                          # anchor: a = 1, difficulty from M_ANCHOR agents
                A = rng.choice(len(trn), M_ANCHOR, replace=False); ta = th[A]; Ya = Y[trn[A]][:, new]
                bn = np.full(new.sum(), b.mean())
                for _ in range(30):
                    P = 1 / (1 + np.exp(-(ta[:, None] - bn[None, :])))
                    bn -= ((Ya - P).sum(0) - (bn - b.mean())) / ((P * (1 - P)).sum(0) + 1.0)
                PGa = PG.copy(); PGa[:, new] = np.clip(P2(np.ones(new.sum())[None, :], bn[None, :], G[:, None]), 1e-6, 1 - 1e-6)
        modes = {"neutral": (PG, old)}
        if PGa is not None:
            modes["anchor"] = (PGa, np.ones(N, bool))
        for name, (pg, mod) in modes.items():
            ns, hit, bias = [], [], []
            for i in tst:
                y = Y[i].astype(float)
                for _ in range(S):
                    n2, est = active_new(y, pg, mod, lp0, rng)
                    ns.append(n2); hit.append(np.abs(np.array(est) - full[i]) <= np.array(EPS) + 1e-12); bias.append(np.array(est) - full[i])
            res[f"{f}|{name}"] = dict(n=np.mean(ns, 0).tolist(), hit=np.mean(hit, 0).tolist(), bias=np.mean(bias, 0).tolist(), m=len(ns))
    return "A", tag, res


def part_b(args):
    kind, rep = args
    D2, D21 = DATA / "indep_tbench2", DATA / "indep_tbench2_1"
    s2, t2 = np.load(D2 / "successes.npy").astype(int), np.load(D2 / "trials.npy").astype(int)
    s1, t1 = np.load(D21 / "successes.npy").astype(int), np.load(D21 / "trials.npy").astype(int)
    rng = np.random.default_rng(7000 + rep)
    if kind == "from_2.0":
        st, tt = s2, t2; tst = np.arange(len(s1))
    else:                                                           # calibrated inside 2.1
        q = rng.permutation(len(s1)); st, tt = s1[q[:16]], t1[q[:16]]; tst = q[16:]
    Yt = (st / tt > 0.5).astype(float)
    a, b, th = fit_2pl_lam(Yt, 1.0)
    PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6); lp0 = -.5 * ((G - th.mean()) / th.std()) ** 2
    kappa = AC.pick_kappa(st, tt, P2(a[None, :], b[None, :], th[:, None]))
    z = np.zeros(s1.shape[1]); out = {"active": [], "uniform": []}
    for i in tst:
        truth = (s1[i] / t1[i]).mean()
        for _ in range(S if kind == "within_2.1" else 5):
            n2, est = AC.active(s1[i], t1[i], z, z, lp0, PG, kappa, rng)
            out["active"].append((n2, (np.abs(np.array(est) - truth) <= np.array(EPS) + 1e-12).tolist(), (np.array(est) - truth).tolist()))
            n3, er = AC.uniform(s1[i], t1[i], rng)
            out["uniform"].append((n3, (np.abs(np.array(er)) <= np.array(EPS) + 1e-12).tolist(), list(er)))
    return "B", kind, dict(kappa=kappa, **{k: dict(n=np.mean([x[0] for x in v], 0).tolist(), hit=np.mean([x[1] for x in v], 0).tolist(),
                                                     bias=np.mean([x[2] for x in v], 0).tolist(), m=len(v)) for k, v in out.items()})


def run(j):
    return (part_a if j[0] == "A" else part_b)(j[1])


def main():
    jobs = []
    for tag in ("indep_verified", "indep_lite"):
        jobs += [("A", (tag, r)) for r in json.load(open(RAW / f"{tag}_random.json"))[:NREP]]
    jobs += [("B", ("from_2.0", rep)) for rep in range(NREP)] + [("B", ("within_2.1", rep)) for rep in range(3 * NREP)]
    with Pool(min(60, len(jobs))) as pool:
        res = pool.map(run, jobs, chunksize=1)
    agg = {}
    for part, key, d in res:
        for k, v in (d.items() if part == "A" else [(kk, d[kk]) for kk in ("active", "uniform")]):
            agg.setdefault(f"{part}|{key}|{k}", []).append(v)
    summ = {k: dict(n=np.average([x["n"] for x in v], 0, [x["m"] for x in v]).tolist(),
                    hit=np.average([x["hit"] for x in v], 0, [x["m"] for x in v]).tolist(),
                    bias=np.average([x["bias"] for x in v], 0, [x["m"] for x in v]).tolist(), m=int(sum(x["m"] for x in v))) for k, v in agg.items()}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    cell = lambda d: " | ".join(f"{d['n'][e]:.0f} / {d['hit'][e]:.3f}" for e in range(3))
    L = ["# Randomized variant when the task pool has changed (stated 0.95)", "", "cell = mean runs / share within eps, for eps = 4, 3, 2 points", "",
         "## A. A share f of the tasks is new (no history)", "", "| bank | f | treatment | eps=4 | eps=3 | eps=2 | signed err at 4 (pts) |", "|---|---|---|---|---|---|---|"]
    for tag in ("indep_verified", "indep_lite"):
        for f in FS:
            for name in ("neutral", "anchor"):
                k = f"A|{tag}|{f}|{name}"
                if k in summ:
                    L.append(f"| {tag} | {f} | {name} | {cell(summ[k])} | {100 * summ[k]['bias'][0]:+.2f} |")
    L += ["", "## B. Terminal-Bench 2.1 agents (89 tasks, 445 runs)", "", "| item parameters | rule | eps=4 | eps=3 | eps=2 | signed err at 4 (pts) |", "|---|---|---|---|---|---|"]
    for kind in ("from_2.0", "within_2.1"):
        for name in ("active", "uniform"):
            k = f"B|{kind}|{name}"; L.append(f"| {kind} | {name} | {cell(summ[k])} | {100 * summ[k]['bias'][0]:+.2f} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
