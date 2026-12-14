"""Dollar cost of the per-agent stopping rule on SWE-bench Verified.

Reads results/stop_cond_agents/indep_verified.json (CAL=cond PER_AGENT=1 stop_rule.py: per split the lambda used, and
per test agent its stopping count). For every test agent whose trajectories report a per-task dollar cost
(data/indep_verified/cost_usd.npy, 35 mini-SWE-agent submissions), the administration is replayed with the same fit
(fit_2pl_lam on the split's training agents with the recorded lambda; maximum information at the posterior mean, as
in stop_rule.curves_signed), the first k_stop selected tasks are priced at that agent's own recorded cost, and the
sum is compared with the agent's cost for the whole bank.
Output: results/stop_dollars.json
"""
import json
import numpy as np

from budgetcert.paths import RESULTS, DATA
from budgetcert.core.method_v1 import P2
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.certificate.cert_eval import load
from budgetcert.core.splits import get_split
from budgetcert.certificate.v9_eval import G

TAG = "indep_verified"


def order(yi, a, b, mu, sd, K):
    PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    used = np.zeros(len(a), bool); lp = -.5 * ((G - mu) / sd) ** 2; th = mu; seq = []
    for _ in range(K):
        P = P2(a, b, th); I = a ** 2 * P * (1 - P); I[used] = -np.inf
        j = int(np.argmax(I)); used[j] = True; seq.append(j)
        lp = lp + (np.log(PG[:, j]) if yi[j] else np.log(1 - PG[:, j]))
        w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
    return seq


def main():
    Y, full = load(TAG); n, N = Y.shape
    C = np.load(DATA / TAG / "cost_usd.npy"); has = np.isfinite(C).all(1)
    rows = json.loads((RESULTS / "stop_cond_agents" / f"{TAG}.json").read_text())
    out = {"n_cost_agents": int(has.sum()), "eps": {}}
    for eps in ("0.04", "0.03", "0.02"):
        recs = []
        for r in rows:
            trn, tst = get_split(TAG, n, r["rep"])
            a, b, th = fit_2pl_lam(Y[trn], r["lam"]); mu, sd = float(th.mean()), float(th.std())
            for ag in r["eps"][eps]["agents"]:
                i = ag["agent"]
                if not has[i]:
                    continue
                k = ag["k_stop"]; seq = order(Y[i], a, b, mu, sd, k)
                recs.append(dict(rep=r["rep"], agent=int(i), k=k, usd_rule=float(C[i, seq].sum()), usd_full=float(C[i].sum())))
        k = np.array([x["k"] for x in recs]); ur = np.array([x["usd_rule"] for x in recs]); uf = np.array([x["usd_full"] for x in recs])
        out["eps"][eps] = dict(n_agent_splits=len(recs), n_agents=len({x["agent"] for x in recs}),
                               k_mean=float(k.mean()), task_share=float(k.mean() / N),
                               usd_rule_mean=float(ur.mean()), usd_full_mean=float(uf.mean()),
                               usd_share=float(ur.sum() / uf.sum()), usd_saved_mean=float((uf - ur).mean()))
        print(eps, out["eps"][eps], flush=True)
    (RESULTS / "stop_dollars.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
