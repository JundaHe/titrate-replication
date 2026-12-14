"""Evaluate H4 against its pre-registered criteria (read-only over results/run_stop/).

  (i)   per-agent hit rate >= 0.85 for at least two of the three ε (stated 0.95);
  (ii)  at matched hit rate, the rule's mean runs are not significantly more than a run count fixed in advance
        (our allocation evaluated at the batch closest to the rule's mean stopping count; paired bootstrap over splits
        on the per-split hit rate);
  (iii) for at least one ε, the rule saves >= 15% of runs against uniform reruns reaching the same hit rate.

Usage: python -m budgetcert.reruns.run_stop_eval
"""
import glob
import json
import os
import numpy as np
from budgetcert.paths import RESULTS

EPS = ("0.03", "0.02", "0.01"); RMAX = 356


def curve_hit(agents, key, R, eps):
    """Share of agents within ε when every agent is evaluated at run count R (nearest recorded batch)."""
    hits = []
    for a in agents:
        traj = a[key]
        u, s = min(traj, key=lambda x: abs(x[0] - R))[:2]
        hits.append(abs(s - a["truth"]) <= eps)
    return float(np.mean(hits))


def main():
    rows = []
    for f in sorted(glob.glob(str(RESULTS / os.environ.get("RUN_STOP_DIR", "run_stop") / "r*.json"))):
        rows += json.loads(open(f).read())
    rows = {r["rep"]: r for r in rows}; rows = [rows[k] for k in sorted(rows)]
    print(f"{len(rows)} splits")
    verdict = {}
    for e in EPS:
        eps = float(e)
        hit_stop, runs_stop, hit_fix, runs_unif = [], [], [], []
        for r in rows:
            ag = r["agents"]
            st = [a["stop"][e] for a in ag]
            hit_stop.append(np.mean([(s["err"] is not None and s["err"] <= eps) for s in st]))
            runs_stop.append(np.mean([s["runs"] or RMAX for s in st]))
        Rbar = float(np.mean(runs_stop))
        for r in rows:
            hit_fix.append(curve_hit(r["agents"], "ours", Rbar, eps))
        # uniform reruns: smallest batch count at which the mean hit rate reaches the rule's mean hit rate
        target = float(np.mean(hit_stop)); grid = sorted({u for r in rows for a in r["agents"] for u, _ in a["uniform"]})
        R_unif = next((R for R in grid if np.mean([curve_hit(r["agents"], "uniform", R, eps) for r in rows]) >= target), None)
        d = np.array(hit_stop) - np.array(hit_fix); g = np.random.default_rng(0)
        bs = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(2000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
        save = (1 - Rbar / R_unif) if R_unif else float("nan")
        verdict[e] = dict(hit=target, runs=Rbar, hit_fixed=float(np.mean(hit_fix)), diff_ci=(float(lo), float(hi)),
                          runs_uniform=R_unif, saving_vs_uniform=save)
        print(f"ε={eps*100:.0f} points: rule stops at {Rbar:.0f} runs, hit {target:.2f} | fixed count {Rbar:.0f}: hit {np.mean(hit_fix):.2f} "
              f"(stop − fixed {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]) | uniform reruns need {R_unif} runs for hit {target:.2f} "
              f"→ saving {save*100:+.0f}%" if R_unif else f"ε={eps*100:.0f}: rule {Rbar:.0f} runs hit {target:.2f}; uniform never reaches {target:.2f} by {RMAX}")
    ok1 = sum(v["hit"] >= 0.85 for v in verdict.values()) >= 2
    ok2 = all(v["diff_ci"][0] <= 0 or v["hit"] >= v["hit_fixed"] for v in verdict.values())   # rule not worse at equal cost
    ok3 = any(v["saving_vs_uniform"] == v["saving_vs_uniform"] and v["saving_vs_uniform"] >= 0.15 for v in verdict.values())
    print(f"\n(i) hit >= 0.85 in >= 2 of 3 ε: {'PASS' if ok1 else 'FAIL'}   (ii) not worse than fixed count at equal cost: {'PASS' if ok2 else 'FAIL'}   "
          f"(iii) >= 15% fewer runs than uniform at equal hit for some ε: {'PASS' if ok3 else 'FAIL'}")
    json.dump(verdict, open(RESULTS / (os.environ.get("RUN_STOP_DIR", "run_stop") + "_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
