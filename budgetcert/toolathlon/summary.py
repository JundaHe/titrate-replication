"""Summarise the Toolathlon runs: reruns (dyn_repeat), the default stopping rule (ability_extrap) and the
randomized variant (active_cert).  Paired bootstrap over the 30 splits, 2000 resamples.
Output: results/toolathlon_summary.{json,md}.  Usage: python -m budgetcert.toolathlon.summary
"""
import json

import numpy as np

from budgetcert.paths import RESULTS

R = RESULTS


def boot(d, rng, B=2000):
    d = np.asarray(d); m = rng.integers(0, len(d), (B, len(d)))
    return float(d.mean()), *np.percentile(d[m].mean(1), [2.5, 97.5]).tolist()


def main():
    rng = np.random.default_rng(0); out = {}; L = ["# Toolathlon (22 models x 108 tasks x 3 runs; 324 runs per official evaluation)", ""]
    rows = sum((json.loads(f.read_text()) for f in sorted((R / "dyn_repeat_indep_toolathlon").glob("r*.json"))), [])
    budgets = sorted(rows[0]["arms"]["ours"], key=int)
    L += [f"## Reruns, {len(rows)} splits: score MAE in points", "", "| runs | uniform | binomial 2PL | ours | ours - uniform [95%] | ours - binomial [95%] |", "|---|---|---|---|---|---|"]
    out["reruns"] = {}
    for C in budgets:
        g = {a: np.array([r["arms"][a][C]["mae"] for r in rows]) * 100 for a in ("uniform", "binom-2PL", "ours")}
        du, dbn = boot(g["ours"] - g["uniform"], rng), boot(g["ours"] - g["binom-2PL"], rng)
        out["reruns"][C] = dict(uniform=g["uniform"].mean(), binom=g["binom-2PL"].mean(), ours=g["ours"].mean(), d_uniform=du, d_binom=dbn,
                                tau={a: float(np.mean([r["arms"][a][C]["tau"] for r in rows])) for a in ("uniform", "binom-2PL", "ours")})
        L.append(f"| {C} | {g['uniform'].mean():.2f} | {g['binom-2PL'].mean():.2f} | {g['ours'].mean():.2f} | "
                 f"{du[0]:+.2f} [{du[1]:+.2f}, {du[2]:+.2f}] | {dbn[0]:+.2f} [{dbn[1]:+.2f}, {dbn[2]:+.2f}] |")
    # runs our allocation needs to match uniform at each budget (linear interpolation on our mean curve)
    xs = np.array([int(c) for c in budgets]); ours = np.array([out["reruns"][c]["ours"] for c in budgets])
    L += ["", "Runs our allocation needs for uniform's error at each budget:"]
    for c in budgets:
        target = out["reruns"][c]["uniform"]; k = np.where(ours <= target)[0]
        need = None if not len(k) else (xs[0] if k[0] == 0 else float(np.interp(target, [ours[k[0]], ours[k[0] - 1]], [xs[k[0]], xs[k[0] - 1]])))
        out["reruns"][c]["ours_runs_for_uniform"] = need
        L.append(f"- uniform at {c} runs ({target:.2f} pts): ours needs {'n/a' if need is None else f'{need:.0f}'} runs")
    L += ["", "## Stopping rules (stated 0.95): mean runs / share within eps", ""]
    S = json.loads((R.parent / "results/audit/active_cert_indep_toolathlon/summary.json").read_text()) if False else \
        json.loads((R / "audit/active_cert_indep_toolathlon/summary.json").read_text())["indep_toolathlon"]
    out["stop"] = {}
    L += ["| test agents | eps | default rule (tasks x 3 runs) | randomized variant | no task model |", "|---|---|---|---|---|"]
    for kind, rr in S.items():
        for e, eps in enumerate((4, 3, 2)):
            dr = (3 * np.mean([x["rule"][e][0] for x in rr]), np.mean([x["rule"][e][1] for x in rr]))
            av = (np.mean([x["active_k0"]["n"][e] for x in rr]), np.mean([x["active_k0"]["hit"][e] for x in rr]))
            un = (np.mean([x["uniform"]["n"][e] for x in rr]), np.mean([x["uniform"]["hit"][e] for x in rr]))
            out["stop"][f"{kind}|{eps}"] = dict(default=dr, randomized=av, uniform=un)
            L.append(f"| {kind} | {eps} | {dr[0]:.0f} / {dr[1]:.2f} | {av[0]:.0f} / {av[1]:.2f} | {un[0]:.0f} / {un[1]:.2f} |")
    (R / "toolathlon_summary.json").write_text(json.dumps(out, indent=1, default=float))
    (R / "toolathlon_summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
