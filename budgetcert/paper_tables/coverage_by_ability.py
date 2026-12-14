"""tables/coverage_ability.tex: is the realized reliability of the stopping rule uniform across agents of different ability?

The 0.95 the rule states is a share over held-out agents.  A share can hide a systematic miss: a rule that covers
strong agents at 1.00 and weak ones at 0.80 averages 0.90.  Using the per-agent records of stop_rule.py (PER_AGENT=1,
results/stop_cond_agents), test agents of every split are pooled and cut into terciles by their true full-bank pass
rate; the share within epsilon and the mean stopping count are reported per tercile, with a bootstrap interval over
splits.  Same rule, same splits, same numbers as Table tab:stop; this only disaggregates them.

Usage: BUDGETCERT_PAPER_DIR=<paper> python -m budgetcert.paper_tables.coverage_by_ability
"""
import json
import numpy as np
from budgetcert.paths import RESULTS, PAPER_DIR

BANKS = [("indep_verified", "Verified"), ("indep_lite", "Lite"), ("halcorebench_hard", "CORE"),
         ("haltaubench_airline", r"$\tau$-bench"), ("tb2", "TB 2.0")]
EPS = ("0.04", "0.03", "0.02")
rng = np.random.default_rng(0)


def main():
    rows, summ = [], {}
    for tag, lab in BANKS:
        f = RESULTS / "stop_cond_agents" / f"{tag}.json"
        if not f.exists():
            print("missing", f); continue
        R = json.loads(f.read_text())
        cells = []
        for e in EPS:
            recs = [(r["rep"], a["truth"], a["k_stop"], abs(a["err"]) <= float(e)) for r in R for a in r["eps"][e]["agents"]]
            truth = np.array([x[1] for x in recs]); edges = np.quantile(truth, [1 / 3, 2 / 3])
            terc = np.digitize(truth, edges)                      # 0 weak, 1 middle, 2 strong
            reps = np.array([x[0] for x in recs]); hit = np.array([x[3] for x in recs], float); k = np.array([x[2] for x in recs], float)
            for c in range(3):
                m = terc == c
                per_rep = np.array([hit[m & (reps == r)].mean() for r in sorted(set(reps)) if (m & (reps == r)).any()])
                bs = [rng.choice(per_rep, len(per_rep)).mean() for _ in range(2000)]
                lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
                cells.append(f"{hit[m].mean():.2f} [{lo:.2f}, {hi:.2f}] ({k[m].mean():.0f})")
                summ[f"{tag}|{e}|{c}"] = dict(hit=float(hit[m].mean()), lo=float(lo), hi=float(hi), k=float(k[m].mean()), n=int(m.sum()))
            print(f"{lab:10s} eps={e}: " + " | ".join(cells[-3:]))
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{l""" + "ccc" * len(EPS) + r"""}
\toprule
& \multicolumn{3}{c}{$\varepsilon = 4$ points} & \multicolumn{3}{c}{$\varepsilon = 3$ points} & \multicolumn{3}{c}{$\varepsilon = 2$ points} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Benchmark & weak third & middle & strong third & weak third & middle & strong third & weak third & middle & strong third \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{\textbf{Realized reliability of the stopping rule by agent ability.} Test agents of all 30 splits are pooled and cut into terciles by their true full-bank pass rate. Each cell: the share within $\varepsilon$ in that tercile, a 95\% bootstrap interval over splits, and in parentheses the mean stopping count.}
\label{tab:coverage_ability}
\end{table}
"""
    (PAPER_DIR / "tables" / "coverage_ability.tex").write_text(tex)
    (RESULTS / "coverage_by_ability_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
