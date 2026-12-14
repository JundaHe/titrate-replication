"""tables/fold4.tex: the protocol of the paper (30 random 75/25 splits) against k-fold cross-validation.

Three resampling schemes on the same data, the same fitted models and the same budgets: the 30 random splits used
throughout, one 4-fold partition (tag <base>@fold4), and five independent 4-fold partitions (<base>@fold4x5, 20 folds,
every agent tested once per partition). Reported at a tenth of the bank: the score error of our method, of the
classical panel and of the mid-range panel, and the paired difference between ours and the classical panel with a 95%
bootstrap interval. For the repeated folds the interval is a cluster bootstrap over partitions, because the four folds
of one partition share three quarters of their training agents.

Usage: BUDGETCERT_PAPER_DIR=<paper> python -m budgetcert.paper_tables.fold4_table
"""
import json
import numpy as np
from budgetcert.paths import RESULTS, PAPER_DIR

BENCH = [("indep_verified", "SWE-bench Verified", 500), ("indep_lite", "SWE-bench Lite", 300),
         ("halcorebench_hard", "CORE-bench Hard", 45), ("haltaubench_airline", r"$\tau$-bench airline", 50),
         ("indep_pro14", "SWE-bench Pro", 730), ("tb2", "Terminal-Bench 2.0", 89)]
SCHEMES = [("", "30 random splits"), ("@fold4", "one 4-fold partition"), ("@fold4x5", "five 4-fold partitions")]
rng = np.random.default_rng(0)


def budget(N):
    return max(2, int(round(0.1 * N)))


def ours(tag, K):
    f = RESULTS / "score_pred_v12" / f"{tag}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {r["rep"]: 100 * float(np.mean(np.abs(np.array(r["K"][str(K)]["mix"]) - np.array(r["truth"]))))
            for r in d["rows"] if str(K) in r["K"]}


def panel(meth, tag, K):
    f = RESULTS / meth / f"{tag}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    out = {r["rep"]: 100 * float(np.mean(np.abs(np.array(r["K"][str(K)]["est"]) - np.array(r["K"][str(K)]["truth"]))))
           for r in d["rows"] if str(K) in r["K"] and "est" in r["K"][str(K)]}
    return out or None


def interval(d, clusters=None):
    """95% bootstrap interval of the mean; resample partitions when the folds inside one are dependent."""
    if clusters is None:
        bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    else:
        g = d.reshape(clusters, -1).mean(1)
        bs = [rng.choice(g, clusters).mean() for _ in range(4000)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    rows, summ = [], {}
    for tag, lab, N in BENCH:
        K = budget(N)
        first = True
        for suf, slab in SCHEMES:
            o, c, m = ours(tag + suf, K), panel("ctt", tag + suf, K), panel("mr", tag + suf, K)
            if o is None or c is None:
                continue
            reps = sorted(set(o) & set(c))
            d = np.array([o[r] - c[r] for r in reps])
            lo, hi = interval(d, clusters=5 if suf == "@fold4x5" else None)
            mark = "" if lo <= 0 <= hi else (r"$^{\ast}$" if hi < 0 else r"$^{\dagger}$")
            head = rf"\multirow{{3}}{{*}}{{{lab} ({N})}}" if first else ""
            rows.append(f"{head} & {slab} & {len(reps)} & {np.mean(list(o.values())):.2f} & "
                        f"{np.mean(list(c.values())):.2f} & " + (f"{np.mean(list(m.values())):.2f}" if m else "--") +
                        f" & {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]{mark} \\\\")
            summ[f"{tag}|{suf or 'random'}"] = dict(n=len(reps), ours=float(np.mean(list(o.values()))),
                                                    ctt=float(np.mean(list(c.values()))), diff=float(d.mean()),
                                                    lo=lo, hi=hi)
            first = False
        rows.append(r"\midrule")
    if rows and rows[-1] == r"\midrule":
        rows.pop()
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{llrrrrl}
\toprule
& & & \multicolumn{3}{c}{Score MAE at 10\% of the benchmark} & \\
\cmidrule(lr){4-6}
Benchmark (tasks) & Resampling & Folds & Ours & CTT subset & Mid-range & Ours $-$ CTT \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{The conclusions under $k$-fold cross-validation.} The same data, models and budgets, resampled three
ways: the 30 random 75/25 splits used throughout; one 4-fold partition, in which every agent is a test agent exactly
once; and five independent 4-fold partitions. Paired differences carry a 95\% bootstrap interval, taken over
partitions for the repeated folds because the four folds of one partition share three quarters of their training
agents. $^{\ast}$: ours significantly lower; $^{\dagger}$: significantly higher. A single 4-fold partition is a single
draw, and on the two small banks it lands far from both other schemes; five partitions remove that swing. The one
conclusion that does not survive is our advantage over the classical panel on CORE-bench Hard, which is significant
over the random splits and absent over the repeated folds.}
\label{tab:fold4}
\end{table}
"""
    (PAPER_DIR / "tables" / "fold4.tex").write_text(tex)
    (RESULTS / "fold4_summary.json").write_text(json.dumps(summ, indent=1))
    print("\n".join(rows))


if __name__ == "__main__":
    main()
