"""tables/operating.tex: the three ways an evaluator can pick a budget, side by side.

One row per benchmark per way of choosing how many tasks to run, at a stated tolerance:

  a tenth of the bank   the convention.  The count is known before anything runs, and the reliability it delivers is
                        whatever the bank happens to give.
  best baseline,        no released baseline states when to stop, so each is granted the smallest budget at which its
  in hindsight          own curve already keeps 0.90 of test agents within epsilon.  That budget is read off the 30
                        splits after the fact, so it is a lower bound on what any stopping rule could cost that
                        baseline, and it cannot be known before the agents run.
  TITRATE               the calibrated per-agent rule.  The count follows from the tolerance; the rule and its margin
                        are fixed before the test agent runs, the count depends on its outcomes, and the rule states 0.95.

Sources: stopping_table_summary.json (our count, our realized share, and the share a tenth of the bank delivers for
every method) and the hindsight budgets computed exactly as in stop_compare.py.

Usage: BUDGETCERT_PAPER_DIR=<paper> python -m budgetcert.paper_tables.operating_table
"""
import json
import numpy as np
from budgetcert.paths import RESULTS, PAPER_DIR
from budgetcert.paper_tables.stop_compare import BENCH, METHODS, curves, oracle

EPS = 0.04


def main():
    stop = json.loads((RESULTS / "stopping_table_summary.json").read_text())
    atlas = json.loads((RESULTS / "atlas_stop_summary.json").read_text())      # ATLAS's own rule, scored on the score
    rows, summ = [], {}
    for tag, lab, N in BENCH:
        s = stop.get(f"{tag}|{EPS:.2f}")
        if not s:
            continue
        a = atlas.get(f"{tag}|0.1")                                            # its tightest threshold, the one that suits it best
        share10 = s["share10"]
        best = max([share10["ours"], s["hit_stop"]] + ([a["hit4"]] if a else []))
        def met(v):                                     # bold the highest reliability in the row, whichever rule holds it
            return rf"\textbf{{{v:.2f}}}" if v >= best - 5e-3 else f"{v:.2f}"
        cheaper = a and s["k"] <= a["items"] - .5       # bold our count only where it is strictly below ATLAS's
        cells = [f"{s['K10']}", met(share10["ours"])]
        cells += [f"{a['items']:.0f}", met(a["hit4"])] if a else ["--", "--"]
        cells += [rf"\textbf{{{s['k']:.0f}}}" if cheaper else f"{s['k']:.0f}", met(s["hit_stop"])]
        rows.append(f"{lab} ({N}) & " + " & ".join(cells) + r" \\")
        summ[tag] = dict(tenth_k=s["K10"], tenth_met=share10["ours"], ours_k=s["k"], ours_met=s["hit_stop"],
                         atlas_k=a["items"] if a else None, atlas_met=a["hit4"] if a else None)
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{2}{c}{A tenth of the tasks} & \multicolumn{2}{c}{\atlas, $\se(\hat\theta)\le0.1$} & \multicolumn{2}{c}{\method, $\varepsilon=4$ points} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Benchmark (tasks) & tasks & met & tasks & met & tasks & met \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Three budget rules at a four-point tolerance.} \emph{met}: share of test agents within four points of their full-benchmark score. A tenth: \method\ on a budget fixed at 10\% of the tasks, without the stopping rule. \atlas: the tightest threshold in its paper. \method\ states 0.95. Bold: highest reliability in the row, and \method's count where below \atlas's.}
\label{tab:operating}
\end{table}
"""
    (PAPER_DIR / "tables" / "operating.tex").write_text(tex)
    (RESULTS / "operating_summary.json").write_text(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
