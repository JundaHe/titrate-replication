"""tables/ablation.tex: the main-text ablation, one component removed or replaced at a time.

Kendall tau at a tenth of the bank on the five benchmarks, TITRATE against six single-component changes, each paired
over the same 30 splits with a 95% bootstrap interval of the difference.  Sources: attrib_<tag>.json (the component
study of make_tables.py: item parameters from Fluid or ATLAS, MAP ability, randomesque selection) and
sens_shrink_<tag>.json (no shrinkage, lambda=0; no cap on discrimination, at the default lambda).  Each difference is
taken inside the run that produced it, so the reference row is the attrib run and the shrinkage rows are paired with
their own default arm; the two defaults agree to within resampling noise.  The 1PL and exposure-cap ablations have no
per-split records in the same form and stay in the appendix.

Usage: BUDGETCERT_PAPER_DIR=<paper> python -m budgetcert.paper_tables.ablation_main_table
"""
import json
import numpy as np
from budgetcert.paths import RESULTS, PAPER_DIR

BANKS = [("indep_verified", "Verified", 50), ("indep_lite", "Lite", 30), ("halcorebench_hard", "CORE", 4),
         ("haltaubench_airline", r"$\tau$-bench", 5), ("tb2", "TB 2.0", 9)]
ROWS = [  # (label, source, key)
    (r"item parameters $\to$ \fluid's", "attrib", "fluid_items"),
    (r"item parameters $\to$ \atlas's", "attrib", "atlas_items"),
    (r"no shrinkage ($\lambda=0$)", "shrink", "clip|0.0"),
    (r"no cap on discrimination", "shrink", "noclip|10.0"),
    (r"ability estimator $\to$ MAP", "attrib", "map"),
    (r"selection $\to$ randomesque", "attrib", "randomesque"),
]
rng = np.random.default_rng(0)


def ci(d, B=4000):
    bs = [rng.choice(d, len(d)).mean() for _ in range(B)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    A = {t: json.loads((RESULTS / f"attrib_{t}.json").read_text()) for t, _, _ in BANKS}
    S = {t: json.loads((RESULTS / f"sens_shrink_{t}.json").read_text()) for t, _, _ in BANKS}
    ref = {t: np.array(A[t]["ours"][str(K)]) for t, _, K in BANKS}
    lines = [r"\method\ & " + " & ".join(f"{ref[t].mean():.3f}" for t, _, _ in BANKS) + r" \\", r"\midrule"]
    summ = {}
    for lab, src, key in ROWS:
        cells = []
        for t, _, K in BANKS:
            if src == "attrib":
                a, b = np.array(A[t][key][str(K)]), ref[t]
            else:
                K0 = str(S[t]["Ks"][0])
                a = np.array([x["tau"] for x in S[t]["res"][key][K0]])
                b = np.array([x["tau"] for x in S[t]["res"]["clip|10.0"][K0]])
            n = min(len(a), len(b))
            d = a[:n] - b[:n]
            lo, hi = ci(d)
            mark = r"$^{\dagger}$" if hi < 0 else (r"$^{\ast}$" if lo > 0 else "")
            cells.append(f"{d.mean():+.3f}{mark}")
            summ[f"{lab}|{t}"] = dict(delta=float(d.mean()), lo=lo, hi=hi, n=int(n))
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
        print(lab, cells)
    head = " & ".join(f"{lab} ({K})" for _, lab, K in BANKS)
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lccccc}
\toprule
& """ + head + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Ablation: one component removed or replaced at a time.} Kendall $\tau$ at a tenth of the bank (tasks
in parentheses); the first row is \method\ and each row below is the change in $\tau$ when that one component is
swapped, paired over the same 30 splits. $^{\dagger}$/$^{\ast}$: the change is significantly negative/positive (95\%
bootstrap interval). The item parameters are the component that matters; the ability estimator and the selection rule
are interchangeable. Appendix~\ref{app:component-details} extends this to the 1PL, the exposure cap, the second
ability dimension and the rerun components.}
\label{tab:ablation}
\end{table}
"""
    (PAPER_DIR / "tables" / "ablation.tex").write_text(tex)
    (RESULTS / "ablation_main_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
