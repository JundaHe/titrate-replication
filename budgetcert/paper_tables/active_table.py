"""Table: the randomized (design-valid) variant of the stopping rule against the default rule and a rule with no
task model, on random splits, chronological cutoffs and held-out ability quarters (audit/active_cert.py).

Usage: BUDGETCERT_PAPER_DIR=<paper checkout> python -m budgetcert.paper_tables.active_table
"""
import json
import numpy as np
from budgetcert.paths import RESULTS, PAPER_DIR

BANKS = [("indep_verified", "Verified (500)"), ("indep_lite", "Lite (300)"), ("tb2", "TB 2.0 (441 runs)"),
         ("hal:corebench_hard", "CORE (45)"), ("hal:taubench_airline", r"$\tau$-bench (50)")]
KINDS = [("random", "random split"), ("chrono", "later agents"), ("top", "strongest quarter"), ("bot", "weakest quarter")]
EPS = (0.04, 0.03, 0.02)


def main():
    S = json.loads((RESULTS / "audit/active_cert/summary.json").read_text())
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{ll rr rr rr c rr rr rr}", r"\toprule",
         r"& & \multicolumn{6}{c}{$\varepsilon=4$ points} & & \multicolumn{6}{c}{$\varepsilon=2$ points} \\",
         r"\cmidrule(lr){3-8}\cmidrule(lr){10-15}",
         r"& & \multicolumn{2}{c}{default rule} & \multicolumn{2}{c}{no task model} & \multicolumn{2}{c}{randomized} & & "
         r"\multicolumn{2}{c}{default rule} & \multicolumn{2}{c}{no task model} & \multicolumn{2}{c}{randomized} \\",
         r"Benchmark & Test agents & runs & met & runs & met & runs & met & & runs & met & runs & met & runs & met \\", r"\midrule"]
    for b, (tag, lab) in enumerate(BANKS):
        first = True
        for kind, kl in KINDS:
            if kind not in S[tag]:
                continue
            R = S[tag][kind]; c = [lab if first else "", kl]; first = False
            for e in (0, 2):
                if tag == "tb2":
                    c += ["--", "--"]
                else:
                    c += [f"{np.mean([x['rule'][e][0] for x in R]):.0f}", f"{np.mean([x['rule'][e][1] for x in R]):.2f}"]
                for k in ("uniform", "active_k0"):
                    c += [f"{np.mean([x[k]['n'][e] for x in R]):.0f}", f"{np.mean([x[k]['hit'][e] for x in R]):.2f}"]
                if e == 0:
                    c.append("")
            L.append(" & ".join(c) + r" \\")
        L.append(r"\midrule" if b < len(BANKS) - 1 else r"\bottomrule")
    L += [r"\end{tabular}",
          r"\caption{\rev{\textbf{The randomized variant of the stopping rule.} Mean runs per test agent and share of evaluations within "
          r"$\varepsilon$ (\emph{met}, stated 0.95). \emph{default rule}: Section~\ref{sec:stopping}, without the guard; \emph{no task model}: "
          r"uniform draws with the same stopping test; \emph{randomized}: Appendix~\ref{sec:active}. On Terminal-Bench 2.0 a run is one attempt, "
          r"and the default rule is not comparable.}}", r"\label{tab:active}", r"\end{table}"]
    (PAPER_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "tables" / "active.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    for tag, lab in BANKS:                                   # numbers quoted in the text
        for kind, _ in KINDS:
            if kind in S[tag]:
                R = S[tag][kind]
                print(tag, kind, len(R), "active_k0:", " ".join(f"{np.mean([x['active_k0']['n'][e] for x in R]):.1f}/{np.mean([x['active_k0']['hit'][e] for x in R]):.3f}" for e in range(3)),
                      "bias4 %+.2f" % (100 * np.mean([x['active_k0']['bias'][0] for x in R])), "kappa", np.unique([x['kappa'] for x in R]).tolist())


if __name__ == "__main__":
    main()
