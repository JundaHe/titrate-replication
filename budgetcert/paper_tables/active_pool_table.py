"""Table: the randomized stopping variant when the task pool has changed (audit/active_pool.py).

Usage: BUDGETCERT_PAPER_DIR=<paper checkout> python -m budgetcert.paper_tables.active_pool_table
"""
import json
from budgetcert.paths import RESULTS, PAPER_DIR


def main():
    S = json.loads((RESULTS / "audit/active_pool/summary.json").read_text())
    cell = lambda d: " & ".join(f"{d['n'][e]:.0f} & {d['hit'][e]:.2f}" for e in (0, 2))
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{lll rr rr}", r"\toprule",
         r"& & & \multicolumn{2}{c}{$\varepsilon=4$} & \multicolumn{2}{c}{$\varepsilon=2$} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Benchmark & New tasks & Treatment & runs & met & runs & met \\", r"\midrule"]
    for tag, lab in (("indep_verified", "Verified (500)"), ("indep_lite", "Lite (300)")):
        first = True
        for f in ("0.0", "0.1", "0.25", "0.5", "1.0"):
            for name in ("neutral", "anchor"):
                k = f"A|{tag}|{f}|{name}"
                if k in S:
                    L.append(f"{lab if first else ''} & {float(f):.0%} & {name} & {cell(S[k])} \\\\".replace("%", r"\%"))
                    first = False
        L.append(r"\midrule")
    rows = [("from_2.0", "active", "2.0 (127 agents)", "randomized"), ("within_2.1", "active", "2.1 (16 agents)", "randomized"),
            ("from_2.0", "uniform", "none", "no task model")]
    for i, (kind, name, src, lab) in enumerate(rows):
        L.append(f"{'TB 2.1 (445 runs)' if i == 0 else ''} & {src} & {lab} & {cell(S[f'B|{kind}|{name}'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\rev{\textbf{The randomized variant when the task pool has changed.} \emph{met}: share within $\varepsilon$ (stated 0.95). "
          r"Verified and Lite: a random share of tasks is treated as new, with the training agents' outcomes on them hidden; "
          r"\emph{neutral}: no item parameters for new tasks; \emph{anchor}: difficulties fitted on ten agents. "
          r"TB 2.1: the 22 agents of release 2.1, with item parameters from the release in the second column.}}",
          r"\label{tab:active_pool}", r"\end{table}"]
    (PAPER_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "tables" / "active_pool.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
