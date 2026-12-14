"""Table: Toolathlon, a second benchmark with repeated attempts (toolathlon/summary.py).
Usage: BUDGETCERT_PAPER_DIR=<paper checkout> python -m budgetcert.paper_tables.toolathlon_table
"""
import json
from budgetcert.paths import RESULTS, PAPER_DIR


def main():
    S = json.loads((RESULTS / "toolathlon_summary.json").read_text())
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{r ccc cc}", r"\toprule",
         r"Runs & Uniform & Binomial 2PL & \method & \method\ $-$ uniform & \method\ $-$ binomial \\", r"\midrule"]
    f = lambda d: f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"
    for C, v in S["reruns"].items():
        L.append(f"{C} & {v['uniform']:.2f} & {v['binom']:.2f} & {v['ours']:.2f} & {f(v['d_uniform'])} & {f(v['d_binom'])} \\\\")
    L += [r"\midrule", r"\multicolumn{6}{l}{Stopping at $\varepsilon=4$ points (stated 0.95): mean runs / share within $\varepsilon$} \\",
          r"Test agents & Default rule & Randomized & No task model & & \\", r"\midrule"]
    for kind, lab in (("random", "random split"), ("top", "strongest quarter"), ("bot", "weakest quarter")):
        v = S["stop"][f"{kind}|4"]
        L.append(f"{lab} & {v['default'][0]:.0f} / {v['default'][1]:.2f} & {v['randomized'][0]:.0f} / {v['randomized'][1]:.2f} & "
                 f"{v['uniform'][0]:.0f} / {v['uniform'][1]:.2f} & & \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{Toolathlon: 22 models, 108 tasks, three runs each (324 runs per evaluation).} Top: score error in "
          r"points after one pass and further runs allocated uniformly, by the binomial 2PL, or by \method; brackets: paired 95\% "
          r"intervals over 30 splits. Bottom: the default rule counts three runs per task it runs.}",
          r"\label{tab:toolathlon}", r"\end{table}"]
    (PAPER_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "tables" / "toolathlon.tex").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
