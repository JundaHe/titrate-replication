"""Tables 4, C.4 and C.5 (tasks to a target Kendall tau), from results/rebuttal/ttt_unified/summary.json.

The revised Table 4 ranks every method by its own predicted full-benchmark pass rate (ttt_unified.py). Random and its
paired test come from tasks_to_target_score.json, as before. tab:ttt_full_ability keeps the ranking output of the
released scripts (Fluid and ATLAS "orig"). Bold: fewest tasks after rounding; dagger: ours needs significantly fewer.
This script owns ttt.tex, ttt_full.tex and ttt_full_ability.tex; make_tables.py no longer writes the first two.
Usage: BUDGETCERT_PAPER_DIR=<paper checkout> python -m budgetcert.paper_tables.ttt_unified_table
"""
import json
import math

from budgetcert.paths import RESULTS, PAPER_DIR

U = json.loads((RESULTS / "rebuttal/ttt_unified/summary.json").read_text())
TT = json.loads((RESULTS / "tasks_to_target_score.json").read_text())
BENCH = ["SWE-bench Verified", "SWE-bench Lite", "CORE-bench Hard", "τ-bench airline", "Terminal-Bench 2.0"]
CAP = {'ttt': '\\textbf{Tasks per test agent to reach a target Kendall $\\tau$ with the official pass-rate order.} Every method ranks agents by its own predicted full-benchmark pass rate. $\\pm$: half-width of the 95\\% interval over splits; bold: fewest; n.r.: not reached on the whole benchmark; $^\\dagger$: \\method\\ needs significantly fewer tasks.', 'ttt_full': '\\textbf{Tasks needed to reach a target ranking quality, all four targets.} Columns and marks as in Table~\\ref{tab:ttt}; every method ranks by its own predicted full-benchmark pass rate, and the random subset by the observed pass rate on the tasks it drew.', 'ttt_full_ability': '\\textbf{Table~\\ref{tab:ttt_full} with \\fluid\\ and \\atlas\\ ranked by the ability their released scripts output.} Marks as in Table~\\ref{tab:ttt}. The n.r.\\ entries reflect the distance between the ability order and the pass-rate order, not a task count.'}
HEAD = {'ttt': 'Benchmark & Target & \\fluid & \\atlas & \\method \\\\', 'ttt_full': 'Benchmark & Target & Random & \\fluid & \\atlas & \\method \\\\', 'ttt_full_ability': 'Benchmark & Target & Random & \\fluid\\ (ability) & \\atlas\\ (ability) & \\method \\\\'}


def get(b, m, t):
    if m == "Random":
        v = TT[b]["Random"][t]; p = TT[b].get("paired", {}).get("Random", {}).get(t, [0])
    else:
        v = U[b]["need"][m][t]; p = U[b]["paired"].get(m, {}).get(t, [0]) if m != "Ours" else [0]
    pt, lo, hi = (float("nan") if v[0] is None else v[0]), v[1], v[2]
    return pt, lo, hi, (m != "Ours" and p[0] is not None and p[0] > 0)


def cell(pt, lo, hi, dg):
    d = r"$^\dagger$" if dg else ""
    if pt != pt:
        return "n.r." + d
    iv = f" [{lo:.0f}, n.r.]" if hi == math.inf else f" $\\pm$ {(hi - lo) / 2:.0f}"
    return f"{pt:.0f}" + iv + d


def table(name, meths, targets):
    rows = []
    for b in BENCH:
        for t in targets:
            v = {m: get(b, m, t) for m in meths}
            fin = [round(x[0]) for x in v.values() if x[0] == x[0]]
            best = min(fin) if fin else None
            cs = []
            for m in meths:
                c = cell(*v[m])
                if v[m][0] == v[m][0] and round(v[m][0]) == best:
                    c = r"\textbf{" + c + "}"
                cs.append(c)
            lab = b.replace("τ", r"$\tau$") if t == targets[0] else ""
            rows.append(f"{lab} & $\\tau \\geq {t}$ & " + " & ".join(cs) + r" \\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    tex = "\n".join([r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                     r"\begin{tabular}{ll" + "c" * len(meths) + "}", r"\toprule", HEAD[name] , r"\midrule"] + rows +
                    [r"\end{tabular}", r"\caption{" + CAP[name] + "}", r"\label{tab:" + {"ttt_full_ability": "ttt_ability"}.get(name, name) + "}", r"\end{table}"]) + "\n"
    (PAPER_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "tables" / f"{name}.tex").write_text(tex)


def main():
    table("ttt", ("Fluid (score)", "ATLAS (score)", "Ours"), ("0.9", "0.95"))
    table("ttt_full", ("Random", "Fluid (score)", "ATLAS (score)", "Ours"), ("0.8", "0.85", "0.9", "0.95"))
    table("ttt_full_ability", ("Random", "Fluid (orig)", "ATLAS (orig)", "Ours"), ("0.8", "0.85", "0.9", "0.95"))


if __name__ == "__main__":
    main()
