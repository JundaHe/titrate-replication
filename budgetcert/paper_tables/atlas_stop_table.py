"""ATLAS's own stopping rule against our calibrated rule, both scored on the full-bank pass rate (tables/atlas_stop.tex).

ATLAS rows: results of budgetcert.baselines.atlas_stop_pirt (official 03 item paths, official stopping rule with the
paper's thresholds and 30-item floor, official p-IRT score), summarized in results/atlas_stop_summary.json.
Our rows: the calibrated stopping rule of Table stop (results/stopping_table_summary.json), one row per target; the
share within target is reported only at the target the rule was asked for.

Usage: BUDGETCERT_PAPER_DIR=<paper checkout> python -m budgetcert.paper_tables.atlas_stop_table
"""
import json
from budgetcert.paths import RESULTS, PAPER_DIR

T = PAPER_DIR / "tables"; T.mkdir(parents=True, exist_ok=True)
BENCH = [("indep_verified", "SWE-bench Verified", 500), ("indep_lite", "SWE-bench Lite", 300),
         ("halcorebench_hard", "CORE-bench Hard", 45), ("haltaubench_airline", r"$\tau$-bench airline", 50),
         ("tb2", "Terminal-Bench 2.0", 89)]


def main():
    A = json.loads((RESULTS / "atlas_stop_summary.json").read_text())
    O = json.loads((RESULTS / "stopping_table_summary.json").read_text())
    rows = []
    for tag, lab, N in BENCH:
        first = True
        for e in ("0.3", "0.2", "0.1"):
            a = A.get(f"{tag}|{e}")
            if not a:
                continue
            rows.append((rf"\multirow{{6}}{{*}}{{{lab} ({N})}}" if first else "") + rf" & \atlas & $\se(\hat\theta)\le{e}$ & "
                        f"{a['items']:.0f} [{a['items_p10']:.0f}, {a['items_p90']:.0f}] & {a['mae']:.2f} & "
                        f"{a['hit4']:.2f} & {a['hit3']:.2f} & {a['hit2']:.2f} \\\\")
            first = False
        for e, col in (("0.04", 0), ("0.03", 1), ("0.02", 2)):
            o = O.get(f"{tag}|{e}")
            if not o:
                continue
            cells = ["--", "--", "--"]; cells[col] = f"{o['hit_stop']:.2f}"
            k = f"{N} (all)" if o["k"] >= N - 0.5 else f"{o['k']:.0f}"
            rows.append(rf" & Ours & $\varepsilon={float(e)*100:.0f}$ points & {k} [{o['lo']:.0f}, {o['hi']:.0f}] & {o['mae_stop']:.2f} & "
                        + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    if rows and rows[-1] == r"\midrule":
        rows.pop()
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrrccc}
\toprule
Benchmark (tasks) & Rule & Threshold & Tasks [10--90\%] & MAE & $\le4$ pt & $\le3$ pt & $\le2$ pt \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{\atlas's own stopping rule, scored on the full-bank pass rate.} It stops once the standard error of the ability is below the threshold, after at least 30 items. Ours: the calibrated rule, stated 0.95. Tasks: mean count [10th--90th percentile]. MAE in points.}
\label{tab:atlas_stop}
\end{table}
"""
    (T / "atlas_stop.tex").write_text(tex); print("wrote atlas_stop.tex")


if __name__ == "__main__":
    main()
