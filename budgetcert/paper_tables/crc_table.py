"""Table: tasks each method needs for the same finite-sample guarantee (results/pilot_crc_compare.json).

Every method is calibrated by the same conformal risk control on the same held-out agents (see pilots/crc_compare.py),
so every entry carries the statement P(|estimate - full-bank score| > eps) <= alpha.  An entry is the mean task count
over test agents and 30 splits.  ">K" marks a method whose evaluated grid ends at K before the guarantee is met for
every agent; the dagger marks a paired-bootstrap 95% interval (over splits) of baseline - TITRATE that excludes zero.
alpha = 0.05 where a split holds at least 20 test agents (Verified, Lite), alpha = 0.10 on the two small banks.
Terminal-Bench 2.0 is omitted: its reference score averages five attempts and no single-label estimator converges to it.

Usage: BUDGETCERT_PAPER_DIR=<paper checkout> python -m budgetcert.paper_tables.crc_table
"""
import json

import numpy as np

from budgetcert.paths import RESULTS, PAPER_DIR

ROWS = [("indep_verified", "Verified (500)", "0.05"), ("indep_lite", "Lite (300)", "0.05"),
        ("halcorebench_hard", "CORE (45)", "0.1"), ("haltaubench_airline", r"$\tau$-bench (50)", "0.1")]
COLS = [("fluid", r"\fluid"), ("atlas", r"\atlas"), ("ctt", "CTT panel"), ("pta", r"\ptairt"), ("tiny", "tinyBench.")]
EPS = ("0.04", "0.03", "0.02")


def ci(o, b, g):
    if len(o) == len(b):
        d = b - o; bs = [d[g.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    else:
        bs = [b[g.integers(0, len(b), len(b))].mean() - o[g.integers(0, len(o), len(o))].mean() for _ in range(4000)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    d = json.loads((RESULTS / "pilot_crc_compare.json").read_text()); g = np.random.default_rng(0)
    lines = []; summary = {}
    for tag, lab, al in ROWS:
        for e in EPS:
            v = d[f"{tag}|{e}|{al}"]; o = np.array(v["ours_adaptive"]["k_lb_split"])
            cells = [f"\\textbf{{{o.mean():.0f}}} ({v['ours_adaptive']['hit']:.2f})", f"{np.mean(v['ours_fixed']['k_lb_split']):.0f}"]
            rec = {"ours": float(o.mean()), "hit": v["ours_adaptive"]["hit"]}
            for m, _ in COLS:
                if m not in v:
                    cells.append("--"); continue
                b = np.array(v[m]["k_lb_split"]); lo, hi = ci(o, b, g); full = v[m]["reached"] >= 1 - 1e-9
                if full:
                    cells.append(f"{b.mean():.0f}" + (r"$^\dagger$" if lo > 0 else ""))
                elif v[m]["reached"] < 0.5:
                    cells.append(f"$>${v[m]['grid_end']}")
                else:
                    cells.append(f"$\\geq${b.mean():.0f}" + (r"$^\dagger$" if lo > 0 else ""))
                rec[m] = dict(k=float(b.mean()), reached=v[m]["reached"], lo=float(lo), hi=float(hi))
            summary[f"{tag}|{e}"] = rec
            lines.append((f"{lab} & {1 - float(al):.2f}" if e == EPS[0] else " & ") + f" & {float(e) * 100:.0f} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    tex = "\n".join([r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
                     r"\caption{\textbf{Tasks needed for the same guarantee.} Every method is calibrated by the same conformal risk control on the same held-out agents; parentheses give the realized share within $\varepsilon$. $>K$: the guarantee is not met within the method's evaluated grid, which ends at $K$. $^\dagger$: significantly more tasks than \method.}",
                     r"\label{tab:crc}", r"\begin{tabular}{llc cc ccccc}", r"\toprule",
                     r"Benchmark & $1-\alpha$ & $\varepsilon$ & \method & Ours, fixed $K$ & " + " & ".join(l for _, l in COLS) + r" \\", r"\midrule",
                     *lines, r"\end{tabular}", r"\end{table}"])
    (PAPER_DIR / "tables" / "crc.tex").write_text(tex + "\n")
    (RESULTS / "crc_table_summary.json").write_text(json.dumps(summary, indent=1))
    print(tex)


if __name__ == "__main__":
    main()
