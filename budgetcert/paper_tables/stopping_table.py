"""When to stop testing a test agent (tables/stop.tex).

For a target error ε on the agent's own full-bank pass rate, the calibrated per-agent stopping rule (stop_rule.py with
CAL=cond, results/stop_cond/) runs adaptively selected tasks and stops the first time the model's predicted error plus a
margin, calibrated on the calibration agents conditional on the agent's ability, falls below ε.  The table reports, per
leaderboard and ε, the mean number of tasks at which agents stop with its 10–90% range across agents, the share of
agents whose realized error is within ε (the rule states 0.95), and the same share for a budget fixed in advance at
the same mean number of tasks.  Mean over 30 agent splits.

Usage: BUDGETCERT_PAPER_DIR=<paper checkout> python -m budgetcert.paper_tables.stopping_table
"""
import json
import numpy as np
from pathlib import Path
from budgetcert.paths import RESULTS, PAPER_DIR
from budgetcert.paper_tables.main_table import preds, budget

T = PAPER_DIR / "tables"; T.mkdir(parents=True, exist_ok=True)
BENCH = [("indep_verified", "Verified", 500), ("indep_lite", "Lite", 300), ("halcorebench_hard", "CORE", 45),
         ("haltaubench_airline", r"$\tau$-bench", 50), ("tb2", "TB 2.0", 89)]
EPS = ("0.04", "0.03", "0.02")


def main():
    rows_conv, rows_stop = [], []
    summary = {}
    for tag, lab, N in BENCH:
        f = RESULTS / "stop_cond" / f"{tag}.json"
        if not f.exists():
            continue
        R = json.loads(f.read_text())
        K10 = budget(N, 0.10)
        P = {m: preds(m, tag, K10) for m in ("tiny", "ctt", "mr", "fluid", "atlas", "ours")}
        conv, stop = [], []
        for e in EPS:
            g = lambda k: float(np.mean([r["eps"][e][k] for r in R]))
            k, lo, hi = g("k_mean"), g("k_p10"), g("k_p90")
            hs, hf = g("hit_stop"), g("hit_fix")
            full = k >= N - 0.5     # every agent exhausts the bank before the rule can stop
            share = {m: float(np.mean([np.mean(np.abs(p - t) <= float(e)) for p, t in Pm.values()])) for m, Pm in P.items() if Pm}
            best_bl = max(v for m, v in share.items() if m != "ours")
            conv.append(f"{best_bl:.2f} & {share['ours']:.2f}")
            stop.append((f"{k:.0f}" if not full else r"\emph{all}") + f" & {hs:.2f} & {hf:.2f}")
            summary[f"{tag}|{e}"] = dict(k=k, lo=lo, hi=hi, hit_stop=hs, hit_fix=hf, mae_stop=g("mae_stop") * 100,
                                         n_splits=len(R), share10=share, K10=K10)
        rows_conv.append(f"{lab} ({N}) & {K10} & " + " & ".join(conv) + r" \\")
        rows_stop.append(f"{lab} ({N}) & " + " & ".join(stop) + r" \\")
    # Terminal-Bench 2.0, stopping by runs (H4): after one pass of the 89 tasks, batches of 8 reruns by our allocation,
    # stop when z_0.95 * posterior SD of the official score <= eps (results/run_stop, run_stop_eval.py)
    import glob
    rs = []
    for f in sorted(glob.glob(str(RESULTS / "run_stop" / "r*.json"))):
        rs += json.loads(Path(f).read_text())
    run_tex = ""
    if rs and (RESULTS / "run_stop_summary.json").exists():
        summ = json.loads((RESULTS / "run_stop_summary.json").read_text())
        cf = RESULTS / "run_stop_cond_summary.json"
        cond = json.loads(cf.read_text()) if cf.exists() else {}
        cells, cells_c = [], []
        for e in ("0.03", "0.02", "0.01"):
            v = summ[e]
            cells.append(f"{v['runs']:.0f} & {v['hit']:.2f} & " + (f"{v['runs_uniform']}" if v["runs_uniform"] else "n.r."))
            if e in cond:
                c = cond[e]
                cells_c.append(f"{c['runs']:.0f} & {c['hit']:.2f} & "
                               + (f"{c['runs_uniform']}" if c.get("runs_uniform") else "n.r."))
        rows_run = ["Reported, uncalibrated & " + " & ".join(cells) + r" \\"]
        if cells_c:
            rows_run.append("Calibrated, not adopted & " + " & ".join(cells_c) + r" \\")
        head_run = " & ".join(rf"\multicolumn{{3}}{{c}}{{$\varepsilon = {e_}$ points}}" for e_ in (3, 2, 1))
        run_tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lrccrccrcc}
\toprule
& """ + head_run + r""" \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Stopping rule & runs & met & unif. & runs & met & unif. & runs & met & unif. \\
\midrule
""" + "\n".join(rows_run) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Stopping by runs on Terminal-Bench 2.0, where a task can be run again.} Tolerances are one point tighter than in the task-counted table because reruns reach them. \emph{unif.}: the runs uniform rerunning needs for the share to its left. The reported rule carries no replay margin and states no reliability.}
\label{tab:runstop}
\end{table}
"""

    head_conv = " & ".join(rf"\multicolumn{{2}}{{c}}{{$\varepsilon = {float(e)*100:.0f}$ points}}" for e in EPS)
    tex_conv = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lr""" + "cc" * len(EPS) + r"""}
\toprule
& & """ + head_conv + r""" \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Benchmark (tasks) & tasks at 10\% & best baseline & ours & best baseline & ours & best baseline & ours \\
\midrule
""" + "\n".join(rows_conv) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{A tenth of the bank is a cost, not a reliability.} Share of test agents within $\varepsilon$ of their full-bank score at that budget. Mean over 30 splits.}
\label{tab:tenth}
\end{table}
"""
    head_stop = " & ".join(rf"\multicolumn{{3}}{{c}}{{$\varepsilon = {float(e)*100:.0f}$ points}}" for e in EPS)
    tex_stop = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{l""" + "rcc" * len(EPS) + r"""}
\toprule
& """ + head_stop + r""" \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Benchmark (tasks) & tasks & met & fixed & tasks & met & fixed & tasks & met & fixed \\
\midrule
""" + "\n".join(rows_stop) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{The stopping rule: tasks run and reliability reached.} \emph{tasks}: mean stopping count; \emph{met}: share of agents within $\varepsilon$ (stated 0.95); \emph{fixed}: the same share at a count fixed in advance at that mean; \emph{all}: the whole benchmark is run. The rule is capped at 200 tasks on Verified and Lite; on Terminal-Bench 2.0 a task consumes its five recorded attempts.}
\label{tab:stop}
\end{table}
"""
    (T / "tenth.tex").write_text(tex_conv)
    (T / "stop.tex").write_text(tex_stop)
    (T / "runstop.tex").write_text(run_tex)
    print("wrote tenth.tex, stop.tex and runstop.tex")
    json.dump(summary, open(RESULTS / "stopping_table_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
