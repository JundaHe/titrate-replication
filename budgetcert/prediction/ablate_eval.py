"""Two ablations of the single-attempt procedure, evaluated against the main run (results/score_pred_v12/):
  rasch  results/score_pred_v12_rasch/  1PL: every discrimination fixed at 1, only difficulties and abilities fitted;
                                        selection (now purely by |theta - b_j|) and the score estimator unchanged.
  voi    results/score_pred_v12_voi/    first-round selection by the expected reduction of the score-error variance
                                        (model-prediction variance over theta plus the Bernoulli noise of the unrun tasks)
                                        instead of Fisher information about theta.
Per benchmark and budget (10%, 20%): MAE of each arm, paired difference arm - main over the 30 splits with a 95% bootstrap
interval, and Kendall tau of the ranking by predicted score. Writes results/ablate_selection.json and
<PAPER_DIR>/tables/ablate_selection.tex.
"""
import json
import numpy as np
from scipy.stats import kendalltau
from budgetcert.paths import RESULTS, PAPER_DIR

BENCH = [("indep_verified", "SWE-bench Verified", 500), ("indep_lite", "SWE-bench Lite", 300),
         ("halcorebench_hard", "CORE-bench Hard", 45), ("haltaubench_airline", r"$\tau$-bench airline", 50),
         ("indep_pro14", "SWE-bench Pro", 730), ("tb2", "Terminal-Bench 2.0", 89)]
ARMS = [("", "Ours (2PL, Fisher)"), ("_rasch", "1PL, Fisher"), ("_voi", "2PL, score-variance VOI")]
FR = (0.10, 0.20)
rng = np.random.default_rng(0)


def budget(N, f):
    return max(2, int(round(f * N)))


def tau(t, p, J=12):
    return float(np.mean([kendalltau(t, p + rng.normal(0, 1e-9, len(p)))[0] for _ in range(J)])) if np.std(p) else np.nan


def load(tag, arm):
    f = RESULTS / f"score_pred_v12{arm}" / f"{tag}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {r["rep"]: r for r in d["rows"]}


def main():
    out, rows = {}, []
    for tag, lab, N in BENCH:
        R = {arm: load(tag, arm) for arm, _ in ARMS}
        if R[""] is None:
            continue
        cells = []
        for f in FR:
            K = str(budget(N, f))
            per = {}
            for arm, _ in ARMS:
                if R[arm] is None:
                    continue
                m, t = [], []
                for rep, r in sorted(R[arm].items()):
                    if K not in r["K"]:
                        continue
                    p, y = np.array(r["K"][K]["mix"]), np.array(r["truth"])
                    m.append(100 * np.mean(np.abs(p - y))); t.append(tau(y, p))
                per[arm] = (np.array(m), np.array(t))
            base = per[""][0]
            for arm, alab in ARMS:
                if arm not in per:
                    cells.append("--"); continue
                m, t = per[arm]
                rec = dict(mae=float(m.mean()), tau=float(np.nanmean(t)), n=int(len(m)))
                if arm:
                    d = m[: len(base)] - base[: len(m)]
                    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
                    rec.update(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
                    mark = r"$^{\dagger}$" if rec["lo"] > 0 else (r"$^{\ast}$" if rec["hi"] < 0 else "")
                    cells.append(f"{rec['mae']:.2f}{mark} ({rec['diff']:+.2f}) & {rec['tau']:.3f}")
                else:
                    cells.append(f"{rec['mae']:.2f} & {rec['tau']:.3f}")
                out[f"{tag}|{K}|{arm or 'main'}"] = rec
        rows.append(f"{lab} ({N}) & " + " & ".join(cells) + r" \\")
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{alab}}}" for _, alab in ARMS)
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{l""" + "cc" * len(ARMS) * len(FR) + r"""}
\toprule
& \multicolumn{""" + str(2 * len(ARMS)) + r"""}{c}{10\% of the benchmark} & \multicolumn{""" + str(2 * len(ARMS)) + r"""}{c}{20\% of the benchmark} \\
\cmidrule(lr){2-""" + str(1 + 2 * len(ARMS)) + r"""}\cmidrule(lr){""" + str(2 + 2 * len(ARMS)) + "-" + str(1 + 4 * len(ARMS)) + r"""}
Bank (tasks) & """ + head + " & " + head + r""" \\
& MAE & $\tau$ & MAE & $\tau$ & MAE & $\tau$ & MAE & $\tau$ & MAE & $\tau$ & MAE & $\tau$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{\textbf{Two ablations of the single-attempt procedure}, changing only the named component. 1PL: every discrimination fixed at 1. Score-variance VOI: select by the expected reduction of score-error variance rather than by Fisher information about ability. MAE in percentage points, $\tau$ Kendall, mean over 30 splits; parentheses give the paired MAE difference from ours; $^{\dagger}$/$^{\ast}$: significantly worse/better than ours.}
\label{tab:ablate_selection}
\end{table}
"""
    T = PAPER_DIR / "tables"; T.mkdir(parents=True, exist_ok=True)
    (T / "ablate_selection.tex").write_text(tex)
    (RESULTS / "ablate_selection.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
