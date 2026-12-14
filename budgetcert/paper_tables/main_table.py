"""The main-text table (tables/main.tex): MAE, Kendall τ and Spearman ρ of every method's predicted full-bank score
on the four single-attempt leaderboards, at 10% and 20% of the bank, following the layout of PTA-IRT's Table 3.

All three metrics are computed from the same per-split predictions of the full-bank pass rate, so a method appears
only where it outputs a score:
  Ours            results/score_pred_v12/<tag>.json          (mix estimate: observed outcomes + model probabilities)
  ATLAS (p-IRT)   work/atlas_work/<tag>_rXX/pirt.json         (official 04_pirt_accuracy.r)
  Fluid           results/fluid_official_<tag>.json est.score (official MAP ability + its own item parameters)
  CTT panel       results/ctt/<tag>.json                       (equated panel score)
  tinyBenchmarks  results/tiny/<tag>_e300.json                 (gp-IRT estimator, authors' pipeline)
The random subset stays in the appendix tables (tab:fixed_budget_full, tab:score_full).

Usage: BUDGETCERT_PAPER_DIR=<paper checkout> python -m budgetcert.paper_tables.main_table
"""
import json
import numpy as np
from scipy.stats import kendalltau, spearmanr
from budgetcert.paths import RESULTS, WORK, PAPER_DIR

T = PAPER_DIR / "tables"; T.mkdir(parents=True, exist_ok=True)
BENCH = [("indep_verified", "Verified", 500), ("indep_lite", "Lite", 300), ("halcorebench_hard", "CORE", 45),
         ("haltaubench_airline", r"$\tau$-bench", 50)]
TAG_FULL = {"indep_verified": "indep_verified", "indep_lite": "indep_lite", "halcorebench_hard": "hal:corebench_hard",
            "haltaubench_airline": "hal:taubench_airline"}
METHODS = [("tiny", "tinyBenchmarks"), ("ctt", "CTT panel"), ("mr", "Mid-range panel"), ("pta", r"\ptairt"), ("fluid", r"\fluid"), ("atlas", r"\atlas"),
           ("ours", r"\textbf{\method}")]
FRACS = (0.10, 0.20)
MIN_SPLITS = 15      # a cell averaged over fewer splits (a method whose code failed on most splits) is shown but never bolded
B = 2000
rng = np.random.default_rng(0)


def tau(t, p, J=12):
    return float(np.mean([kendalltau(t, p + rng.normal(0, 1e-9, len(p)))[0] for _ in range(J)])) if np.std(p) else np.nan


def rho(t, p):
    return float(spearmanr(t, p)[0]) if np.std(p) else np.nan


def budget(N, f):
    return max(2, int(round(f * N)))


def preds(method, tag, K):
    """{rep: (pred, truth)} for one method, bench and budget; None where the method has no output."""
    out = {}
    if method == "ours":
        d = json.loads((RESULTS / f"score_pred_v12/{tag}.json").read_text())
        for r in d["rows"]:
            if str(K) in r["K"]:
                out[r["rep"]] = (np.array(r["K"][str(K)]["mix"]), np.array(r["truth"]))
    elif method == "atlas":
        for rep in range(30):
            f = WORK / f"atlas_work/{tag}_r{rep:02d}/pirt.json"
            if f.exists():
                d = json.loads(f.read_text())["K"].get(str(K))
                if d:
                    out[rep] = (np.array(d["pred"]), np.array(d["truth"]))
    elif method == "fluid":
        f = RESULTS / f"fluid_official_{tag}.json"
        if f.exists():
            d = json.loads(f.read_text())
            if "est" in d and str(K) in d["est"]["score"]:
                for rep, (p, t) in enumerate(zip(d["est"]["score"][str(K)], d["est"]["truth"])):
                    out[rep] = (np.array(p), np.array(t))
    elif method == "mr":
        f = RESULTS / f"mr/{tag}.json"
        if f.exists():
            for r in json.loads(f.read_text())["rows"]:
                c = r["K"].get(str(K))
                if c:
                    out[r["rep"]] = (np.array(c["est"]), np.array(c["truth"]))
    elif method == "ctt":
        d = json.loads((RESULTS / f"ctt/{tag}.json").read_text())
        for r in d["rows"]:
            c = r["K"].get(str(K))
            if c and "est" in c:
                out[r["rep"]] = (np.array(c["est"]), np.array(c["truth"]))
    elif method == "pta":
        d = json.loads((RESULTS / "score_baselines.json").read_text())[TAG_FULL[tag]]["pta"].get(str(K), [])
        for rep, r in enumerate(d):
            if r:
                out[rep] = (np.array(r["pred"]), np.array(r["truth"]))
    elif method == "tiny":
        f = RESULTS / f"tiny/{tag}_e300.json"
        if f.exists():
            truth = {r["rep"]: np.array(r["truth"]) for r in json.loads((RESULTS / f"score_pred_v12/{tag}.json").read_text())["rows"]}
            for r in json.loads(f.read_text())["rows"]:
                c = r["K"].get(str(K))
                if c:
                    p = np.array(c["gpirt"]["est"]); t = truth[r["rep"]]
                    assert abs(np.mean(np.abs(p - t)) - c["gpirt"]["mae"]) < 1e-9, "tinyBenchmarks splits do not align"
                    out[r["rep"]] = (p, t)
    return out


def metrics(pt):
    p, t = pt
    return {"mae": 100 * float(np.mean(np.abs(p - t))), "tau": tau(t, p), "rho": rho(t, p)}


def sig(ours, base, key):
    """Paired bootstrap over the splits both methods have: † if the baseline is significantly worse than ours,
    * if significantly better."""
    reps = sorted(set(ours) & set(base))
    d = np.array([ours[r][key] - base[r][key] for r in reps])
    d = d[np.isfinite(d)]
    if len(d) < 10:
        return ""
    g = np.random.default_rng(1)
    bs = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    worse = hi < 0 if key == "mae" else lo > 0      # ours lower error / higher correlation
    better = lo > 0 if key == "mae" else hi < 0
    return r"$^{\dagger}$" if worse else (r"$^{\ast}$" if better else "")


def main():
    panels = []
    summary = {}
    for f in FRACS:
        M = {}       # (method, tag) -> {rep: metrics}
        for tag, lab, N in BENCH:
            K = budget(N, f)
            for m, _ in METHODS:
                P = preds(m, tag, K)
                M[(m, tag)] = {rep: metrics(pt) for rep, pt in P.items()}
        # column bests, over the methods that have an entry
        best = {}
        for tag, _, N in BENCH:
            for key in ("mae", "tau", "rho"):
                vals = [float(np.nanmean([x[key] for x in M[(mm, tag)].values()])) for mm, _ in METHODS if len(M[(mm, tag)]) >= MIN_SPLITS]
                best[(tag, key)] = (min(vals) if key == "mae" else max(vals)) if vals else None
        cellstr = {}
        for m, lab in METHODS:
            for tag, _, N in BENCH:
                R = M[(m, tag)]
                for key in ("mae", "tau", "rho"):
                    if not R:
                        cellstr[(m, tag, key)] = "--"; continue
                    v = float(np.nanmean([x[key] for x in R.values()]))
                    s = f"{v:.2f}" if key == "mae" else f"{v:.3f}"
                    if best[(tag, key)] is not None and abs(v - best[(tag, key)]) < 1e-12 and len(R) >= MIN_SPLITS:
                        s = r"\textbf{" + s + "}"
                    if m != "ours":
                        s += sig(M[("ours", tag)], R, key)
                    cellstr[(m, tag, key)] = s
                    summary[(f, m, tag, key)] = v
            if m != "ours":
                nd = sum(1 for tag, _, N in BENCH if M[(m, tag)] and sig(M[("ours", tag)], M[(m, tag)], "mae") == r"$^{\dagger}$")
                print(f"{int(f*100)}%: ours MAE significantly below {m} in {nd} of {sum(1 for tag,_,N in BENCH if M[(m, tag)])} cells")
        panels.append((f, cellstr))
    HEADS = {"mae": "MAE", "tau": r"$\tau$", "rho": r"$\rho$"}

    def render(f, cellstr, keys, cap, lab):
        """One static subset, one table.  No \\resizebox: every main-text table is set at the same size."""
        w = len(keys)
        head = " & ".join(rf"\multicolumn{{{w}}}{{c}}{{{bl} ({budget(N, f)})}}" for _, bl, N in BENCH)
        sub = " & ".join([" & ".join(HEADS[k] for k in keys)] * len(BENCH))
        cm = "".join(rf"\cmidrule(lr){{{2+w*i}-{1+w+w*i}}}" for i in range(len(BENCH)))
        rows = [ml + " & " + " & ".join(cellstr[(m, tag, k)] for _, tag, _ in
                                        [(None, tg, None) for tg, _, _ in BENCH] for k in keys) + r" \\"
                for m, ml in METHODS]
        wide = w * len(BENCH) > 12          # the appendix panel does not fit at this size
        return (r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{""" + ("4pt" if w == 2 else "3pt") + r"""}
""" + (r"\resizebox{\textwidth}{!}{%" + "\n" if wide else "") + r"""\begin{tabular}{l""" + ("c" * w) * len(BENCH) + r"""}
\toprule
& """ + head + r""" \\
""" + cm + r"""
Method & """ + sub + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""" + ("}" if wide else "") + r"""
\caption{""" + cap + r"""}
\label{""" + lab + r"""}
\end{table}
""")

    # The main text carries the tenth-of-the-bank panel; the twentieth doubles every budget and goes to the appendix.
    cap10 = (r"\textbf{Score error and ranking quality at a tenth of the benchmark}, tasks in parentheses. MAE in percentage points; $\tau$: Kendall correlation among a split's held-out agents. Mean over 30 splits; bold: best in the column; $^{\dagger}$/$^{\ast}$: significantly worse/better than \method.")
    cap20 = (r"\textbf{The same comparison at a fifth of the benchmark, with Spearman $\rho$.} Marks as above.")
    (T / "main.tex").write_text(render(panels[0][0], panels[0][1], ("mae", "tau"), cap10, "tab:main"))
    (T / "main20.tex").write_text(render(panels[1][0], panels[1][1], ("mae", "tau", "rho"), cap20, "tab:main20"))
    print("wrote main.tex and main20.tex")
    json.dump({f"{f}|{m}|{tag}|{key}": v for (f, m, tag, key), v in summary.items()}, open(RESULTS / "main_table_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
