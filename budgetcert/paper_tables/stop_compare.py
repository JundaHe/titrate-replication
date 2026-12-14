"""Fair comparison for "when to stop": our prospective stopping rule against every baseline's hindsight-optimal
stopping point.

No baseline states when to stop, so each baseline is given the best stopping point it could have had: the smallest
budget at which its own curve, averaged over the 30 splits, already meets the target.  That is a lower bound on what
any stopping rule could cost that baseline; our rule is charged the tasks it actually spends; the rule and its margin are fixed before the new
agent runs, and the count depends on its outcomes.  Two criteria are read off the same per-split predictions:
  hit   the share of test agents whose predicted full-bank pass rate is within ε of the truth reaches 0.90 (a
        criterion adopted for this comparison, looser than the 0.95 our rule states);
  mae   the mean absolute error over test agents falls below ε (the looser criterion of tab:tts).
Curves are interpolated linearly between the budgets a method was evaluated at; "≤K" marks a method that meets the
target already at the smallest budget it was evaluated at; "n.r." marks one that does not meet it at the largest.

Usage: BUDGETCERT_PAPER_DIR=<paper checkout> python -m budgetcert.paper_tables.stop_compare
"""
import json
import numpy as np
from budgetcert.paths import RESULTS, WORK, PAPER_DIR

BENCH = [("indep_verified", "Verified", 500), ("indep_lite", "Lite", 300), ("halcorebench_hard", "CORE", 45),
         ("haltaubench_airline", r"$\tau$-bench", 50), ("tb2", "TB 2.0", 89)]   # SWE-bench Pro omitted: no calibrated rule with 10 agents
TAG_FULL = {"indep_verified": "indep_verified", "indep_lite": "indep_lite", "halcorebench_hard": "hal:corebench_hard",
            "haltaubench_airline": "hal:taubench_airline", "tb2": "tb2"}
EPS = (0.04, 0.03, 0.02)
METHODS = [("random", "Random"), ("tiny", "tinyBenchmarks"), ("ctt", "CTT panel"), ("pta", r"\ptairt"), ("fluid", r"\fluid"),
           ("atlas", r"\atlas"), ("ours", "Ours")]


def curves(method, tag):
    """{K: [(pred, truth) per split]} over every budget the method was evaluated at."""
    out = {}
    if method == "ours":
        d = json.loads((RESULTS / f"score_pred_v12_dense_full/{tag}.json").read_text())
        for r in d["rows"]:
            for K, v in r["K"].items():
                out.setdefault(int(K), []).append((np.array(v["mix"]), np.array(r["truth"])))
    elif method == "random":
        d = json.loads((RESULTS / "score_baselines.json").read_text())[TAG_FULL[tag]]["random"]
        for K, rows in d.items():
            for r in rows:
                if r:
                    out.setdefault(int(K), []).append((np.array(r["pred"]), np.array(r["truth"])))
    elif method == "pta":
        d = json.loads((RESULTS / "score_baselines.json").read_text())[TAG_FULL[tag]]["pta"]
        for K, rows in d.items():
            for r in rows:
                if r:
                    out.setdefault(int(K), []).append((np.array(r["pred"]), np.array(r["truth"])))
    elif method == "atlas":
        for rep in range(30):
            f = WORK / f"atlas_work/{tag}_r{rep:02d}/pirt.json"
            if f.exists():
                for K, v in json.loads(f.read_text())["K"].items():
                    if v:
                        out.setdefault(int(K), []).append((np.array(v["pred"]), np.array(v["truth"])))
    elif method == "fluid":
        d = json.loads((RESULTS / f"fluid_official_{tag}.json").read_text())["est"]
        for K, preds in d["score"].items():
            for p, t in zip(preds, d["truth"]):
                out.setdefault(int(K), []).append((np.array(p), np.array(t)))
    elif method == "ctt":
        d = json.loads((RESULTS / f"ctt_dense/{tag}.json").read_text())
        for r in d["rows"]:
            for K, v in r["K"].items():
                out.setdefault(int(K), []).append((np.array(v["est"]), np.array(v["truth"])))
    elif method == "tiny":
        f = RESULTS / f"tiny/{tag}_e300.json"
        if f.exists():
            truth = {r["rep"]: np.array(r["truth"]) for r in json.loads((RESULTS / f"score_pred_v12/{tag}.json").read_text())["rows"]}
            for r in json.loads(f.read_text())["rows"]:
                for K, v in r["K"].items():
                    out.setdefault(int(K), []).append((np.array(v["gpirt"]["est"]), truth[r["rep"]]))
    return dict(sorted(out.items()))


def first_k(Ks, vals, ok):
    """Smallest budget at which ok(vals) holds, interpolating between grid points; (K, censored, reached)."""
    for i, (K, v) in enumerate(zip(Ks, vals)):
        if ok(v):
            if i == 0:
                return K, True, True
            K0, v0 = Ks[i - 1], vals[i - 1]
            frac = 0.0 if v == v0 else (thr(ok) - v0) / (v - v0)
            return K0 + frac * (K - K0), False, True
    return Ks[-1], False, False


def thr(ok):
    return ok.__defaults__[0]


def oracle(C, eps):
    Ks = list(C)
    hit = [float(np.mean([np.mean(np.abs(p - t) <= eps) for p, t in C[K]])) for K in Ks]
    mae = [float(np.mean([np.mean(np.abs(p - t)) for p, t in C[K]])) for K in Ks]
    def ok_hit(v, target=0.90): return v >= target
    def ok_mae(v, target=eps): return v <= target
    return first_k(Ks, hit, ok_hit), first_k(Ks, mae, ok_mae), Ks[-1]


def cell(res, N, kmax=None):
    K, cens, reached = res
    if not reached:
        return "n.r." + (f" ($>${kmax})" if kmax is not None and kmax < N - 0.5 else "")
    return (r"$\leq$" if cens else "") + f"{K:.0f}"


def main():
    stop = json.loads((RESULTS / "stopping_table_summary.json").read_text())
    lines_md = []; rows_tex = []
    hdr = "| bench | ε | ours: prospective tasks (hit) | " + " | ".join(f"{lab} hit≥0.90 / MAE≤ε" for _, lab in METHODS) + " |"
    lines_md += [hdr, "|" + "---|" * (3 + len(METHODS))]
    wins = {"hit": [0, 0], "mae": [0, 0]}
    strict = {"tot": 0, "win": 0, "undet": 0, "above": 0}   # the count the appendix text reports
    for tag, lab, N in BENCH:
        C = {m: curves(m, tag) for m, _ in METHODS}
        for eps in EPS:
            s = stop.get(f"{tag}|{eps:.2f}")
            ours_cell = f"{s['k']:.0f} ({s['hit_stop']:.2f})" if s else "--"
            parts = []; tex = []
            for m, mlab in METHODS:
                if not C[m]:
                    parts.append("--"); tex.append("-- & --"); continue
                (h, mm, kmax) = oracle(C[m], eps)
                ch, cm = cell(h, N, kmax), cell(mm, N, kmax)
                if h[2] and kmax < N and not h[1]:
                    pass
                parts.append(f"{ch} / {cm}" + ("" if kmax >= N else f" (grid to {kmax})"))
                tex.append(f"{ch} & {cm}")
                if m != "ours" and s and s["hit_stop"] >= 0.90:
                    strict["tot"] += 1
                    if not h[2] and kmax < s["k"] - 1e-9:
                        strict["undet"] += 1
                    elif (not h[2]) or s["k"] <= h[0] + 1e-9:
                        strict["win"] += 1
                    else:
                        strict["above"] += 1
                if m != "ours" and s:
                    for key, r in (("hit", h), ("mae", mm)):
                        wins[key][1] += 1
                        if (not r[2]) or s["k"] <= r[0] + 1e-9:
                            wins[key][0] += 1
            lines_md.append(f"| {lab} ({N}) | {eps*100:.0f} | {ours_cell} | " + " | ".join(parts) + " |")
            rows_tex.append((lab if eps == EPS[0] else "") + f" & {eps*100:.0f} & {ours_cell} & " + " & ".join(tex) + r" \\")
        rows_tex.append(r"\midrule")
    print("\n".join(lines_md))
    print(f"\nours prospective tasks <= baseline hindsight-optimal tasks (naive: every row, n.r. counted as a win): "
          f"hit criterion {wins['hit'][0]}/{wins['hit'][1]} cells, MAE criterion {wins['mae'][0]}/{wins['mae'][1]} cells")
    print(f"strict hit count (rows where ours meets 0.90; n.r. below our count is undetermined): "
          f"{strict['win']} at or below / {strict['undet']} undetermined / {strict['above']} above, of {strict['tot']}")
    T = PAPER_DIR / "tables"; T.mkdir(parents=True, exist_ok=True)
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{mlab}}}" for _, mlab in METHODS)
    sub = " & ".join(["hit & MAE"] * len(METHODS))
    (T / "stop_compare.tex").write_text(r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{2.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llc""" + "cc" * len(METHODS) + r"""}
\toprule
& & Ours, prospective & \multicolumn{""" + str(2 * len(METHODS)) + r"""}{c}{Hindsight-optimal stopping point of each method} \\
Benchmark & $\varepsilon$ & tasks (met) & """ + head + r""" \\
& & & """ + sub + r""" \\
\midrule
""" + "\n".join(rows_tex[:-1]) + r"""
\bottomrule
\end{tabular}}
\caption{\textbf{Our stopping rule against each baseline's best stopping point in hindsight.} Ours: mean stopping count and share within $\varepsilon$. Baselines: the smallest budget at which 90\% of agents are within $\varepsilon$ (hit) or the mean error is below $\varepsilon$ (MAE), read off their curves afterwards, so a lower bound on their cost. $\leq K$: met at the smallest budget evaluated; n.r.: not met at the largest.}
\label{tab:stop_compare}
\end{table}
""")
    print("wrote stop_compare.tex")


if __name__ == "__main__":
    main()
