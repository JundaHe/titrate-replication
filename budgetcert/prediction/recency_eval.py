"""Recency of the calibration pool under temporal shift.

Chronological splits (6 cutoffs: the earliest 50, 55, ..., 75% of agents calibrate, the next 25% are new). Three
calibration pools per cutoff: every earlier agent (<base>@chrono, the paper's setting), the M most recent earlier agents
(<base>@chrono:recentM), and M earlier agents drawn at random (<base>@chrono:randM, the same pool size without recency).
Reads results/score_pred_v12/ (score error at 10% and 20%), results/stop_cond/ (per-agent stopping rule at 4 points) and
results/cert_eval_nocap_v11/ (certificate at stated reliability 0.95). Writes results/recency.json and
<PAPER_DIR>/tables/recency.tex (means over the 6 cutoffs) plus tables/recency_cutoffs.tex (score error per cutoff).
"""
import json, glob
import numpy as np
from budgetcert.paths import RESULTS, PAPER_DIR, WORK

BENCH = [("indep_verified", "SWE-bench Verified", 500, (30, 60)), ("indep_lite", "SWE-bench Lite", 300, (20, 40)),
         ("tb2", "Terminal-Bench 2.0", 89, (30, 60))]
TARGETS = ("0.85", "0.9")


def budget(N, f):
    return max(2, int(round(f * N)))


def mae_by_cutoff(tag, K):
    f = RESULTS / "score_pred_v12" / f"{tag.replace(':', '')}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    out = {}
    for r in d["rows"]:
        if str(K) in r["K"]:
            out[r["rep"]] = 100 * float(np.mean(np.abs(np.array(r["K"][str(K)]["mix"]) - np.array(r["truth"]))))
    return out


def stop_by_cutoff(tag, eps="0.04"):
    f = RESULTS / "stop_cond" / f"{tag.replace(':', '')}.json"
    if not f.exists():
        return None
    return {r["rep"]: (r["eps"][eps]["hit_stop"], r["eps"][eps]["k_mean"]) for r in json.loads(f.read_text())}


def cert_by_cutoff(tag, tgt, alpha="0.05"):
    rows = []
    for f in glob.glob(str(RESULTS / "cert_eval_nocap_v11" / f"{tag.replace(':', '')}_r*.json")):
        rows += json.loads(open(f).read())
    if not rows:
        return None
    return {r["rep"]: tuple(r["targets"][tgt]["ours"][alpha]) for r in rows}


def _key(tag):
    return tag.replace(":", "")


def baseline_mae(tag, base, N, K):
    """{method: {rep: MAE in points}} for Fluid, ATLAS p-IRT, the classical panel and the random subset on one tag."""
    import glob as _g
    from budgetcert.core.compare_all import load as cload
    from budgetcert.core.splits import get_split, n_reps
    out = {}
    cands = _g.glob(str(RESULTS / f"fluid_official_{tag}.json")) + _g.glob(str(RESULTS / f"fluid_official_{_key(tag)}.json"))
    if cands:
        d = json.loads(open(cands[0]).read()).get("est")
        if d and str(K) in d["score"]:
            out["fluid"] = {r: 100 * float(np.mean(np.abs(np.array(p) - np.array(t)))) for r, (p, t) in enumerate(zip(d["score"][str(K)], d["truth"]))}
    a = {}
    for rep in range(6):
        f = WORK / f"atlas_work/{_key(tag)}_r{rep:02d}/pirt.json"
        if f.exists():
            v = json.loads(f.read_text())["K"].get(str(K))
            if v:
                a[rep] = 100 * float(np.mean(np.abs(np.array(v["pred"]) - np.array(v["truth"]))))
    if a:
        out["atlas"] = a
    for meth in ("ctt", "mr"):
        cands = _g.glob(str(RESULTS / f"{meth}/{_key(tag)}.json")) + _g.glob(str(RESULTS / f"{meth}/{tag}.json"))
        if cands:
            d = json.loads(open(cands[0]).read())
            c = {r["rep"]: 100 * float(np.mean(np.abs(np.array(r["K"][str(K)]["est"]) - np.array(r["K"][str(K)]["truth"]))))
                 for r in d["rows"] if str(K) in r["K"] and "est" in r["K"][str(K)]}
            if c:
                out[meth] = c
    # PTA-IRT on the same tags (archive/run_pta_ours.py, no-trajectory mode): pred_full / true_full per fold at calib_frac
    pname = tag.replace("indep_", "").replace("@chrono:", "_chrono_").replace("@chrono", "_chrono")
    pf = RESULTS / "pta_irt" / f"pta_ours_{pname}_r30_c0_seed42.json"
    if pf.exists():
        pt = {}
        for fo in json.loads(pf.read_text())["folds"]:
            for e in fo["results"][0]["by_calib_frac"]:
                if e["n_calib_items"] == K or abs(e["n_calib_items"] - K) <= 1:
                    pt[int(fo["fold"])] = 100 * float(np.mean(np.abs(np.array(e["pred_full"]) - np.array(e["true_full"]))))
        if pt:
            out["pta"] = pt
    Y, full = cload(base); n = Y.shape[0]
    rnd = {}
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep); perm = np.random.default_rng(90000 + rep).permutation(N)
        rnd[rep] = 100 * float(np.mean([abs(Y[i, perm[:K]].mean() - full[i]) for i in tst]))
    out["random"] = rnd
    return out


def baselines_table(out_rows):
    """tables/recency_baselines.tex: score MAE of every method per calibration pool."""
    METH = [("ours", "Ours"), ("fluid", r"\fluid"), ("atlas", r"\atlas\ (p-IRT)"), ("pta", r"\ptairt"), ("ctt", "CTT panel"), ("mr", "Mid-range"), ("random", "Random")]
    rows = []
    for base, lab, N, Ms in BENCH:
        arms = [(f"{base}@chrono", "all earlier")]
        for M in Ms:
            arms += [(f"{base}@chrono:recent{M}", f"recent {M}"), (f"{base}@chrono:rand{M}", f"random {M}")]
        for tag, alab in arms:
            cells = []
            for f in (.10, .20):
                K = budget(N, f)
                m = mae_by_cutoff(tag, K)
                if m is None:
                    cells += ["--"] * len(METH); continue
                bl = baseline_mae(tag, base, N, K); bl["ours"] = m
                vals = {k: float(np.mean(list(v.values()))) for k, v in bl.items()}
                best = min(vals.values())
                for k, _ in METH:
                    if k not in vals:
                        cells.append("--"); continue
                    s = f"{vals[k]:.2f}"
                    cells.append(r"\textbf{" + s + "}" if abs(vals[k] - best) < 1e-9 else s)
                    out_rows[f"{tag}|{K}|{k}"] = vals[k]
            rows.append(f"{lab} & {alab} & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    if rows and rows[-1] == r"\midrule":
        rows.pop()
    head = " & ".join(l for _, l in METH)
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{ll""" + "c" * (2 * len(METH)) + r"""}
\toprule
& & \multicolumn{""" + str(len(METH)) + r"""}{c}{10\% of the benchmark} & \multicolumn{""" + str(len(METH)) + r"""}{c}{20\% of the benchmark} \\
\cmidrule(lr){3-""" + str(2 + len(METH)) + r"""}\cmidrule(lr){""" + str(3 + len(METH)) + "-" + str(2 + 2 * len(METH)) + r"""}
Bank & Calibration pool & """ + head + " & " + head + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{\textbf{Every method under the same training windows.} Score MAE in percentage points for the later agents, mean over the six chronological cutoffs: all earlier agents, the $M$ most recent, or $M$ at random. Every baseline is refitted on each pool by its released code; the random subset needs no calibration. Bold: best in the row.}
\label{tab:recency_baselines}
\end{table}
"""
    (PAPER_DIR / "tables" / "recency_baselines.tex").write_text(tex)
    print("\n".join(rows))


def main():
    out, rows, cut_rows = {}, [], []
    for base, lab, N, Ms in BENCH:
        arms = [(f"{base}@chrono", "all earlier")]
        for M in Ms:
            arms += [(f"{base}@chrono:recent{M}", f"recent {M}"), (f"{base}@chrono:rand{M}", f"random {M}")]
        for tag, alab in arms:
            rec = {"label": alab}
            m10, m20 = mae_by_cutoff(tag, budget(N, .10)), mae_by_cutoff(tag, budget(N, .20))
            st = stop_by_cutoff(tag)
            if m10 is None or m20 is None:
                continue
            rec["mae10"] = float(np.mean(list(m10.values()))); rec["mae20"] = float(np.mean(list(m20.values())))
            rec["mae10_by_cutoff"] = [m10.get(r) for r in range(6)]
            if st:
                rec["stop_hit4"] = float(np.mean([v[0] for v in st.values()])); rec["stop_k4"] = float(np.mean([v[1] for v in st.values()]))
            for t in TARGETS:
                c = cert_by_cutoff(tag, t)
                if c:
                    rec[f"cert{t}_rel"] = float(np.mean([v[0] for v in c.values()])); rec[f"cert{t}_K"] = float(np.mean([v[1] for v in c.values()]))
            out[tag] = rec
            g = lambda k, fmt: (fmt % rec[k]) if k in rec else "--"
            rows.append(f"{lab} & {alab} & {g('mae10', '%.2f')} & {g('mae20', '%.2f')} & {g('stop_k4', '%.0f')} & {g('stop_hit4', '%.2f')} & "
                        f"{g('cert0.85_K', '%.0f')} & {g('cert0.85_rel', '%.2f')} & {g('cert0.9_K', '%.0f')} & {g('cert0.9_rel', '%.2f')} \\\\")
            cut_rows.append(f"{lab} & {alab} & " + " & ".join("--" if v is None else f"{v:.2f}" for v in rec["mae10_by_cutoff"]) + r" \\")
        rows.append(r"\midrule"); cut_rows.append(r"\midrule")
    for L in (rows, cut_rows):
        if L and L[-1] == r"\midrule":
            L.pop()
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llcccccccc}
\toprule
& & \multicolumn{2}{c}{Score MAE} & \multicolumn{2}{c}{Stopping, $\varepsilon=4$} & \multicolumn{2}{c}{Certificate $\tau^*=0.85$} & \multicolumn{2}{c}{Certificate $\tau^*=0.90$} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Benchmark & Calibration pool & 10\% & 20\% & tasks & met & tasks & met & tasks & met \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Does a recent training pool transfer better across time?} Six cutoffs; the next 25\% of agents by date are new. All earlier: every available agent calibrates; Recent $M$: the $M$ most recent; Random $M$: $M$ at random. MAE in points; stated reliability 0.95.}
\label{tab:recency}
\end{table}
"""
    tex2 = r"""\begin{table}[t]
\centering\footnotesize
\begin{tabular}{llcccccc}
\toprule
& & \multicolumn{6}{c}{Cutoff (share of agents available for calibration)} \\
\cmidrule(lr){3-8}
Benchmark & Calibration pool & 50\% & 55\% & 60\% & 65\% & 70\% & 75\% \\
\midrule
""" + "\n".join(cut_rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Score error over time.} Mean absolute error in percentage points at a tenth of the bank for the next 25\% of agents after each cutoff, by training pool.}
\label{tab:recency_cutoffs}
\end{table}
"""
    T = PAPER_DIR / "tables"; T.mkdir(parents=True, exist_ok=True)
    (T / "recency.tex").write_text(tex); (T / "recency_cutoffs.tex").write_text(tex2)
    bl = {}
    baselines_table(bl); out["baselines"] = bl
    (RESULTS / "recency.json").write_text(json.dumps(out, indent=1))
    print("\n".join(rows)); print(); print("\n".join(cut_rows))


if __name__ == "__main__":
    main()
