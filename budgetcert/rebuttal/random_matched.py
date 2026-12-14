"""uniform-random task subsets on the same footing as tables/operating.tex.

Per bank, over the same 30 random 75/25 agent splits and the same test agents, the share of test agents within
eps in {4,3,2} points of their full-bank pass rate, and the MAE, for

  random        uniform random subset, scored on the observed pass rate on the tasks run (exactly what
                prediction/score_baselines.py does: one permutation rng(90000+rep) shared by all test agents of a split,
                Fluid's evaluation.random_accuracy = mean of the response matrix on the first K tasks).  On TB 2.0 the
                response matrix is the majority label of the five recorded attempts, as everywhere in the paper.
  random_att    TB 2.0 only: the same tasks, scored on the attempt-level pass rate (successes/trials) of the tasks run.
  random_irt    the same random tasks, scored with our Eq. main-score: observed outcomes on the tasks run plus model
                probabilities on the rest, with the prediction-side fit of score_pred.py (LAM_SPLIT=1): 2PL fitted with
                lambda_pred on the calibration agents, N(mean, sd) prior on theta from the calibration fit, grid EAP.
                lambda_pred under SEL=logloss is pick_lambda(Y, trn, rep), which is exactly the lambda stop_rule.py
                stores per split in results/stop_cond/<tag>.json, so it is read from there.
  ours_fixed    TITRATE (adaptive selection + Eq. main-score) at a budget fixed in advance, read from
                results/score_pred_v12_dense_full/<tag>.json (same pipeline as score_pred_v12; the 10% column equals
                the "ours" column of tables/tenth.tex, checked below).
  ours_stop     TITRATE's calibrated stopping rule, per-split hit_stop / mae_stop from results/stop_cond/<tag>.json.

Budgets: 10% and 20% of the bank (round(f*N), as budget() in main_table.py), and the stopping rule's mean count for
that bank and eps (Table 2's "tasks" column, mean over splits of k_mean, rounded).  Additionally the per-split matched
count (k_fix of stop_rule.py: the rounded mean stop count of that split).

Random draws: the single permutation of score_baselines.py (seed 90000+rep) is the primary arm; as a robustness check
the expected share under random selection is estimated with D further permutations per split (seed 500000+rep).

Usage:
  python -m budgetcert.rebuttal.random_matched run <tag>      # per-split metrics -> results/rebuttal/random_matched/per_split_<tag>.json
  python -m budgetcert.rebuttal.random_matched summarize      # summary.json / summary.md / operating_ext.tex
"""
import json
import sys
import numpy as np
from budgetcert.paths import RESULTS, DATA
from budgetcert.certificate.cert_eval import load, G
from budgetcert.core.splits import get_split
from budgetcert.core.method_v1 import P2
from budgetcert.core.method_v10 import fit_2pl_lam

OUT = RESULTS / "rebuttal" / "random_matched"
EPS = ("0.04", "0.03", "0.02")
D = 100                     # extra random permutations per split (robustness arm)
B = 2000                    # bootstrap resamples over splits
BENCH = [("indep_verified", "Verified", 500), ("indep_lite", "Lite", 300), ("hal:corebench_hard", "CORE", 45),
         ("hal:taubench_airline", r"$\tau$-bench", 50), ("tb2", "TB 2.0", 89)]


def budget(N, f):
    return max(2, int(round(f * N)))


def metrics(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float)
    e = np.abs(p - t)
    return {"share": {k: float(np.mean(e <= float(k))) for k in EPS},                 # paper convention (no tolerance)
            "share_tol": {k: float(np.mean(e <= float(k) + 1e-9)) for k in EPS},      # boundary ties counted as within
            "mae": 100 * float(np.mean(e))}


def avg_metrics(ms):
    return {"share": {k: float(np.mean([m["share"][k] for m in ms])) for k in EPS},
            "share_tol": {k: float(np.mean([m["share_tol"][k] for m in ms])) for k in EPS},
            "mae": float(np.mean([m["mae"] for m in ms]))}


def run(tag):
    short = tag.replace(":", "")
    Y, full = load(tag); n, N = Y.shape
    Patt = None
    if tag == "tb2":
        Dd = DATA / "indep_tbench2"
        Patt = np.load(Dd / "successes.npy").astype(float) / np.load(Dd / "trials.npy").astype(float)
        assert np.allclose(Patt.mean(1), full)
    R = json.loads((RESULTS / "stop_cond" / f"{short}.json").read_text())
    assert [r["rep"] for r in R] == list(range(30))
    DF = {r["rep"]: r for r in json.loads((RESULTS / "score_pred_v12_dense_full" / f"{short}.json").read_text())["rows"]}
    SB = json.loads((RESULTS / "score_baselines.json").read_text())[tag]["random"]
    kstop = {e: float(np.mean([r["eps"][e]["k_mean"] for r in R])) for e in EPS}
    Kmatch = {e: min(N, int(round(kstop[e]))) for e in EPS}
    K10, K20 = budget(N, .10), budget(N, .20)
    Kfix_rep = {e: [min(N, int(R[rep]["eps"][e]["k_fix"])) for rep in range(30)] for e in EPS}
    rows = []
    for rep in range(30):
        trn, tst = get_split(tag, n, rep)
        Ks = sorted({K10, K20, *Kmatch.values(), *(Kfix_rep[e][rep] for e in EPS)})
        truth = full[tst]
        # prediction-side fit (score_pred.py, LAM_SPLIT=1): lambda_pred = the lambda stop_rule stored for this split
        lam = float(R[rep]["lam"])
        ap, bp, thp = fit_2pl_lam(Y[trn], lam)
        PG = np.clip(P2(ap[None, :], bp[None, :], G[:, None]), 1e-6, 1 - 1e-6)
        L1, L0 = np.log(PG), np.log(1 - PG)
        prior = -.5 * ((G - float(thp.mean())) / float(thp.std())) ** 2

        def arms(perm):
            Yt = Y[tst][:, perm]                                              # (m, N), tasks in run order
            out = {"random": {}, "random_irt": {}}
            if Patt is not None:
                out["random_att"] = {}
            C = Yt[:, None, :] * L1[None][:, :, perm] + (1 - Yt)[:, None, :] * L0[None][:, :, perm]
            cum = np.cumsum(C, axis=2)                                        # (m, grid, N)
            for K in Ks:
                out["random"][K] = Yt[:, :K].mean(1)
                if Patt is not None:
                    out["random_att"][K] = Patt[tst][:, perm[:K]].mean(1)
                lw = prior[None, :] + cum[:, :, K - 1]
                w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
                th = w @ G                                                    # EAP, as score_pred
                P = P2(ap[None, :], bp[None, :], th[:, None])[:, perm]        # (m, N) in run order
                out["random_irt"][K] = (Yt[:, :K].sum(1) + P[:, K:].sum(1)) / N
            return out

        perm0 = np.random.default_rng(90000 + rep).permutation(N)              # score_baselines.py's permutation
        A0 = arms(perm0)
        for K in (K10, K20):                                                   # identical to the stored baseline
            assert np.allclose(A0["random"][K], SB[str(K)][rep]["pred"]) and np.allclose(truth, SB[str(K)][rep]["truth"])
        g = np.random.default_rng(500000 + rep)
        AD = [arms(g.permutation(N)) for _ in range(D)]
        df = DF[rep]; assert np.allclose(df["truth"], truth)
        rec = {"rep": rep, "lam": lam, "Ks": Ks, "m": len(tst), "primary": {}, "draws": {}, "ours_fixed": {}, "ours_stop": {}}
        for arm in A0:
            rec["primary"][arm] = {str(K): metrics(A0[arm][K], truth) for K in Ks}
            rec["draws"][arm] = {str(K): avg_metrics([metrics(a[arm][K], truth) for a in AD]) for K in Ks}
        rec["ours_fixed"] = {str(K): metrics(df["K"][str(K)]["mix"], truth) for K in Ks}
        rec["ours_stop"] = {e: {"hit": R[rep]["eps"][e]["hit_stop"], "mae": 100 * R[rep]["eps"][e]["mae_stop"],
                                "k_mean": R[rep]["eps"][e]["k_mean"], "k_fix": Kfix_rep[e][rep],
                                "hit_fix_stoprule": R[rep]["eps"][e]["hit_fix"]} for e in EPS}
        rows.append(rec)
        print(f"{tag} rep {rep} lam={lam}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"per_split_{short}.json").write_text(json.dumps(
        {"tag": tag, "N": N, "K10": K10, "K20": K20, "Kmatch": Kmatch, "kstop_mean": kstop, "D": D, "rows": rows}))


def boot(d, seed=1):
    d = np.asarray(d, float)
    g = np.random.default_rng(seed)
    bs = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "excl0": bool(lo > 0 or hi < 0)}


def summarize():
    from budgetcert.paper_tables.main_table import preds
    S = {}
    atlas = json.loads((RESULTS / "atlas_stop_summary.json").read_text())
    stopsum = json.loads((RESULTS / "stopping_table_summary.json").read_text())
    for tag, lab, N in BENCH:
        short = tag.replace(":", "")
        f = OUT / f"per_split_{short}.json"
        if not f.exists():
            continue
        P = json.loads(f.read_text()); rows = P["rows"]; K10, K20, Km = P["K10"], P["K20"], P["Kmatch"]
        arms = [a for a in rows[0]["primary"]]
        # check: TITRATE at 10% from dense_full == tables/tenth.tex "ours" (score_pred_v12)
        o10 = preds("ours", short, K10)
        tenth_ours = float(np.mean([np.mean(np.abs(p - t) <= 0.04) for p, t in o10.values()]))
        dense10 = float(np.mean([r["ours_fixed"][str(K10)]["share"]["0.04"] for r in rows]))
        assert abs(tenth_ours - dense10) < 1e-12, (tag, tenth_ours, dense10)
        assert abs(tenth_ours - stopsum[f"{short}|0.04"]["share10"]["ours"]) < 1e-12
        b = {"N": N, "K10": K10, "K20": K20, "Kmatch": Km, "kstop_mean": P["kstop_mean"],
             "check_tenth_equals_ours_fixed10": {"tenth_tex_ours": tenth_ours, "dense_full_K10": dense10}, "eps": {}}
        for e in EPS:
            K = Km[e]
            def col(src, KK, key="share", arm=None, kind="primary"):
                vals = []
                for r in rows:
                    kk = KK(r) if callable(KK) else KK
                    m = r[kind][arm][str(kk)] if arm else r[src][str(kk)]
                    vals.append(m[key][e] if key in ("share", "share_tol") else m[key])
                return np.array(vals)
            stop_hit = np.array([r["ours_stop"][e]["hit"] for r in rows])
            stop_mae = np.array([r["ours_stop"][e]["mae"] for r in rows])
            kfix = lambda r: r["ours_stop"][e]["k_fix"]
            cell = {"ours_stop": {"tasks": P["kstop_mean"][e], "met": float(stop_hit.mean()), "mae": float(stop_mae.mean())}}
            for nm, KK in (("10", K10), ("20", K20), ("matched", K), ("matched_per_split", kfix)):
                ent = {"tasks": (KK if not callable(KK) else float(np.mean([kfix(r) for r in rows])))}
                for arm in arms:
                    ent[arm] = {"met": float(col(None, KK, "share", arm).mean()), "met_tol": float(col(None, KK, "share_tol", arm).mean()),
                                "mae": float(col(None, KK, "mae", arm).mean()),
                                "met_expected_D": float(col(None, KK, "share", arm, "draws").mean()),
                                "met_tol_expected_D": float(col(None, KK, "share_tol", arm, "draws").mean()),
                                "mae_expected_D": float(col(None, KK, "mae", arm, "draws").mean())}
                ent["ours_fixed"] = {"met": float(col("ours_fixed", KK, "share").mean()), "met_tol": float(col("ours_fixed", KK, "share_tol").mean()),
                                     "mae": float(col("ours_fixed", KK, "mae").mean())}
                cell[nm] = ent
            # paired differences over splits: TITRATE stop minus each arm at the matched count
            diffs = {}
            for nm, KK in (("matched", K), ("matched_per_split", kfix)):
                for arm in arms:
                    diffs[f"stop_minus_{arm}@{nm}"] = {
                        "share": boot(stop_hit - col(None, KK, "share", arm)),
                        "share_vs_expected_D": boot(stop_hit - col(None, KK, "share", arm, "draws")),
                        "mae": boot(stop_mae - col(None, KK, "mae", arm))}
                diffs[f"stop_minus_ours_fixed@{nm}"] = {"share": boot(stop_hit - col("ours_fixed", KK, "share")),
                                                        "mae": boot(stop_mae - col("ours_fixed", KK, "mae"))}
            for nm, KK in (("10", K10), ("20", K20)):
                diffs[f"ours_fixed_minus_random@{nm}"] = {"share": boot(col("ours_fixed", KK, "share") - col(None, KK, "share", "random")),
                                                          "mae": boot(col("ours_fixed", KK, "mae") - col(None, KK, "mae", "random"))}
                diffs[f"ours_fixed_minus_random_irt@{nm}"] = {"share": boot(col("ours_fixed", KK, "share") - col(None, KK, "share", "random_irt")),
                                                              "mae": boot(col("ours_fixed", KK, "mae") - col(None, KK, "mae", "random_irt"))}
                diffs[f"stop_minus_random@{nm}"] = {"share": boot(stop_hit - col(None, KK, "share", "random"))}
            cell["diffs"] = diffs
            a = atlas.get(f"{short}|0.1")
            if a:
                cell["atlas_se0.1"] = {"tasks": a["items"], "met": a[f"hit{int(round(float(e)*100))}"], "mae": a["mae"]}
            b["eps"][e] = cell
        S[tag] = b
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    write_md(S)


def f2(x):
    return f"{x:.2f}"


def ci(d):
    return f"{d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" + ("*" if d["excl0"] else "")


def write_md(S):
    L = ["# Random subsets on the same footing as Table 3 (tables/operating.tex)", "",
         "met = share of test agents within ε of their full-bank pass rate (mean over 30 splits); MAE in points.",
         "Random = observed pass rate on the tasks run (score_baselines.py; single permutation per split, seed 90000+rep).",
         "Random+IRT = the same random tasks scored with Eq. main-score (our prediction-side 2PL fit).",
         "TITRATE fixed = adaptive selection + Eq. main-score at a budget fixed in advance (score_pred_v12_dense_full).",
         "TITRATE stop = calibrated stopping rule (stop_cond; Table 2). matched = Table 2's mean stopping count, rounded.",
         "Δ = TITRATE stop − Random at the matched count, paired bootstrap over splits (2000 resamples, 95% CI; * = CI excludes 0).", ""]
    tex_rows = {}
    for e in EPS:
        pe = int(round(float(e) * 100))
        L += [f"## ε = {pe} points", "",
              "| Bank | 10%: tasks | Random | Rand+IRT | TITRATE fixed | 20%: tasks | Random | Rand+IRT | TITRATE fixed | ATLAS tasks | ATLAS met | TITRATE stop tasks | TITRATE stop met | Random @matched | Rand+IRT @matched | TITRATE fixed @matched | Δ met (stop − Random@matched) |",
              "|---|" + "---|" * 16]
        tex_rows[e] = []
        for tag, lab, N in BENCH:
            if tag not in S:
                continue
            c = S[tag]["eps"][e]
            m = c["matched"]; a = c.get("atlas_se0.1")
            d = c["diffs"]["stop_minus_random@matched"]["share"]
            L.append(f"| {lab.replace('$', '').replace(chr(92) + 'tau', 'τ')} ({N}) | {c['10']['tasks']} | {f2(c['10']['random']['met'])} | {f2(c['10']['random_irt']['met'])} | {f2(c['10']['ours_fixed']['met'])} | "
                     f"{c['20']['tasks']} | {f2(c['20']['random']['met'])} | {f2(c['20']['random_irt']['met'])} | {f2(c['20']['ours_fixed']['met'])} | "
                     + (f"{a['tasks']:.0f} | {f2(a['met'])} | " if a else "-- | -- | "))
            L[-1] += (f"{c['ours_stop']['tasks']:.0f} | {f2(c['ours_stop']['met'])} | {f2(m['random']['met'])} (K={m['tasks']}) | {f2(m['random_irt']['met'])} | {f2(m['ours_fixed']['met'])} | {ci(d)} |")
            tex_rows[e].append((lab, N, c))
        L += ["", f"MAE (points), ε = {pe} rows share the budgets above:", "",
              "| Bank | Random 10% | Rand+IRT 10% | TITRATE 10% | Random 20% | Rand+IRT 20% | TITRATE 20% | TITRATE stop | Random @matched | Rand+IRT @matched | TITRATE fixed @matched | ΔMAE stop − Random@matched |",
              "|---|" + "---|" * 11]
        for lab, N, c in tex_rows[e]:
            m = c["matched"]
            L.append(f"| {lab.replace('$', '').replace(chr(92) + 'tau', 'τ')} | {c['10']['random']['mae']:.2f} | {c['10']['random_irt']['mae']:.2f} | {c['10']['ours_fixed']['mae']:.2f} | "
                     f"{c['20']['random']['mae']:.2f} | {c['20']['random_irt']['mae']:.2f} | {c['20']['ours_fixed']['mae']:.2f} | {c['ours_stop']['mae']:.2f} | "
                     f"{m['random']['mae']:.2f} | {m['random_irt']['mae']:.2f} | {m['ours_fixed']['mae']:.2f} | {ci(c['diffs']['stop_minus_random@matched']['mae'])} |")
        L += ["", "Paired differences (share within ε), bootstrap 95% CI:", "",
              "| Bank | stop − Rand+IRT @matched | stop − TITRATE fixed @matched | TITRATE − Random @10% | TITRATE − Random @20% | TITRATE − Rand+IRT @20% | stop − Random @20% | stop − Random @per-split matched |",
              "|---|" + "---|" * 7]
        for lab, N, c in tex_rows[e]:
            dd = c["diffs"]
            L.append(f"| {lab.replace('$', '').replace(chr(92) + 'tau', 'τ')} | {ci(dd['stop_minus_random_irt@matched']['share'])} | {ci(dd['stop_minus_ours_fixed@matched']['share'])} | "
                     f"{ci(dd['ours_fixed_minus_random@10']['share'])} | {ci(dd['ours_fixed_minus_random@20']['share'])} | {ci(dd['ours_fixed_minus_random_irt@20']['share'])} | "
                     f"{ci(dd['stop_minus_random@20']['share'])} | {ci(dd['stop_minus_random@matched_per_split']['share'])} |")
        L += ["", "Robustness: Random and Rand+IRT met averaged over 100 extra random permutations per split (expected share under random selection), and with boundary ties counted as within ε (|err| ≤ ε + 1e-9):", "",
              "| Bank | Random@matched (100 draws) | Rand+IRT@matched (100 draws) | Random@20% (100 draws) | Random@matched, ties within | Random@20%, ties within | Δ stop − Random@matched (100 draws) |",
              "|---|" + "---|" * 6]
        for lab, N, c in tex_rows[e]:
            m, t2 = c["matched"], c["20"]
            L.append(f"| {lab.replace('$', '').replace(chr(92) + 'tau', 'τ')} | {f2(m['random']['met_expected_D'])} | {f2(m['random_irt']['met_expected_D'])} | {f2(t2['random']['met_expected_D'])} | "
                     f"{f2(m['random']['met_tol'])} | {f2(t2['random']['met_tol'])} | {ci(c['diffs']['stop_minus_random@matched']['share_vs_expected_D'])} |")
        if "tb2" in S:
            c = S["tb2"]["eps"][e]
            L += ["", f"TB 2.0, random scored on attempt-level pass rate (successes/trials on the tasks run) instead of the majority label: "
                  f"10% {f2(c['10']['random_att']['met'])}, 20% {f2(c['20']['random_att']['met'])}, matched (K={c['matched']['tasks']}) {f2(c['matched']['random_att']['met'])}; "
                  f"MAE {c['10']['random_att']['mae']:.2f} / {c['20']['random_att']['mae']:.2f} / {c['matched']['random_att']['mae']:.2f}; "
                  f"Δ stop − this arm @matched {ci(c['diffs']['stop_minus_random_att@matched']['share'])}."]
        L.append("")
    L += ["## Check", ""]
    for tag in S:
        ch = S[tag]["check_tenth_equals_ours_fixed10"]
        L.append(f"- {tag}: Table 3 'a tenth of the bank' met = {ch['tenth_tex_ours']:.4f} = TITRATE fixed at K10 from score_pred_v12_dense_full = {ch['dense_full_K10']:.4f}")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    # LaTeX in the layout of tables/operating.tex, extended (eps = 4 panel only, like Table 3)
    e = "0.04"
    rows = []
    for lab, N, c in tex_rows[e]:
        a = c.get("atlas_se0.1"); m = c["matched"]
        rows.append(f"{lab} ({N}) & {c['10']['tasks']} & {f2(c['10']['random']['met'])} & {f2(c['10']['ours_fixed']['met'])} & "
                    f"{c['20']['tasks']} & {f2(c['20']['random']['met'])} & {f2(c['20']['ours_fixed']['met'])} & "
                    + (f"{a['tasks']:.0f} & {f2(a['met'])} & " if a else "-- & -- & ")
                    + f"{c['ours_stop']['tasks']:.0f} & {f2(c['ours_stop']['met'])} & {f2(m['random']['met'])} & {f2(m['random_irt']['met'])} \\\\")
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccccccccc}
\toprule
& \multicolumn{3}{c}{10\% of the benchmark} & \multicolumn{3}{c}{20\% of the benchmark} & \multicolumn{2}{c}{\atlas, $\se(\hat\theta)\le0.1$} & \multicolumn{4}{c}{\method\ stopping rule, $\varepsilon=4$; same count} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-13}
Benchmark (tasks) & tasks & Random & \method & tasks & Random & \method & tasks & met & tasks & \method & Random & Rand.+IRT \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Share of test agents within four points of their full-benchmark score.}
\end{table}
"""
    (OUT / "operating_ext.tex").write_text(tex)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        summarize()
