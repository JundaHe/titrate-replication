"""Table 4 (tab:ttt) with every method ranked by its OWN predicted full-bank pass rate.

Curves (mean Kendall tau over the 30 splits vs tasks per test agent K; target = official full-bank pass rate):
  Ours                 score_pred_v12_dense_full (unchanged; same as results/tasks_to_target_score.json)
  Fluid (orig)         paper row: tau of Fluid's MAP ability, stored grid of fluid_official_<tag>.json
  Fluid (orig, dense)  same ability, every K = 1..N (rebuttal/fluid_dense.py; bitwise equal to the stored grid)
  Fluid (score)        Fluid's own predicted full-bank score (observed on run tasks + its 2PL on the rest), every K
  ATLAS (orig)         paper row: theta from work/atlas_work/*/done.json, grid as in tasks_to_target.py
  ATLAS (orig, same run) theta from the CAT realization the p-IRT score uses (selected_items_0), every K
  ATLAS (score)        ATLAS's own p-IRT (official 04) predicted full-bank score, every K (rebuttal/atlas_dense.py)
Targets, interpolation, n.r. (+inf), 2000-resample split bootstrap and paired bootstrap are those of
budgetcert.prediction.tasks_to_target (functions imported, not copied).
Writes results/rebuttal/ttt_unified/{summary.json, summary.md}.
Usage: python -m budgetcert.rebuttal.ttt_unified
"""
import json, glob
import numpy as np
from budgetcert.paths import RESULTS
from budgetcert.core.compare_all import load, fluid, atlas_paths, tau, NR
from budgetcert.core.splits import n_reps
from budgetcert.prediction.tasks_to_target import first_k, need, TG

OUT = RESULTS / "rebuttal/ttt_unified"
BENCH = [("indep_verified", "SWE-bench Verified"), ("indep_lite", "SWE-bench Lite"), ("hal:corebench_hard", "CORE-bench Hard"),
         ("hal:taubench_airline", "τ-bench airline"), ("tb2", "Terminal-Bench 2.0")]
MAIN = ["Fluid (orig)", "Fluid (score)", "ATLAS (orig)", "ATLAS (score)", "Ours"]
EXTRA = ["Fluid (orig, dense)", "ATLAS (orig, same run)"]


def boot_ci(x, B=2000, seed=2):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    g = np.random.default_rng(seed)
    bs = [x[g.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(x))]


def paired_full(a, b, B=2000, seed=3):
    """paired bootstrap over splits of mean(b - a) on the splits where both exist."""
    a, b = np.asarray(a, float), np.asarray(b, float); m = np.isfinite(a) & np.isfinite(b); d = (b - a)[m]
    g = np.random.default_rng(seed)
    bs = [d[g.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(d))]


def curves_for(tag):
    Y, full = load(tag); n, N = Y.shape; R = n_reps(tag); t_ = tag.replace(":", "")
    C = {}
    sp = json.loads((NR / f"score_pred_v12_dense_full/{t_}.json").read_text())
    Kg = sorted(int(k) for k in sp["rows"][0]["K"])
    C["Ours"] = (Kg, np.array([[tau(np.array(r["truth"]), np.array(r["K"][str(K)]["mix"])) for K in Kg] for r in sp["rows"]]))
    F = fluid(tag); ks = list(F["ks"])
    C["Fluid (orig)"] = (ks, np.array([[F["tau"][f"fluid|{k}"][r] for k in ks] for r in range(R)]))
    Kall = list(range(1, N + 1))
    fa = np.full((R, N), np.nan); fs = np.full((R, N), np.nan)
    for r in range(R):
        z = np.load(OUT / f"fluid_dense/{t_}_r{r:02d}.npz")
        assert np.array_equal(z["truth"], np.array(F["est"]["truth"][r]))
        for K in Kall:
            fa[r, K - 1] = tau(z["truth"], z["ability"][:, K - 1])
            fs[r, K - 1] = tau(z["truth"], z["score"][:, K - 1])
    C["Fluid (orig, dense)"] = (Kall, fa); C["Fluid (score)"] = (Kall, fs)
    # ATLAS paper row, exactly as tasks_to_target.py builds it
    A = atlas_paths(tag, Y)
    ka = [k for k in range(1, N + 1) if k <= 100 or k % 5 == 0]
    M = np.full((R, len(ka)), np.nan)
    for r in A:
        for j, K in enumerate(ka):
            M[r, j] = tau(full[A[r]["tst"]], np.array([A[r]["at"](i, K=K)[0] for i in A[r]["tst"]]), J=4)
    C["ATLAS (orig)"] = (ka, M)
    ath = np.full((R, N), np.nan); asc = np.full((R, N), np.nan)
    for r in range(R):
        f = OUT / f"atlas_dense/{t_}_r{r:02d}.npz"
        if not f.exists(): continue
        z = np.load(f); tst = z["tst"]
        th = z["theta"].copy()
        for j, i in enumerate(tst):                 # agents official 03 skips: ends of the order, as atlas_paths does
            if not z["has_path"][j]:
                th[j] = 100.0 if Y[i].mean() == 1 else -100.0
        for K in Kall:
            ath[r, K - 1] = tau(z["truth"], th[:, K - 1], J=4)
            asc[r, K - 1] = tau(z["truth"], z["pred"][:, K - 1], J=4)
    C["ATLAS (orig, same run)"] = (Kall, ath); C["ATLAS (score)"] = (Kall, asc)
    return C, N, R, len(A)


def main():
    out = {}
    for tag, label in BENCH:
        C, N, R, nA = curves_for(tag)
        rec = {"N": N, "splits": R, "atlas_splits": nA, "need": {}, "paired": {}, "full_bank_tau": {}, "full_bank_diff": {}}
        for m, (Ks, M) in C.items():
            rec["need"][m] = {str(t): need(Ks, M, t) for t in TG}
            assert Ks[-1] == N, (m, Ks[-1], N)
            rec["full_bank_tau"][m] = boot_ci(M[:, -1])
            rec["full_bank_tau"][m + " per split"] = [float(x) for x in M[:, -1]]
        # paired bootstrap, identical construction to tasks_to_target.py (rng(1), same split resamples for all methods)
        Ko, Mo = C["Ours"]; g = np.random.default_rng(1); R_ = Mo.shape[0]
        idxs = [g.integers(0, R_, R_) for _ in range(2000)]
        for m, (Ks, M) in C.items():
            if m == "Ours": continue
            rec["paired"][m] = {}
            for t in TG:
                d = []
                for idx in idxs:
                    a = first_k(Ks, np.nanmean(M[idx], 0), t); o = first_k(Ko, np.nanmean(Mo[idx], 0), t)
                    a = np.inf if a != a else a; o = np.inf if o != o else o
                    d.append(0.0 if (a == np.inf and o == np.inf) else a - o)
                d = np.array(d)
                rec["paired"][m][str(t)] = [float(np.percentile(d, 2.5, method="lower")), float(np.percentile(d, 97.5, method="higher")), float((d > 0).mean())]
        for base in ("Fluid", "ATLAS"):
            o_ = "Fluid (orig)" if base == "Fluid" else "ATLAS (orig, same run)"
            rec["full_bank_diff"][f"{base}: score - orig"] = paired_full(C[o_][1][:, -1], C[f"{base} (score)"][1][:, -1])
        rec["full_bank_diff"]["ATLAS: orig(paper run) - orig(same run)"] = paired_full(C["ATLAS (orig, same run)"][1][:, -1], C["ATLAS (orig)"][1][:, -1])
        out[label] = rec
        print(label, {m: round(v[0], 3) for m, v in rec["full_bank_tau"].items() if "per split" not in m}, flush=True)
        for t in TG:
            print(f"  τ={t}: " + "  ".join(f"{m} {v[str(t)][0]:.1f}" for m, v in rec["need"].items()), flush=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    (OUT / "summary.md").write_text(markdown(out))


def cell(rec, m, t, best):
    pt, lo, hi, _ = rec["need"][m][str(t)]
    sig, rsig = "", ""
    if m != "Ours":
        p = rec["paired"][m][str(t)]
        sig = "†" if p[0] > 0 else ""
        rsig = "‡" if p[1] < 0 else ""
    if pt != pt:
        return "n.r." + sig
    cens = m != "Ours" and np.isfinite(lo) and np.isfinite(hi) and abs(hi - lo) < 1e-6 and abs(pt - lo) < 1e-6
    iv = f" [{lo:.0f}, n.r.]" if hi == float("inf") else f" ± {(hi - lo) / 2:.0f}"
    s = ("≤ " if cens else "") + f"{pt:.0f}" + ("" if cens else iv) + sig + rsig
    return f"**{s}**" if best is not None and abs(pt - best) < 1e-9 else s


def table(out, meths, targets):
    hdr = "| Benchmark | Target | " + " | ".join(meths) + " |\n|---|---|" + "---|" * len(meths) + "\n"
    rows = []
    for label, rec in out.items():
        for t in targets:
            fin = [rec["need"][m][str(t)][0] for m in meths if rec["need"][m][str(t)][0] == rec["need"][m][str(t)][0]]
            best = min(fin) if fin else None
            rows.append(f"| {label if t == targets[0] else ''} | τ ≥ {t} | " + " | ".join(cell(rec, m, t, best) for m in meths) + " |")
    return hdr + "\n".join(rows) + "\n"


def markdown(out):
    s = "# Table 4 (tasks to a target ranking) with every method ranked by its own predicted full-benchmark pass rate\n\n"
    s += ("Tasks per test agent at which the mean Kendall τ over 30 splits first reaches the target (linear interpolation "
          "between budgets). ± = half width of the 95% split-bootstrap interval (2000 resamples); [lo, n.r.] = upper end not "
          "reached; n.r. = mean curve never reaches the target up to the whole bank; ≤ = reached at the method's smallest "
          "grid budget; bold = fewest; † = TITRATE needs significantly fewer (paired bootstrap, lower bound of baseline − "
          "TITRATE > 0); ‡ = the baseline needs significantly fewer. (orig) = ranking output of the released scripts "
          "(paper's tab:ttt); (score) = ranked by the method's own predicted full-bank pass rate (observed outcomes on run "
          "tasks + own IRT probabilities on the rest; Fluid: its 2PL at its MAP ability; ATLAS: its official p-IRT, 3PL at its "
          "EAP ability). (score) curves are evaluated at every K = 1..N.\n\n")
    s += table(out, MAIN, TG)
    s += "\n## Sensitivity: same ranking outputs on the dense grid / on the same CAT realization\n\n"
    s += table(out, ["Fluid (orig)", "Fluid (orig, dense)", "ATLAS (orig)", "ATLAS (orig, same run)", "Ours"], TG)
    s += "\n## Mean Kendall τ at the whole benchmark (K = N), mean over splits [95% split-bootstrap CI]\n\n"
    cols = ["Fluid (orig)", "Fluid (score)", "ATLAS (orig)", "ATLAS (orig, same run)", "ATLAS (score)", "Ours"]
    s += "| Benchmark | N | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols) + "\n"
    for label, rec in out.items():
        s += f"| {label} | {rec['N']} | " + " | ".join(
            "{:.3f} [{:.3f}, {:.3f}]".format(*rec["full_bank_tau"][m][:3]) for m in cols) + " |\n"
    s += "\nPaired differences at the whole benchmark (mean over splits [95% CI], n splits):\n\n"
    for label, rec in out.items():
        s += f"- {label}: " + "; ".join(f"{k} = {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] (n={v[3]})" for k, v in rec["full_bank_diff"].items()) + "\n"
    return s


if __name__ == "__main__":
    main()
