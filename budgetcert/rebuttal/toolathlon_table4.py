"""Toolathlon column of the fixed-budget table (seven rows at 10% and 20% of the tasks) and the Terminal-Bench 2.0 check.

Per-split predictions, MAE, Kendall tau and the significance marks all come from paper_tables/main_table.py
(`preds`, `metrics`, `sig`), unchanged.  The only thing supplied here is where two inputs live:
  * PTA-IRT for Toolathlon is not in the tracked results/score_baselines.json; `preds` reads the same schema from
    results/rebuttal/toolathlon_table4/score_baselines.json (toolathlon_table4_pta.py collect);
  * for the check, the re-run TB2 outputs sit under results/rebuttal/toolathlon_table4/tb2_check/.
Both are done with an overlay on main_table.RESULTS: a path is taken from the overlay directory when it exists there
and from results/ otherwise.  Nothing is written outside results/rebuttal/toolathlon_table4/.

Usage: python -m budgetcert.rebuttal.toolathlon_table4
"""
import json, os
from pathlib import Path
# main_table creates <paper dir>/tables on import: keep that inside this repository's work directory
os.environ["BUDGETCERT_PAPER_DIR"] = str(Path(__file__).resolve().parents[2] / "work/toolathlon_table4/paper_stub")
import numpy as np
from budgetcert.paths import RESULTS
from budgetcert.core.splits import get_split
from budgetcert.rebuttal import toolathlon_table4_data as TD
import budgetcert.paper_tables.main_table as MT

OUT = RESULTS / "rebuttal/toolathlon_table4"
ROWS = [("tiny", "tinyBenchmarks"), ("ctt", "CTT subset"), ("mr", "Mid-range static subset"), ("pta", "PTA-IRT"),
        ("fluid", "Fluid"), ("atlas", "ATLAS"), ("ours", "TITRATE")]
assert [m for m, _ in ROWS] == [m for m, _ in MT.METHODS]
MARK = {r"$^{\dagger}$": "†", r"$^{\ast}$": "*", "": ""}
TB2_PAPER = {"tiny": 5.33, "ctt": 4.58, "mr": 5.50, "pta": 4.55, "fluid": 3.05, "atlas": 3.04, "ours": 3.01}   # MAE, K = 18


class Overlay:
    def __init__(self, over, base):
        self.over, self.base = over, base

    def __truediv__(self, s):
        return self.over / s if (self.over / s).exists() else self.base / s


def table(tag, Ks, over=None):
    """{K: {method: {n, n_tau, mae, tau, sig_mae, sig_tau, bold_mae, bold_tau, source}}} in the generator's order."""
    MT.RESULTS = Overlay(over, RESULTS) if over is not None else RESULTS
    MT.TAG_FULL.setdefault(tag, tag)
    MT.rng = np.random.default_rng(0)                    # the generator's tie-breaking stream, from its start
    out = {}
    Y, full = TD.load(tag)
    for K in Ks:
        P = {m: MT.preds(m, tag, K) for m, _ in ROWS}
        for m, pp in P.items():          # every method is scored against the same reference on the same test agents
            for rep, (p, t) in pp.items():
                ref = full[get_split(tag, len(Y), rep)[1]]
                assert p.shape == ref.shape and np.isfinite(p).all() and np.allclose(t, ref, atol=1e-12, rtol=0), (m, rep, K)
        M = {m: {rep: MT.metrics(pt) for rep, pt in sorted(P[m].items())} for m, _ in ROWS}
        cell = {}
        for m, _ in ROWS:
            R = M[m]
            cell[m] = {"n": len(R), "n_tau": int(sum(np.isfinite(x["tau"]) for x in R.values())),
                       "mae": float(np.nanmean([x["mae"] for x in R.values()])) if R else None,
                       "tau": float(np.nanmean([x["tau"] for x in R.values()])) if R else None,
                       "sig_mae": MARK[MT.sig(M["ours"], R, "mae")] if R and m != "ours" else "",
                       "sig_tau": MARK[MT.sig(M["ours"], R, "tau")] if R and m != "ours" else "",
                       "n_paired": len(set(R) & set(M["ours"])),
                       "per_split": {str(rep): {"mae": x["mae"], "tau": x["tau"]} for rep, x in sorted(R.items())}}
        for key, pick in (("mae", min), ("tau", max)):
            ok = [c[key] for c in cell.values() if c["n"] >= MT.MIN_SPLITS]
            best = pick(ok) if ok else None
            for c in cell.values():
                c[f"bold_{key}"] = bool(best is not None and c["n"] >= MT.MIN_SPLITS and abs(c[key] - best) < 1e-12)
        out[K] = cell
    MT.RESULTS = RESULTS
    return out


def tie_noise(tag, Ks, over, seeds=range(1, 21)):
    """Spread of the mean tau over the generator's random tie-breaking (its rng is seeded once for the whole table, so
    the third decimal of a method whose predictions tie depends on where the column sits)."""
    MT.RESULTS = Overlay(over, RESULTS)
    P = {(m, K): MT.preds(m, tag, K) for m, _ in ROWS for K in Ks}
    MT.RESULTS = RESULTS
    out = {}
    for (m, K), pp in P.items():
        v = []
        for s in seeds:
            MT.rng = np.random.default_rng(s)
            v.append(float(np.nanmean([MT.tau(t, p) for p, t in pp.values()])))
        ties = int(sum(len(np.unique(p)) < len(p) for p, _ in pp.values()))
        out[(m, K)] = (min(v), max(v), ties)
    return out


def fmt(c, key):
    if c["n"] == 0:
        return "--"
    s = f"{c[key]:.2f}" if key == "mae" else f"{c[key]:.3f}"
    if c[f"bold_{key}"]:
        s = f"**{s}**"
    return s + c[f"sig_{key}"]


def main():
    tag, Ks = "indep_toolathlon", (22, 11)
    T = table(tag, Ks, OUT)
    noise = tie_noise(tag, Ks, OUT)
    L = ["# Toolathlon: fixed-budget table (22 agents, 108 tasks, 3 attempts per task)", "",
         "Every method sees the majority outcome of each agent-task pair; the reference score is the mean pass rate over",
         "the three attempts (same rule as Terminal-Bench 2.0). 30 random 75/25 agent splits (16 calibration agents,",
         "6 test agents). MAE in percentage points; tau: Kendall correlation among a split's 6 test agents (15 pairs),",
         "ties in the prediction broken at random as in paper_tables/main_table.py. Bold: best in the column among",
         f"methods with at least {MT.MIN_SPLITS} splits. † / *: significantly worse / better than TITRATE (paired bootstrap",
         "over splits, 95%, `main_table.sig`). `splits`: number of splits the method produced (splits with a defined tau).", ""]
    for K in Ks:
        L += [f"## K = {K} tasks ({'20' if K == 22 else '10'}% of 108)", "",
              "| Method | MAE | tau | splits | tau range over tie-breaking seeds | splits with tied predictions |",
              "|---|---:|---:|---:|---:|---:|"]
        for m, lab in ROWS:
            c = T[K][m]; lo, hi, ties = noise[(m, K)]
            L.append(f"| {lab} | {fmt(c, 'mae')} | {fmt(c, 'tau')} | {c['n']} ({c['n_tau']}) | {lo:.3f}-{hi:.3f} | {ties} |")
        L.append("")
    # --- check: the same wrappers on Terminal-Bench 2.0, K = 18
    ref = table("tb2", (18,))[18]                       # stored outputs, as the paper table reads them
    new = table("tb2", (18,), OUT / "tb2_check")[18]    # outputs of the wrappers of this directory (where re-run)
    rerun = {m: (OUT / "tb2_check" / p).exists() for m, p in
             (("tiny", "tiny/tb2_e300.json"), ("ctt", "ctt/tb2.json"), ("mr", "mr/tb2.json"), ("pta", "score_baselines.json"))}
    L += ["## Check: Terminal-Bench 2.0 at K = 18", "",
          "`stored`: results/ as the paper table reads them. `re-run`: the wrappers used for Toolathlon, run on `tb2`",
          "(results/rebuttal/toolathlon_table4/tb2_check/). Fluid, ATLAS and TITRATE were not re-run (their Toolathlon",
          "outputs already existed); for them only the stored value is recomputed.", "",
          "| Method | paper MAE | stored MAE | stored tau | re-run MAE | re-run tau | re-run splits | max abs diff of per-split MAE |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, lab in ROWS:
        a, b = ref[m], new[m]
        if rerun.get(m):
            d = max(abs(a["per_split"][r]["mae"] - b["per_split"][r]["mae"]) for r in a["per_split"] if r in b["per_split"])
            L.append(f"| {lab} | {TB2_PAPER[m]:.2f} | {a['mae']:.2f} | {a['tau']:.3f} | {b['mae']:.2f} | {b['tau']:.3f} | {b['n']} | {d:.3f} |")
        else:
            L.append(f"| {lab} | {TB2_PAPER[m]:.2f} | {a['mae']:.2f} | {a['tau']:.3f} | not re-run | | | |")
    L += ["", "## Notes", "",
          "- Each split has 6 test agents, so a split's tau is computed on 15 pairs; with tied predictions the generator breaks",
          "  ties at random from one stream seeded once per table, so the third decimal of tau depends on the position of the",
          "  column in the table (range over 20 other seeds shown above). Differences in tau smaller than about 0.02 between",
          "  rows are inside this noise or not significant; only the marked cells are significant.",
          "- PTA-IRT's official code is not bit-deterministic on CPU: on Terminal-Bench 2.0 the re-run reproduces the stored",
          "  mean MAE to two decimals but individual predictions move by up to 0.5 points.",
          "- tinyBenchmarks (epochs = 300, the setting the table uses) trained on all 30 Toolathlon splits; its dimension",
          "  selection uses 4 validation agents out of the 16 calibration agents.", ""]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    (OUT / "summary.json").write_text(json.dumps(
        {"indep_toolathlon": {str(K): T[K] for K in Ks}, "tb2_stored": {"18": ref}, "tb2_rerun": {"18": new},
         "tb2_rerun_methods": rerun, "tie_noise": {f"{m}|{K}": v for (m, K), v in noise.items()}}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
