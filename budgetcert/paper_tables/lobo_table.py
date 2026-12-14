"""tables/lobo.tex: leave-one-benchmark-out selection of the components.

The component study (attrib_<tag>.json, make_tables.py attrib) swaps one part of our procedure for a baseline's on the
same splits: 'map' replaces the ability estimator, 'randomesque' the selection rule, 'fluid_items' / 'atlas_items' the
fitted item parameters.  One may worry that the configuration we report was chosen on the benchmarks it is
evaluated on.  This table holds each benchmark out, selects the configuration by mean Kendall tau over the other four,
and reports what that selection delivers on the held-out one, next to what we report there.  The decisive choice, the
item parameters, is the same under every hold-out; the two components that do not matter are interchangeable.

Usage: BUDGETCERT_PAPER_DIR=<paper> python -m budgetcert.paper_tables.lobo_table
"""
import json
import numpy as np
from budgetcert.paths import RESULTS, PAPER_DIR

BANKS = [("indep_verified", "Verified"), ("indep_lite", "Lite"), ("halcorebench_hard", "CORE"),
         ("haltaubench_airline", r"$\tau$-bench"), ("tb2", "TB 2.0")]
NAME = {"ours": r"\method", "map": "MAP ability", "randomesque": "randomesque selection",
        "fluid_items": r"\fluid\ items", "atlas_items": r"\atlas\ items", "fluid_items_map": r"\fluid\ items + MAP"}
rng = np.random.default_rng(0)


def paired_ci(a, b, B=4000):
    """Paired over splits; where a baseline's released code failed on some splits (ATLAS on tau-bench airline) the
    lists differ in length and the per-split pairing is lost, so the difference of means is bootstrapped unpaired."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == len(b):
        d = a - b
        bs = [rng.choice(d, len(d)).mean() for _ in range(B)]
        return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)]
    return a.mean() - b.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    D = {t: json.loads((RESULTS / f"attrib_{t}.json").read_text()) for t, _ in BANKS}
    Ks = {t: sorted(D[t]["ours"], key=int) for t, _ in BANKS}
    cfgs = list(D[BANKS[0][0]].keys())
    mean = {(t, c, K): float(np.mean(v)) for t, _ in BANKS for c in cfgs for K, v in D[t][c].items()}
    rows, summ = [], {}
    for li, frac in ((0, "10\\%"), (1, "20\\%")):
        for held, lab in BANKS:
            others = [t for t, _ in BANKS if t != held]
            score = {c: np.mean([mean[(t, c, Ks[t][li])] for t in others]) for c in cfgs}
            pick = max(score, key=score.get)
            K = Ks[held][li]
            tau_pick, tau_ours = mean[(held, pick, K)], mean[(held, "ours", K)]
            # items: is the shrunk fit selected against both baseline fits on the other four banks?
            items_ok = all(score["ours"] > score[c] for c in ("fluid_items", "atlas_items"))
            gap_f = paired_ci(D[held]["ours"][K], D[held]["fluid_items"][K])
            gap_a = paired_ci(D[held]["ours"][K], D[held]["atlas_items"][K])
            d_pick = paired_ci(D[held]["ours"][K], D[held][pick][K]) if pick != "ours" else (0.0, 0.0, 0.0)
            rows.append(f"{lab} ({K}) & {NAME[pick]} & {tau_pick:.3f} & {tau_ours:.3f} & "
                        f"{d_pick[0]:+.3f} [{d_pick[1]:+.3f}, {d_pick[2]:+.3f}] & "
                        f"{gap_f[0]:+.3f} [{gap_f[1]:+.3f}, {gap_f[2]:+.3f}] & "
                        f"{gap_a[0]:+.3f} [{gap_a[1]:+.3f}, {gap_a[2]:+.3f}] & " + ("yes" if items_ok else "no") + r" \\")
            summ[f"{held}|{frac}"] = dict(pick=pick, tau_pick=tau_pick, tau_ours=tau_ours, items_selected=items_ok,
                                          gap_fluid=gap_f[0], gap_atlas=gap_a[0])
            print(f"{frac} hold out {lab:10s} pick={pick:15s} tau {tau_pick:.3f} ours {tau_ours:.3f} "
                  f"ours-fluid_items {gap_f[0]:+.3f} ours-atlas_items {gap_a[0]:+.3f} items selected: {items_ok}")
        rows.append(r"\midrule")
    rows.pop()
    tex = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccccccc}
\toprule
& & \multicolumn{2}{c}{Kendall $\tau$ on held-out benchmark} & & \multicolumn{2}{c}{\method\ $-$ baseline items} & Items \\
\cmidrule(lr){3-4}\cmidrule(lr){6-7}
Held-out benchmark (tasks) & Selected by other four & selected & \method & \method\ $-$ selected & \fluid & \atlas & selected \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Leave-one-benchmark-out selection of the components.} For each held-out bank the configuration with the highest mean Kendall $\tau$ over the other four is chosen and evaluated on the held-out one, beside what we report there; the first block is a tenth of the bank, the second a fifth. Differences are paired over 30 splits with 95\% bootstrap intervals.}
\label{tab:lobo}
\end{table}
"""
    (PAPER_DIR / "tables" / "lobo.tex").write_text(tex)
    (RESULTS / "lobo_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
