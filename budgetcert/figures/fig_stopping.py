"""Paper figure: what the stopping rule sees on SWE-bench Lite.

Four curves against the number of administered tasks, averaged over the new agents of 30 splits:
  the model's own predicted error u(K) = sqrt(2/pi) SD_post(s_hat)/N,
  the calibrated criterion c_{1-alpha}(u) u, with the factor learned by replay on the calibration agents,
  the realized error |s_hat(K) - s_i| against the agent's known full-bank score.
The gap between the first and the third is the optimism the calibration corrects; the rule stops where the middle
curve crosses the tolerance. Mirrors budgetcert.certificate.stop_rule (CAL=cond) exactly; nothing is refitted.

Usage: BUDGETCERT_PAPER_DIR=<paper> python -m budgetcert.figures.fig_stopping [tag]
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from budgetcert.paths import RESULTS, PAPER_DIR
from budgetcert.certificate.stop_rule import curves_signed, ALPHA, K0
from budgetcert.certificate.cert_eval import load
from budgetcert.core.splits import get_split, n_reps
from budgetcert.core.fit_auto import pick_lambda, AUTO
from budgetcert.core.method_v10 import fit_2pl_lam

TAG = sys.argv[1] if len(sys.argv) > 1 else "indep_lite"
EPS = 0.04
KMAX_CAP = 150


CACHE = RESULTS / "fig_stopping.json"


def curves():
    """Replay the procedure and return the four curves; reuse the cached run unless FIG_RECOMPUTE is set."""
    import os
    if CACHE.exists() and not os.environ.get("FIG_RECOMPUTE"):
        d = json.loads(CACHE.read_text())
        if d.get("tag") == TAG:
            return (np.array(d["pred"]), np.array(d["calibrated"]), np.array(d["realized"]),
                    np.array(d["realized_p95"]), d["k_stop"])
    return replay()


def replay():
    Y, full = load(TAG)
    n, N = Y.shape
    KMAX = min(N, KMAX_CAP)
    pred_all, adj_all, err_all = [], [], []
    for rep in range(n_reps(TAG)):
        trn, tst = get_split(TAG, n, rep)
        lam = pick_lambda(Y, trn, rep) if AUTO else 10.0
        a, b, th = fit_2pl_lam(Y[trn], lam)
        mu, sd = float(th.mean()), float(th.std())
        pairs_s, pairs_e = [], []
        for j in range(10):                                     # the same inner replay as stop_rule.py
            q = np.random.default_rng(9500 + 100 * rep + j).permutation(len(trn))
            nB = max(4, len(trn) // 4)
            A, B = trn[q[nB:]], trn[q[:nB]]
            if len(A) < 8:
                continue
            aA, bA, thA = fit_2pl_lam(Y[A], lam)
            pB, sB = curves_signed(Y, full, B, aA, bA, float(thA.mean()), float(thA.std()), KMAX)
            pairs_s.append(pB[:, K0 - 1:].ravel()); pairs_e.append(np.abs(sB[:, K0 - 1:]).ravel())
        ss, ee = np.concatenate(pairs_s), np.concatenate(pairs_e)
        edges = np.quantile(ss, np.linspace(0, 1, 11)); edges[0] -= 1e-12; edges[-1] += 1e-12
        idx = np.clip(np.digitize(ss, edges) - 1, 0, 9)
        ratio = np.array([np.quantile(ee[idx == c] / np.maximum(ss[idx == c], 1e-12), 1 - ALPHA)
                          if (idx == c).sum() >= 20 else np.nan for c in range(10)])
        m = np.isnan(ratio)
        if m.any():
            ratio[m] = np.quantile(ee / np.maximum(ss, 1e-12), 1 - ALPHA)
        pN, sN = curves_signed(Y, full, tst, a, b, mu, sd, KMAX)
        c = np.clip(np.digitize(pN, edges) - 1, 0, 9)
        pred_all.append(pN); adj_all.append(pN * ratio[c]); err_all.append(np.abs(sN))
        print(f"{TAG} rep {rep} done", flush=True)
    P = np.concatenate(pred_all) * 100                           # percentage points
    Aadj = np.concatenate(adj_all) * 100
    E = np.concatenate(err_all) * 100
    ks = np.arange(1, P.shape[1] + 1)
    summ = json.loads((RESULTS / "stopping_table_summary.json").read_text()).get(f"{TAG}|0.04", {})
    kstop = summ.get("k", float("nan"))

    E95 = np.percentile(E, 95, axis=0)
    json.dump({"tag": TAG, "k_stop": kstop, "pred": P.mean(0).tolist(), "calibrated": Aadj.mean(0).tolist(),
               "realized": E.mean(0).tolist(), "realized_p95": E95.tolist()}, open(CACHE, "w"))
    return P.mean(0), Aadj.mean(0), E.mean(0), E95, kstop


def main():
    P, Aadj, E, E95, kstop = curves()
    ks = np.arange(1, len(P) + 1)
    KMAX = len(P)
    fig, ax = plt.subplots(figsize=(3.35, 2.85))
    ax.plot(ks, E, color="#1f6b78", lw=2.0, label="realized, mean")
    ax.plot(ks, E95, color="#1f6b78", lw=1.6, ls="--", label="realized, 95th pct.")
    ax.plot(ks, P, color="#a24f36", lw=1.6, ls=":", label="predicted $u_i(K)$")
    ax.plot(ks, Aadj, color="#a24f36", lw=2.2, label="calibrated $c_{1-\\alpha}(u)\\,u_i$")
    ax.fill_between(ks, E95, Aadj, where=(Aadj >= E95), color="#a24f36", alpha=.09, lw=0)
    ax.axhline(EPS * 100, color="k", lw=0.9, ls=":")
    ax.text(KMAX - 1, EPS * 100 + .15, "$\\varepsilon=4$ points", ha="right", va="bottom", fontsize=6.5)
    ax.set_xlabel("tasks administered, $K$", fontsize=8)
    ax.set_ylabel("score error (points)", fontsize=8)
    ax.set_xlim(K0, KMAX); ax.set_ylim(0, float(np.nanmax(Aadj[K0 - 1:])) * 1.06)
    if kstop == kstop:
        ax.axvline(kstop, color="#2e6b45", lw=1.1)
        ax.annotate(f"stops at {kstop:.0f} tasks", xy=(kstop, EPS * 100),
                    xytext=(kstop + 6, EPS * 100 + 2.2), fontsize=6.5, color="#2e6b45",
                    arrowprops=dict(arrowstyle="-", color="#2e6b45", lw=.8))
    ax.legend(frameon=False, fontsize=6, loc="upper right", handlelength=1.4, labelspacing=.25, borderpad=.1)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = PAPER_DIR / "figs/F4_stopping.pdf"; out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
