"""Judge M2 against its pre-registered criteria (read-only over results/mirt2d/):
2D vs the 1D control in the same script — MAE significantly better in >= 2 of 8 cells and worse in none, τ worse in none
(paired bootstrap over the 30 splits).  Also prints the paper's 1D pipeline (score_pred_v12) for reference.

Usage: python -m budgetcert.prediction.mirt2d_eval
"""
import json
import numpy as np
from scipy.stats import kendalltau, spearmanr
from budgetcert.paths import RESULTS

TAGS = [("indep_verified", "Verified"), ("indep_lite", "Lite"), ("halcorebench_hard", "CORE"), ("haltaubench_airline", "τ-bench")]
rng = np.random.default_rng(0)


def tau(t, p, J=12):
    return float(np.mean([kendalltau(t, p + rng.normal(0, 1e-9, len(p)))[0] for _ in range(J)])) if np.std(p) else np.nan


def ci(d):
    g = np.random.default_rng(1); bs = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    better = worse = tau_worse = 0; cells = 0
    for tag, lab in TAGS:
        f = RESULTS / f"mirt2d/{tag}.json"
        if not f.exists():
            print(lab, "missing"); continue
        d = json.loads(f.read_text()); v12 = json.loads((RESULTS / f"score_pred_v12/{tag}.json").read_text())
        for K in d["Ks"]:
            m = {arm: np.array([np.mean(np.abs(np.array(r["K"][str(K)][arm]) - np.array(r["truth"]))) for r in d["rows"]]) for arm in ("2d", "1d")}
            t = {arm: np.array([tau(np.array(r["truth"]), np.array(r["K"][str(K)][arm])) for r in d["rows"]]) for arm in ("2d", "1d")}
            m12 = np.mean([np.mean(np.abs(np.array(r["K"][str(K)]["mix"]) - np.array(r["truth"]))) for r in v12["rows"]])
            lo, hi = ci(m["2d"] - m["1d"]); tlo, thi = ci(t["2d"] - t["1d"])
            cells += 1; better += hi < 0; worse += lo > 0; tau_worse += thi < 0
            a2 = np.mean([r["a2_absmean"] for r in d["rows"]])
            print(f"{lab:8s} K={K:3d}: MAE 2d {100*m['2d'].mean():.2f} / 1d control {100*m['1d'].mean():.2f} / paper 1d {100*m12:.2f}  "
                  f"Δ(2d−1d) {100*(m['2d']-m['1d']).mean():+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]   τ 2d {t['2d'].mean():.3f} / 1d {t['1d'].mean():.3f} "
                  f"Δ {(t['2d']-t['1d']).mean():+.3f} [{tlo:+.3f}, {thi:+.3f}]   mean |a2| {a2:.2f}")
    print(f"\ncells {cells}: MAE significantly better {better}, worse {worse}; τ significantly worse {tau_worse}")
    print("criterion:", "PASS" if (better >= 2 and worse == 0 and tau_worse == 0) else "FAIL")


if __name__ == "__main__":
    main()
