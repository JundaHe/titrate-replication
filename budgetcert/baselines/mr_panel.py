"""Mid-range panel: the intermediate-pass-rate filter of Ndzomga (2026, arXiv:2603.23749) as a fixed-budget baseline.

The filter keeps tasks whose historical pass rate is intermediate (30-70%) and scores a new agent by its raw pass rate
on them. To compare at the budgets of the paper we take the K tasks whose calibration pass rate is closest to one
half (ties broken at random), shared by every new agent of the split, and report two scores: the raw pass rate on the
panel (the filter's own estimator) and the panel rate equated to the full bank by the linear regression of the
classical panel (ctt_baseline.py). Same splits, budgets and output format as ctt_baseline.py.
Usage: python -m budgetcert.baselines.mr_panel <tag>; output results/mr/<tag>.json
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from budgetcert.core.compare_all import load
from budgetcert.certificate.cert_eval import tau_tb
from budgetcert.core.splits import get_split, n_reps


def panel(Yt, K, rng):
    r = Yt.mean(0)
    key = np.abs(r - 0.5) + 1e-6 * rng.random(len(r))
    return np.sort(np.argsort(key)[:K])


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    Ks = sorted({max(2, int(round(f * N))) for f in (0.10, 0.20)})
    rows = []
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        rng = np.random.default_rng(555 + rep)
        rec = {"rep": rep, "K": {}}
        for K in Ks:
            pk = panel(Y[trn], K, rng)
            x_tr = Y[trn][:, pk].mean(1); y_tr = full[trn]
            w = np.linalg.lstsq(np.c_[x_tr, np.ones(len(trn))], y_tr, rcond=None)[0]
            x_te = Y[tst][:, pk].mean(1)
            est = np.clip(w[0] * x_te + w[1], 0, 1)
            rec["K"][str(K)] = dict(est=[float(v) for v in est], raw=[float(v) for v in x_te],
                                    truth=[float(v) for v in full[tst]],
                                    mae=float(np.mean(np.abs(est - full[tst]))), mae_raw=float(np.mean(np.abs(x_te - full[tst]))),
                                    tau=tau_tb(full[tst], x_te, rng), panel_rate_range=[float(Y[trn][:, pk].mean(0).min()), float(Y[trn][:, pk].mean(0).max())])
        rows.append(rec)
        c = rec["K"][str(Ks[0])]
        print(f"mr {tag} rep {rep}: K={Ks[0]} MAE equated {c['mae']*100:.2f} raw {c['mae_raw']*100:.2f} τ {c['tau']:.3f}", flush=True)
    d = RESULTS / "mr"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag.replace(':', '')}.json").write_text(json.dumps({"Ks": Ks, "rows": rows}))


if __name__ == "__main__":
    main(sys.argv[1])
