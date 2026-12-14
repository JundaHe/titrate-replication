"""ATLAS's own p-IRT predicted full-bank pass rate at EVERY budget K = 1..N.

Reads only cached ATLAS outputs (no R, no refit):
  work/atlas_work/<tag>_rXX/ours/irt_item_parameters_combined.csv   official 01/02 3PL item parameters
  work/atlas_work/<tag>_rXX/ours/atlas_ours_random/selected_items_0/<agent>_items.csv
        official 03 (catR, se_theta_stop=0) full administration path: item_id, score, theta (EAP after each item), se
and re-implements official scripts/04_pirt_accuracy.r line for line in Python:
  theta_K   = theta on row K of the path (= last row of head(K), as 04 reads it after atlas_pirt.py truncates)
  pirt_K    = [sum(score on the first K rows) + sum_{bank items not in them} 3PL(theta_K; a=a1, b=-d/a1, c=g)] / |bank|
              (3PL returns c when a is NA or <= 0, as in 04)
  full-bank = (|bank| * pirt_K + #tasks every calibration agent passed) / N   (the conversion atlas_pirt.py uses; the
              official cleaning drops tasks constant on the calibration agents, all-fail ones contribute 0)
Agents skipped by official 03 (all-pass / all-fail test agents) get their true pass rate, as in atlas_pirt.py.
Self-check: pirt at the stored K's must match pirt_dense.json and pirt.json; theta must match done.json.
Output: results/rebuttal/ttt_unified/atlas_dense/<tag>_rXX.npz (truth, pred[n_test, N], theta[n_test, N], has_path).
Usage: python -m budgetcert.rebuttal.atlas_dense <tag>
"""
import sys, json, ast
import numpy as np
import pandas as pd
from budgetcert.paths import RESULTS, WORK
from budgetcert.baselines.atlas_official import load
from budgetcert.core.splits import get_split, n_reps

OUT = RESULTS / "rebuttal/ttt_unified/atlas_dense"


def run(tag, rep):
    Y, full = load(tag); n, N = Y.shape
    trn, tst = get_split(tag, n, rep)
    W = WORK / f"atlas_work/{tag.replace(':', '')}_r{rep:02d}"
    if not (W / "done.json").exists():
        return None
    P = pd.read_csv(W / "ours/irt_item_parameters_combined.csv")
    ids = P["X"].astype(str).tolist()
    a = P["a1"].to_numpy(float); b = -P["d"].to_numpy(float) / a; c = P["g"].to_numpy(float)
    keep = Y[trn].min(0) != Y[trn].max(0); allpass = int((Y[trn].min(0) == 1).sum())
    assert keep.sum() == len(ids), (keep.sum(), len(ids))
    assert sorted(int(s[1:]) - 1 for s in ids) == sorted(np.where(keep)[0].tolist())
    pos = {s: j for j, s in enumerate(ids)}
    bad_a = ~np.isfinite(a) | ~np.isfinite(b) | ~np.isfinite(c) | (a <= 0)
    sel = W / "ours/atlas_ours_random/selected_items_0"
    pred = np.zeros((len(tst), N)); theta = np.full((len(tst), N), np.nan); has = np.zeros(len(tst), bool); plen = np.zeros(len(tst), int)
    for r, i in enumerate(tst):
        f = sel / f"a{i:03d}_items.csv"
        if not f.exists():
            pred[r] = full[i]; continue
        has[r] = True
        d = pd.read_csv(f)
        it = [pos[s] for s in d["item_id"].astype(str)]; sc = d["score"].to_numpy(float); th = d["theta"].to_numpy(float)
        L = len(it); plen[r] = L; seen = np.zeros(len(ids), bool); cum = 0.0
        for K in range(1, N + 1):
            k = min(K, L)
            if K <= L:
                seen[it[K - 1]] = True; cum += sc[K - 1]
            t = th[k - 1]
            p = np.where(bad_a, c, c + (1 - c) / (1 + np.exp(-a * (t - b))))
            acc = (cum + p[~seen].sum()) / len(ids)
            pred[r, K - 1] = (keep.sum() * acc + allpass) / N
            theta[r, K - 1] = t
    # self-checks against the cached official outputs
    dev = 0.0
    for fn in ("pirt_dense.json", "pirt.json"):
        if (W / fn).exists():
            ref = json.loads((W / fn).read_text()); Kd = ref["K"]
            Kd = ast.literal_eval(Kd) if isinstance(Kd, str) else Kd
            for k, v in Kd.items():
                K = min(int(k), N)
                dev = max(dev, float(np.max(np.abs(np.array(v["pred"]) - pred[:, K - 1]))))
    done = json.loads((W / "done.json").read_text())
    tdev = 0.0
    for r, i in enumerate(tst):
        if str(i) in done["paths"]:
            th0 = np.array(done["paths"][str(i)][0]); L = len(th0)
            tdev = max(tdev, float(np.max(np.abs(th0 - theta[r, :L]))))
    np.savez_compressed(OUT / f"{tag.replace(':', '')}_r{rep:02d}.npz", truth=full[tst], tst=np.array(tst), pred=pred,
                        theta=theta, has_path=has, path_len=plen)
    return dev, tdev


if __name__ == "__main__":
    tag = sys.argv[1]
    for rep in range(n_reps(tag)):
        res = run(tag, rep)
        print(f"{tag} rep {rep}: " + ("no ATLAS run cached" if res is None else
              f"max |pred - cached p-IRT| = {res[0]:.2e}, max |theta - done.json| = {res[1]:.2e}"), flush=True)
