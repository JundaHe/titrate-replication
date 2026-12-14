"""Fluid's own predicted full-bank pass rate at EVERY budget K = 1..N.

fluid_official.py stores est.score only on its sparse grid (..., 250, 300, 400, 500 on Verified).  This script
re-derives the identical Fluid paths and densifies the grid; nothing is refitted:
  * item parameters: the cached official py-irt 2PL fit, data/external/fluid-benchmarking/irt/params/<tag>_rXX.csv
    (read exactly as fluid_official.fit_official reads it; this script never calls the fitter);
  * start ability: mean of evaluation.full_ability over the calibration agents (as in fluid_official.py);
  * path: official evaluation.fluid_benchmarking(responses, irt, start, N, "map") (deterministic MFI + MAP);
  * score_K = (sum of observed outcomes on the first K administered tasks + sum of the 2PL probability at the
    step-K MAP ability on the other N-K tasks) / N  -- the same formula as fluid_official.py's est.score.
Self-check: ability and score at the stored grid must equal results/fluid_official_<tag>.json bit for bit.
Output: results/rebuttal/ttt_unified/fluid_dense/<tag>_rXX.npz (truth, ability[n_test, N], score[n_test, N]).
Usage: python -m budgetcert.rebuttal.fluid_dense <tag> <rep_from> <rep_to>
"""
import sys, json
import numpy as np
import pandas as pd
from budgetcert.paths import RESULTS, EXTERNAL
from budgetcert.core.compare_all import load
from budgetcert.core.splits import get_split

FB = EXTERNAL / "fluid-benchmarking"
sys.path.insert(0, str(FB))
from fluid_benchmarking import evaluation  # official code

OUT = RESULTS / "rebuttal/ttt_unified/fluid_dense"


def irt_params(tag, rep, N):
    df = pd.read_csv(FB / f"irt/params/{tag.replace(':', '')}_r{rep:02d}.csv", index_col=0)
    irt = np.zeros((N, 2)); irt[:, 0] = 1.0
    for iid, (a, b) in zip(df.index, df[["a", "b"]].to_numpy()):
        irt[int(str(iid).split("_")[1])] = (a, b)
    return irt


def run(tag, rep, ref):
    Y, full = load(tag); n, N = Y.shape
    trn, tst = get_split(tag, n, rep)
    irt = irt_params(tag, rep, N)
    start = float(np.mean([evaluation.full_ability(Y[i], irt, "map") for i in trn]))
    AB = np.zeros((len(tst), N)); SC = np.zeros((len(tst), N))
    for j, i in enumerate(tst):
        ab, items = evaluation.fluid_benchmarking(Y[i], irt, start, N, "map")
        ab = np.array(ab); items = np.array(items).astype(int)
        AB[j] = ab
        for K in range(1, N + 1):
            run_ = items[:K]; rest = np.setdiff1d(np.arange(N), run_)
            pr = 1 / (1 + np.exp(-irt[rest, 0] * (ab[K - 1] - irt[rest, 1])))
            SC[j, K - 1] = float((Y[i][run_].sum() + pr.sum()) / N)
    # bitwise self-check against the stored sparse grid
    E = ref["est"]
    assert E["truth"][rep] == [float(x) for x in full[tst]]
    bad = 0
    for k in E["score"]:
        K = int(k)
        bad += int(E["score"][k][rep] != [float(x) for x in SC[:, K - 1]])
        bad += int(E["ability"][k][rep] != [float(x) for x in AB[:, K - 1]])
    np.savez_compressed(OUT / f"{tag.replace(':', '')}_r{rep:02d}.npz", truth=full[tst], tst=np.array(tst),
                        ability=AB, score=SC)
    return bad


if __name__ == "__main__":
    tag, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ref = json.loads((RESULTS / f"fluid_official_{tag.replace(':', '')}.json").read_text())
    for rep in range(a, b):
        bad = run(tag, rep, ref)
        print(f"{tag} rep {rep}: mismatches vs stored est = {bad}", flush=True)
