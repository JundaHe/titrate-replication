"""Fluid's dense path on Toolathlon (rebuttal/fluid_dense.py, unchanged) with the response matrix the official Fluid
adapter uses for repeated-attempt benchmarks: majority label per task, reference score = mean over attempts
(the rule of baselines/fluid_official.load).  core/compare_all.load has no Toolathlon branch, so the loader is swapped here
instead of editing that file.
Usage: python -m budgetcert.rebuttal.toolathlon_fluid_dense <rep_from> <rep_to>
"""
import sys, json
from budgetcert.paths import RESULTS
import numpy as np
from budgetcert.paths import DATA
from budgetcert.rebuttal import fluid_dense

TAG = "indep_toolathlon"


def load(tag):
    """Same rule as baselines/fluid_official.load for repeated-attempt benchmarks (that module cannot be imported
    as a library because it reads sys.argv at import time)."""
    assert tag == TAG
    P = np.load(DATA / tag / "successes.npy").astype(float) / np.load(DATA / tag / "trials.npy").astype(float)
    return (P > 0.5).astype(float), P.mean(1)


fluid_dense.load = load

if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    ref = json.loads((RESULTS / f"fluid_official_{TAG}.json").read_text())
    for rep in range(a, b):
        bad = fluid_dense.run(TAG, rep, ref)
        print(f"{TAG} rep {rep}: mismatches vs stored est = {bad}", flush=True)
