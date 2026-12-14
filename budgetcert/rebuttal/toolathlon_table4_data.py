"""Response matrix for Toolathlon in the fixed-budget table, without editing core/compare_all.py.

Rule for repeated-attempt benchmarks (the `tb2` branch of core/compare_all.load): every method sees the MAJORITY outcome
of each agent-task pair (successes / trials > 0.5); the reference score is the mean pass rate over all attempts.
core/compare_all.load has no `indep_toolathlon` branch (it would read matrix.csv, which holds pass-rate fractions), so
`install()` puts a loader with that branch in front of it; every other tag still goes to the original function.
`self_check()` asserts that the same rule applied to the Terminal-Bench 2.0 arrays is identical to compare_all.load("tb2")
and that the Toolathlon arrays equal those of certificate/cert_eval.load (which TITRATE's score_pred_v12 uses).
"""
import numpy as np
from budgetcert.paths import DATA
import budgetcert.core.compare_all as CA

TAG = "indep_toolathlon"
_ORIG = CA.load


def majority(dirname):
    D = DATA / dirname
    P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
    return (P > 0.5).astype(float), P.mean(1)


def load(tag):
    if tag.split("@")[0] == TAG:
        return majority(TAG)
    return _ORIG(tag)


def install(*modules):
    """Route compare_all.load (and the copies already imported by the given modules) through `load`."""
    CA.load = load
    for m in modules:
        m.load = load


def self_check():
    Y, f = majority("indep_tbench2"); Y0, f0 = _ORIG("tb2")
    assert np.array_equal(Y, Y0) and np.array_equal(f, f0), "majority rule differs from compare_all.load('tb2')"
    from budgetcert.certificate.cert_eval import load as ce_load
    Y, f = load(TAG); Y1, f1 = ce_load(TAG)
    assert np.array_equal(Y, Y1) and np.array_equal(f, f1), "Toolathlon arrays differ from cert_eval.load"
    assert set(np.unique(Y)) <= {0.0, 1.0}
    return Y.shape
