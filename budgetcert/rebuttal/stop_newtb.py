"""per-agent stopping rule on the Terminal-Bench 2.1 / 3.0 / 4.0 banks.

These three releases record a dollar cost for every run of every agent (trials_long.csv, cost_usd), across six
scaffolds each, but the paper never ran the per-agent stopping rule on them. This wrapper runs the unchanged
budgetcert.certificate.stop_rule (CAL=cond, PER_AGENT=1, same 30 random 75/25 splits, same lambda selection) and only
redirects its output to results/rebuttal/cost_general/stop_cond[_innerM]_agents/<tag>.json, so nothing under
results/ is overwritten.  indep_tbench2_1 is binarised by majority over its repeated trials (successes / trials > 0.5),
exactly as stop_rule's load() already does for indep_tbench3 / indep_tbench4 and as cost_eval.load_ver does.

Usage: CAL=cond PER_AGENT=1 [MIN_INNER=5] python -m budgetcert.rebuttal.stop_newtb <indep_tbench2_1|indep_tbench3|indep_tbench4>
TB 3.0 has 12 agents, so a split's 9 calibration agents leave 5 for the inner fit; it needs MIN_INNER=5 (as the
SWE-bench Pro probe did), otherwise the conditional calibration is silently skipped.
"""
import os
import sys
import numpy as np

os.environ.setdefault("CAL", "cond")
os.environ.setdefault("PER_AGENT", "1")
from budgetcert.paths import RESULTS, DATA                      # noqa: E402
from budgetcert.certificate import stop_rule as SR              # noqa: E402

OUT = RESULTS / "rebuttal" / "cost_general"


def load(tag):
    tag = tag.split("@")[0]
    D = DATA / tag
    P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
    return (P > 0.5).astype(float), P.mean(1)


if __name__ == "__main__":
    tag = sys.argv[1]
    assert tag in ("indep_tbench2_1", "indep_tbench3", "indep_tbench4"), tag
    assert SR.CAL == "cond" and SR.PER_AGENT
    OUT.mkdir(parents=True, exist_ok=True)
    SR.load = load
    SR.RESULTS = OUT
    SR.main(tag)
