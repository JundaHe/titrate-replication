"""Attach recorded task-mean dollar prices to the original Toolathlon rerun replay.

Cost is an offline estimate: count times mean reported cost for this agent-task.
Prices never enter the policy. Exclude incomplete task-cost vectors and all-zero
models; model fitting still uses the original complete response data and splits.
Run with BUDGETCERT_DATA pointing to the data directory:
python -m budgetcert.rebuttal.toolathlon_cost --workers 6
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path

os.environ["REPEAT_TAG"] = "indep_toolathlon"
os.environ["DYN_ARMS"] = "uniform+model,ours"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from budgetcert.paths import DATA, RESULTS

OUT = RESULTS / "rebuttal/toolathlon_cost"


def run(rep):
    from budgetcert.reruns import dyn_repeat as D

    cost = np.load(DATA / "indep_toolathlon/task_cost.npy")
    meta = json.loads((DATA / "indep_toolathlon/metadata.json").read_text())
    eligible = np.isfinite(cost).all(1) & (np.nansum(cost, axis=1) > 0)
    pm = np.random.default_rng(20000 + rep).permutation(D.n)
    tst = pm[int(.75 * D.n):]
    original = D.run_arm
    rows = []
    calls = 0

    def record(arm, rec, t, models, order, rng, gate=None):
        nonlocal calls
        i = int(tst[calls // len(D.ARMS)])
        calls += 1
        out, final_counts = original(arm, rec, t, models, order, rng, gate)
        truth = float(np.mean(D.S[i] / D.T[i]))
        for budget, (estimate, _, _, counts) in out.items():
            assert int(counts.sum()) == budget
            rows.append(dict(rep=rep, agent=i, name=meta["agents"][i],
                             eligible=bool(eligible[i]), arm=arm, runs=int(budget),
                             estimate=float(estimate), truth=truth,
                             error_pp=100 * abs(estimate-truth),
                             cost_usd=float(counts @ cost[i]) if eligible[i] else None,
                             full_cost_usd=float(D.T[i] @ cost[i]) if eligible[i] else None))
        return out, final_counts

    D.run_arm = record
    try:
        result = D.run(rep)
    finally:
        D.run_arm = original
    archived = []
    for f in sorted((RESULTS / "dyn_repeat_indep_toolathlon").glob("r*.json")):
        archived.extend(json.loads(f.read_text()))
    matches = [r for r in archived if r["rep"] == rep]
    assert len(matches) == 1
    maxdiff = max(abs(result["arms"][arm][k]["mae"] - matches[0]["arms"][arm][k]["mae"])
                  for arm in D.ARMS for k in result["arms"][arm])
    assert maxdiff < 1e-10, (rep, maxdiff)
    payload = dict(rep=rep, original_mae_max_abs_diff=maxdiff, rows=rows)
    (OUT / f"r{rep:02d}.json").write_text(json.dumps(payload, indent=2))
    return rep


def summarize():
    records = [json.loads((OUT / f"r{r:02d}.json").read_text()) for r in range(30)]
    rows = [r for d in records for r in d["rows"] if r["eligible"]]
    agents = sorted({r["agent"] for r in rows})
    def cell(arm, budget):
        return [r for r in rows if r["arm"] == arm and r["runs"] == budget]
    def modelmean(rr, key):
        return np.array([np.mean([r[key] for r in rr if r["agent"] == i]) for i in agents])
    table = []
    for budget in sorted({r["runs"] for r in rows}):
        for arm in ("uniform+model", "ours"):
            rr = cell(arm, budget)
            table.append(dict(arm=arm, runs=budget, n_test_occurrences=len(rr),
                              mae_pp=float(modelmean(rr, "error_pp").mean()),
                              mean_cost_usd=float(modelmean(rr, "cost_usd").mean())))
    ours, uniform = cell("ours", 216), cell("uniform+model", 270)
    assert [(r["rep"],r["agent"]) for r in ours] == [(r["rep"],r["agent"]) for r in uniform]
    oc, uc = modelmean(ours, "cost_usd"), modelmean(uniform, "cost_usd")
    fc = modelmean(ours, "full_cost_usd")
    oe, ue = modelmean(ours, "error_pp"), modelmean(uniform, "error_pp")
    saving = 1 - oc / uc
    rng = np.random.default_rng(961511)
    boot = rng.integers(0, len(agents), size=(10000, len(agents)))
    per_model = [dict(agent=i, name=next(r["name"] for r in ours if r["agent"]==i),
                      ours_cost_usd=float(oc[k]), uniform_cost_usd=float(uc[k]),
                      savings_fraction=float(saving[k]), ours_mae_pp=float(oe[k]),
                   uniform_mae_pp=float(ue[k]), full_cost_usd=float(fc[k]),
                   savings_vs_full_fraction=float(1-oc[k]/fc[k])) for k,i in enumerate(agents)]
    summary = dict(protocol="Original 30 rerun splits/paths; cost = count * agent-task mean reported USD. "
                   "Complete task-cost vectors and positive total cost required. No costs used for selection. "
                   "Primary aggregation averages within model over splits, then equally across eligible models.",
                   eligible_models=len(agents), eligible_test_occurrences=len(ours),
                   task_cost_sha256=hashlib.sha256((DATA/'indep_toolathlon/task_cost.npy').read_bytes()).hexdigest(),
                   max_original_mae_difference=max(d['original_mae_max_abs_diff'] for d in records),
                   table=table, comparison=dict(ours_runs=216, uniform_runs=270,
                   ours_mae_pp=float(oe.mean()), uniform_mae_pp=float(ue.mean()),
                   mean_paired_mae_difference_pp=float((oe-ue).mean()),
                   paired_mae_difference_ci95_pp=np.quantile((oe-ue)[boot].mean(1),[.025,.975]).tolist(),
                   mean_relative_cost_saving=float(saving.mean()),
                   model_bootstrap_cost_saving_ci95=np.quantile(saving[boot].mean(1),[.025,.975]).tolist(),
                   pooled_cost_saving=float(1-oc.sum()/uc.sum()),
                   full_evaluation_runs=324,
                   mean_full_cost_usd=float(fc.mean()),
                   mean_relative_cost_saving_vs_full=float((1-oc/fc).mean()),
                   pooled_cost_saving_vs_full=float(1-oc.sum()/fc.sum()),
                   ours_mean_cost_usd=float(oc.mean()),uniform_mean_cost_usd=float(uc.mean())),per_model=per_model)
    (OUT / 'summary.json').write_text(json.dumps(summary,indent=2))
    md = ['# Toolathlon estimated rerun costs', '', summary['protocol'], '',
          f'Eligible models: {len(agents)}; held-out model/split observations: {len(ours)}.',
          'Excluded: six models with missing task-mean costs and two with all-zero reported costs.', '',
          '| Method | Total runs | MAE (percentage points) | Estimated mean cost (USD) |',
          '|---|---:|---:|---:|']
    for row in table:
        md.append(f"| {row['arm']} | {row['runs']} | {row['mae_pp']:.3f} | {row['mean_cost_usd']:.2f} |")
    md += ['', f'Mean per-model relative saving, ours 216 versus uniform+model 270: {100*saving.mean():.2f}%.',
           f'Mean per-model relative saving, ours 216 versus full evaluation 324: {100*(1-oc/fc).mean():.2f}%.',
           f'Ratio-of-summed-model-costs saving: {100*(1-oc.sum()/uc.sum()):.2f}%.',
           'The comparison is at similar observed mean errors, not a formal equivalence claim.',
           'All original all-agent checkpoint MAEs match the archived rerun experiment within 1e-10.', '']
    (OUT / 'summary.md').write_text('\n'.join(md))
    print(json.dumps({k:summary[k] for k in ('eligible_models','eligible_test_occurrences','comparison')},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    missing=[r for r in range(30) if not (OUT/f'r{r:02d}.json').exists()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run,r) for r in missing]):
            print('Finished split', f.result(),flush=True)
    summarize()


if __name__ == '__main__':
    main()
