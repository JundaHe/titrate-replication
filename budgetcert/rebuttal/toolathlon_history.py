"""Historical-pool-size experiment (rebuttal/history_current.py) for Toolathlon, without editing that file.

history_current.run_one is called unchanged: the current TITRATE score-prediction pipeline is fitted on the first `m`
historical agents of each split (nested subsets of get_split's training agents), the test agents stay fixed, and the
mean absolute score error is taken at a fixed task budget.  This wrapper only
  * sends the raw records to results/rebuttal/toolathlon_history/ instead of results/rebuttal/history_current/;
  * uses the pool sizes that exist for 22 models (16 historical agents per split): 5, 10, 15 and the full pool, 16;
  * optionally runs the 20% budget: run_one hard-codes k = max(2, round(.1 * N)), so for 20% the name `round` is
    rebound inside history_current to round(2 * x) (N = 108: 22 tasks); the record's `tasks` field is asserted.
Loader: history_current uses certificate/cert_eval.load, whose `indep_toolathlon` branch already returns the majority
outcome per agent-task pair and the mean pass rate over attempts as the reference; this is asserted at start
(toolathlon_table4_data.self_check).  At the full pool run_one itself asserts that the predictions equal the archived
results/score_pred_v12/<tag>.json to 1e-12, at either budget.
Check: `--tag tb2` runs the same wrapper on Terminal-Bench 2.0 (raw records under tb2_check/) and `--summarize`
compares them with the stored results/rebuttal/history_current/raw/tb2_*.json.

Usage (repository root; CERT_CAP=99 LAM_SPLIT=1 BUDGETCERT_DATA=...):
  python -m budgetcert.rebuttal.toolathlon_history --tag indep_toolathlon --frac 0.1 [--workers 16]
  python -m budgetcert.rebuttal.toolathlon_history --tag indep_toolathlon --frac 0.2
  python -m budgetcert.rebuttal.toolathlon_history --tag tb2 --frac 0.1
  python -m budgetcert.rebuttal.toolathlon_history --summarize
"""
import argparse, builtins, json, os
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from budgetcert.paths import RESULTS
from budgetcert.rebuttal import history_current as HC
from budgetcert.rebuttal import toolathlon_table4_data as TD

OUT = RESULTS / "rebuttal/toolathlon_history"
STORED = RESULTS / "rebuttal/history_current/raw"
SIZES = {"indep_toolathlon": (5, 10, 15), "tb2": (5, 15, 20, 30)}       # plus the full pool


def out_dir(tag, frac):
    return (OUT if tag == TD.TAG else OUT / "tb2_check") / f"k{int(round(100 * frac))}"


def sizes(tag):
    y, _ = HC.load(tag)
    full = int(.75 * len(y))
    return sorted({*SIZES[tag], full}), full


def job(tag, rep, size, frac):
    HC.OUT = out_dir(tag, frac)
    mult = int(round(frac / .1))
    HC.round = builtins.round if mult == 1 else (lambda x: builtins.round(mult * x))
    path, status = HC.run_one(tag, rep, size)
    rec = json.loads(open(path).read())
    y, _ = HC.load(tag)
    assert rec["tasks"] == max(2, builtins.round(frac * y.shape[1])), (rec["tasks"], frac)
    return path, status, rec["mae_points"]


def run(tag, frac, workers):
    ss, full = sizes(tag)
    jobs = [(tag, rep, m, frac) for rep in range(30) for m in ss]
    d = out_dir(tag, frac); d.mkdir(parents=True, exist_ok=True)
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(job, *j): j for j in jobs}
        for fut in as_completed(pending):
            try:
                print("run_one", pending[fut], fut.result(), flush=True)
            except Exception as e:
                failures.append({"job": list(pending[fut]), "error": repr(e)})
                print("FAILED", failures[-1], flush=True)
    (d / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    print(f"{tag} frac {frac}: {len(jobs) - len(failures)} of {len(jobs)} jobs done, {len(failures)} failed", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} jobs failed; see {d / 'failures.json'}")


def cells(tag, frac):
    """Same statistics as history_current.summarize: mean MAE per pool size, paired bootstrap of (size - full pool)."""
    ss, full = sizes(tag)
    d = out_dir(tag, frac) / "raw"
    recs = {m: [json.loads((d / f"{tag}_r{rep:02d}_m{m}.json").read_text()) for rep in range(30)] for m in ss}
    for m in ss:
        for rep, r in enumerate(recs[m]):
            assert r["rep"] == rep and r["history"] == m and r["test"] == recs[full][rep]["test"] and r["truth"] == recs[full][rep]["truth"]
            assert r["train"] == recs[full][rep]["train"][:m]               # nested subsets
    base = np.array([r["mae_points"] for r in recs[full]])
    out = {}
    for m in ss:
        v = np.array([r["mae_points"] for r in recs[m]])
        delta = v - base
        boot = np.random.default_rng(0).choice(delta, (3000, 30)).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[m] = {"mae_points": float(v.mean()), "delta_points": float(delta.mean()), "delta_ci": [float(lo), float(hi)],
                  "within_half_point": bool(hi < .5), "splits": len(v),
                  "splits_worse_than_full": int((delta > 0).sum())}
    arch = [r["archive_check"] for r in recs[full]]
    return out, full, recs[full][0]["tasks"], recs, arch


def summarize():
    L = ["# Toolathlon: historical pool size (current TITRATE score-prediction pipeline)", "",
         "rebuttal/history_current.run_one, unchanged, through rebuttal/toolathlon_history.py. 22 models, 108 tasks, 3 attempts",
         "per task: binary response = majority outcome of each agent-task pair, reference score = mean pass rate over",
         "attempts (certificate/cert_eval.load). 30 random 75/25 splits: 16 historical agents, 6 test agents per split.",
         "Historical pools are nested (the first m of the split's 16 training agents); the test agents are fixed.",
         "MAE in percentage points. Pool sizes 20 and 30 do not exist for Toolathlon (the full pool is 16 agents).", ""]
    summary = {}
    for frac in (.1, .2):
        if not (out_dir(TD.TAG, frac) / "raw").exists():
            L += [f"## {int(frac * 100)}% budget: not run", ""]; continue
        c, full, k, recs, arch = cells(TD.TAG, frac)
        summary[f"k{k}"] = {"tasks": k, "full_history": full, "sizes": {str(m): v for m, v in c.items()}}
        L += [f"## {k} tasks ({int(frac * 100)}% of 108)", "",
              f"| | " + " | ".join(f"{m} agents" for m in c if m != full) + f" | Full pool ({full} agents) |",
              "|---|" + "---:|" * len(c),
              "| MAE | " + " | ".join(f"{v['mae_points']:.2f}" for v in c.values()) + " |",
              "| Extra error vs full pool | " + " | ".join(f"{v['delta_points']:+.2f}" if m != full else "0" for m, v in c.items()) + " |",
              "| Paired 95% interval | " + " | ".join(f"[{v['delta_ci'][0]:+.2f}, {v['delta_ci'][1]:+.2f}]" if m != full else "--" for m, v in c.items()) + " |",
              "| Splits worse than full pool (of 30) | " + " | ".join(str(v["splits_worse_than_full"]) if m != full else "--" for m, v in c.items()) + " |", "",
              f"Full-pool predictions equal results/score_pred_v12/indep_toolathlon.json in all {sum(a is not None for a in arch)} of 30 splits "
              f"(max abs difference {max(a['max_error'] for a in arch if a):.1e}).", ""]
    L += ["The interval is the paired bootstrap of history_current.summarize (3000 resamples of the 30 per-split differences,",
          "seed 0, 2.5/97.5 percentiles).", ""]
    # ---- check on Terminal-Bench 2.0
    d = out_dir("tb2", .1) / "raw"
    if d.exists():
        ss, full = sizes("tb2")
        ref = json.loads((RESULTS / "rebuttal/history_current/summary.json").read_text())["tb2"]["sizes"]
        L += ["## Check: Terminal-Bench 2.0 row through the same wrapper (9 tasks)", "",
              "| Pool | stored MAE (history_current) | re-run MAE | splits re-run | max abs diff of per-split MAE | max abs diff of a prediction |",
              "|---|---:|---:|---:|---:|---:|"]
        chk = {}
        for m in ss:
            new = [json.loads(f.read_text()) for f in (d / f"tb2_r{rep:02d}_m{m}.json" for rep in range(30)) if f.exists()]
            if not new:
                L.append(f"| {m} | {ref[str(m)]['mae_points']:.2f} | not re-run | 0 | | |"); continue
            old = {r["rep"]: r for r in (json.loads((STORED / f"tb2_r{r['rep']:02d}_m{m}.json").read_text()) for r in new)}
            dm = max(abs(r["mae_points"] - old[r["rep"]]["mae_points"]) for r in new)
            dp = max(float(np.max(np.abs(np.array(r["prediction"]) - np.array(old[r["rep"]]["prediction"])))) for r in new)
            assert all(r["train"] == old[r["rep"]]["train"] and r["test"] == old[r["rep"]]["test"] for r in new)
            mae = float(np.mean([r["mae_points"] for r in new]))
            chk[str(m)] = {"stored": ref[str(m)]["mae_points"], "rerun": mae, "splits": len(new), "max_diff_mae": dm, "max_diff_pred": dp}
            L.append(f"| {m}{' (full)' if m == full else ''} | {ref[str(m)]['mae_points']:.2f} | {mae:.2f} | {len(new)} | {dm:.1e} | {dp:.1e} |")
        summary["tb2_check"] = chk
        L.append("")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=TD.TAG, choices=sorted(SIZES))
    ap.add_argument("--frac", type=float, default=.1, choices=(.1, .2))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    # the conditions history_current.main asserts
    assert HC.CAP == 99 and HC.PRED == "point" and HC.SEL_RULE == "info"
    assert os.environ.get("LAM_SPLIT") == "1"
    assert os.environ.get("SEL", "logloss") == "logloss" and os.environ.get("SEL_INFO", "point") == "point"
    assert os.environ.get("SPLIT_BASE", "20000") == "20000"
    TD.self_check()                                # cert_eval.load(Toolathlon) == majority label / mean over attempts
    Y, f = HC.load(TD.TAG); Y2, f2 = TD.majority(TD.TAG)
    assert np.array_equal(Y, Y2) and np.array_equal(f, f2)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.summarize:
        summarize()
    else:
        run(a.tag, a.frac, a.workers)


if __name__ == "__main__":
    main()
