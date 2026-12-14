"""ATLAS's own stopping rule, scored on the full-bank pass rate with ATLAS's own p-IRT estimator.

Nothing in the ATLAS algorithm is changed. For every finished split (work/atlas_work/<tag>_rXX, with the official
01/02 3PL fit under ours/ and the official 03 item path under ours/atlas_ours_random/selected_items_0/):
  1. rebuild the data CSVs in the official format (04 reads the test matrix for the model names);
  2. for each threshold ε in the ATLAS paper (0.3, 0.2, 0.1), truncate every new agent's item path at the official
     stopping point: the first item t >= 30 with SE(θ) <= ε, else the whole path (03 already capped it at 500 items or
     the bank), and put the truncated files in selected_items_S<ε>/;
  3. run the official 04_pirt_accuracy.r on that directory (--se_theta_stop=S<ε> is only used by 04 to build paths);
  4. convert 04's pass rate on the cleaned bank to the full bank exactly as atlas_pirt.py does:
     full-bank estimate = (cleaned bank size × p-IRT + tasks every calibration agent passed) / N.
  New agents that 03 skips (all pass or all fail among the cleaned tasks) are recorded at their true pass rate with
  30 items, the same convention as compare_all.atlas_paths (favourable to ATLAS); they are flagged in the output.

Usage:  python -m budgetcert.baselines.atlas_stop_pirt run <tag> <rep_from> <rep_to>
        python -m budgetcert.baselines.atlas_stop_pirt summarize
Output: work/atlas_work/<dir>/atlas_stop.json per split; results/atlas_stop_summary.json + results/atlas_stop.md.
"""
from budgetcert.paths import WORK, RESULTS
import os, sys, json, shutil, subprocess
import numpy as np
import pandas as pd
from pathlib import Path
from budgetcert.baselines.atlas_official import load, write_csv, load_new, RS
from budgetcert.core.splits import get_split

EPS = (0.3, 0.2, 0.1)
MIN_ITEMS = 30                     # official 03: stop only after at least 30 items
BENCH = [("indep_verified", "Verified", 500), ("indep_lite", "Lite", 300), ("hal:corebench_hard", "CORE", 45),
         ("hal:taubench_airline", "tau-bench", 50), ("indep_pro14", "Pro", 730), ("tb2", "TB 2.0", 89)]


def stop_index(se, eps, mn=MIN_ITEMS):
    """Official rule as read by compare_all.atlas_paths: first t >= mn with se[t-1] <= eps, else the full path."""
    L = len(se)
    for t in range(max(mn, 1), L + 1):
        if se[t - 1] <= eps:
            return t
    return L


def run(tag, rep):
    Y, full = load(tag); n, N = Y.shape
    trn, tst = get_split(tag, n, rep)
    YN = load_new(tag)
    if YN is not None:
        Y = Y.copy(); Y[tst] = YN[tst]
    W = WORK / f"atlas_work/{tag.replace(':', '')}_r{rep:02d}"
    out_f = W / "atlas_stop.json"
    if out_f.exists():
        return json.loads(out_f.read_text())
    sel0 = W / "ours/atlas_ours_random/selected_items_0"
    if not (W / "ours/irt_item_parameters_combined.csv").exists():
        print(f"{tag} rep {rep}: official fit missing (ATLAS's code failed on this split), skipped", flush=True)
        return None
    names = [f"a{i:03d}" for i in range(n)]
    (W / "data").mkdir(exist_ok=True)
    write_csv(W / "data/gaussian_sampled_ours_response_matrix_train_with_scores.csv", [names[i] for i in trn], Y[trn])
    write_csv(W / "data/gaussian_sampled_ours_response_matrix_test.csv", [names[i] for i in tst], Y[tst])
    keep = Y[trn].min(0) != Y[trn].max(0)
    allpass = int((Y[trn].min(0) == 1).sum())
    env = {"PATH": ((os.environ["BUDGETCERT_R_ENV"] + "/bin:") if os.environ.get("BUDGETCERT_R_ENV") else "") + os.environ.get("PATH", "/usr/bin:/bin"), "OMP_NUM_THREADS": "1"}
    log = open(W / "r_stop.log", "w")
    if not sel0.exists() or not any(sel0.iterdir()):
        # item paths were deleted to save space; the official 03 is deterministic (set.seed(123+i)), so rerunning it
        # with se=0 reproduces the same paths, exactly as atlas_pirt.py does
        subprocess.run([RS, "scripts/03_atlas_cat.r", "--benchmark_name=ours", "--se_theta_stop=0", "--n_cores=2"],
                       cwd=W, stdout=log, stderr=log, env=env, check=True)
    out = {"rep": rep, "tst": [int(i) for i in tst], "N": int(N), "n_clean": int(keep.sum()), "eps": {}}
    for e in EPS:
        lab = f"S{e:.1f}".replace(".", "")            # S03, S02, S01
        d = W / f"ours/atlas_ours_random/selected_items_{lab}"
        shutil.rmtree(d, ignore_errors=True); d.mkdir()
        items = {}
        for f in sel0.glob("*_items.csv"):
            p = pd.read_csv(f)
            t = stop_index(p["se"].to_numpy(float), e)
            p.head(t).to_csv(d / f.name, index=False)
            items[f.name[:-len("_items.csv")]] = t
        subprocess.run([RS, "scripts/04_pirt_accuracy.r", "--benchmark=ours", f"--se_theta_stop={lab}"],
                       cwd=W, stdout=log, stderr=log, env=env, check=True)
        r = pd.read_csv(W / f"ours/pirt_accuracy_se_{lab}.csv")
        acc = dict(zip(r.iloc[:, 0].astype(str), r["pirt_accuracy"]))
        pred, its, skipped = [], [], []
        for i in tst:
            nm = names[i]
            if nm in acc and np.isfinite(acc[nm]) and nm in items:
                pred.append(float((keep.sum() * acc[nm] + allpass) / N)); its.append(int(items[nm])); skipped.append(False)
            else:
                pred.append(float(full[i])); its.append(MIN_ITEMS); skipped.append(True)
        out["eps"][str(e)] = {"pred": pred, "truth": full[tst].tolist(), "items": its, "skipped": skipped}
    out_f.write_text(json.dumps(out))
    shutil.rmtree(W / "data", ignore_errors=True)
    return out


def summarize():
    ours = json.loads((RESULTS / "stopping_table_summary.json").read_text())
    summ, lines = {}, ["# ATLAS's own stopping rule (official 03 + official p-IRT 04), scored on the full-bank pass rate\n",
                       "Per bench and ε: mean items at which ATLAS stops [10–90% across agents]; MAE of its p-IRT score in "
                       "points; share of new agents within 4 / 3 / 2 points; agents skipped by the official cleaning "
                       "(recorded at truth, 30 items). Last columns: our calibrated rule at ε = 4 points from Table stop.\n",
                       "| bench | ATLAS ε | items [10–90%] | MAE | ≤4 pt | ≤3 pt | ≤2 pt | skipped | ours@4pt: tasks / met |",
                       "|---|---|---|---|---|---|---|---|---|"]
    for tag, lab, N in BENCH:
        key = tag.replace(":", "")
        R = []
        for rep in range(30):
            f = WORK / f"atlas_work/{key}_r{rep:02d}/atlas_stop.json"
            if f.exists():
                R.append(json.loads(f.read_text()))
        if not R:
            continue
        o = ours.get(f"{key}|0.04")
        for e in EPS:
            P = [np.array(r["eps"][str(e)]["pred"]) for r in R]; T = [np.array(r["eps"][str(e)]["truth"]) for r in R]
            I = [np.array(r["eps"][str(e)]["items"]) for r in R]; S = [np.array(r["eps"][str(e)]["skipped"]) for r in R]
            err = [np.abs(p - t) for p, t in zip(P, T)]
            allI = np.concatenate(I)
            rec = dict(n_splits=len(R), items=float(np.mean([i.mean() for i in I])),
                       items_p10=float(np.percentile(allI, 10)), items_p90=float(np.percentile(allI, 90)),
                       mae=float(np.mean([x.mean() for x in err]) * 100),
                       hit4=float(np.mean([(x <= 0.04).mean() for x in err])),
                       hit3=float(np.mean([(x <= 0.03).mean() for x in err])),
                       hit2=float(np.mean([(x <= 0.02).mean() for x in err])),
                       skipped=float(np.mean([s.mean() for s in S])))
            summ[f"{key}|{e}"] = rec
            lines.append(f"| {lab} ({N}) | {e} | {rec['items']:.1f} [{rec['items_p10']:.0f}, {rec['items_p90']:.0f}] | "
                         f"{rec['mae']:.2f} | {rec['hit4']:.2f} | {rec['hit3']:.2f} | {rec['hit2']:.2f} | {rec['skipped']:.2f} | "
                         + (f"{o['k']:.0f} / {o['hit_stop']:.2f}" if o else "n/a") + " |")
    (RESULTS / "atlas_stop_summary.json").write_text(json.dumps(summ, indent=1))
    (RESULTS / "atlas_stop.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize()
    else:
        tag, a, b = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        for rep in range(a, b):
            r = run(tag, rep)
            if r:
                print(f"{tag} rep {rep}: " + ", ".join(f"eps {e}: {np.mean(r['eps'][str(e)]['items']):.1f} items" for e in EPS), flush=True)
