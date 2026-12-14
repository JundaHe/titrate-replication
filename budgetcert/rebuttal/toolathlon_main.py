"""Toolathlon rows for the main-text tables (operating, stop, ttt).  Reads cached runs only; refits nothing.

Toolathlon is treated like Terminal-Bench 2.0 everywhere: running a task means running all its recorded attempts
(three), the reference score is the mean over attempts, and methods that take one outcome per task get the majority
label.  Same 30 random 75/25 agent splits as every other Toolathlon result (core/splits.get_split; 16 training and 6
test agents per split).

Inputs (each produced by the unchanged paper pipeline, run on tag indep_toolathlon):
  results/stop_cond/indep_toolathlon.json                      certificate/stop_rule.py, CAL=cond LAM_SRC=cert_eval_nocap_v11 LAM_SPLIT=1 CERT_CAP=99
  results/score_pred_v12_dense_full/indep_toolathlon.json      prediction/score_pred.py, SP_DENSE=1 SP_FULL=1 (same env)
  results/score_pred_v12/indep_toolathlon.json                 existing (used by rebuttal/toolathlon_baselines.py)
  work/atlas_work/indep_toolathlon_rXX/atlas_stop.json         baselines/atlas_stop_pirt.py run (official 03 path cut at SE<=eps, official 04 p-IRT)
  results/rebuttal/ttt_unified/{fluid,atlas}_dense/indep_toolathlon_rXX.npz   rebuttal/toolathlon_fluid_dense.py, rebuttal/atlas_dense.py
Output: results/rebuttal/toolathlon_main/summary.{json,md}
Usage: python -m budgetcert.rebuttal.toolathlon_main
"""
import json
import numpy as np
from budgetcert.paths import RESULTS, WORK, DATA
from budgetcert.certificate.cert_eval import load
from budgetcert.core.splits import get_split

TAG = "indep_toolathlon"
OUT = RESULTS / "rebuttal" / "toolathlon_main"
EPS = ("0.04", "0.03", "0.02")
D = 100


def budget(N, f):
    return max(2, int(round(f * N)))


def share(p, t, e, tol=0.0):
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(t)) <= float(e) + tol))


def boot(d, seed=1, B=2000):
    d = np.asarray(d, float); g = np.random.default_rng(seed)
    bs = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def fixed_and_stop():
    Y, full = load(TAG); n, N = Y.shape
    P = np.load(DATA / TAG / "successes.npy").astype(float) / np.load(DATA / TAG / "trials.npy").astype(float)
    assert np.allclose(P.mean(1), full) and np.array_equal((P > .5).astype(float), Y)
    R = json.loads((RESULTS / "stop_cond" / f"{TAG}.json").read_text()); assert [r["rep"] for r in R] == list(range(30))
    DF = {r["rep"]: r for r in json.loads((RESULTS / "score_pred_v12_dense_full" / f"{TAG}.json").read_text())["rows"]}
    SP = {r["rep"]: r for r in json.loads((RESULTS / "score_pred_v12" / f"{TAG}.json").read_text())["rows"]}
    K10, K20 = budget(N, .10), budget(N, .20)
    kstop = {e: float(np.mean([r["eps"][e]["k_mean"] for r in R])) for e in EPS}
    Km = {e: min(N, int(round(kstop[e]))) for e in EPS}
    Ks = sorted({K10, K20, *Km.values()})
    per = {a: {K: [] for K in Ks} for a in ("random", "random_att", "random_D", "random_att_D", "ours_fixed")}
    mae = {a: {K: [] for K in Ks} for a in ("random", "random_att", "ours_fixed")}
    m_test = []
    for rep in range(30):
        trn, tst = get_split(TAG, n, rep); truth = full[tst]; m_test.append(len(tst))
        assert np.allclose(DF[rep]["truth"], truth) and np.allclose(SP[rep]["truth"], truth)
        assert np.allclose(DF[rep]["K"][str(K20)]["mix"], SP[rep]["K"][str(K20)]["mix"])      # dense run == stored 20% run
        perm0 = np.random.default_rng(90000 + rep).permutation(N)                              # score_baselines.py's permutation
        g = np.random.default_rng(500000 + rep); perms = [g.permutation(N) for _ in range(D)]
        for K in Ks:
            for nm, M in (("random", Y), ("random_att", P)):
                p0 = M[tst][:, perm0[:K]].mean(1)
                per[nm][K].append({e: share(p0, truth, e) for e in EPS}); mae[nm][K].append(100 * float(np.abs(p0 - truth).mean()))
                per[nm + "_D"][K].append({e: float(np.mean([share(M[tst][:, pm[:K]].mean(1), truth, e) for pm in perms])) for e in EPS})
            of = np.array(DF[rep]["K"][str(K)]["mix"])
            per["ours_fixed"][K].append({e: share(of, truth, e) for e in EPS}); mae["ours_fixed"][K].append(100 * float(np.abs(of - truth).mean()))
    out = {"N": N, "agents": n, "test_agents_per_split": sorted(set(m_test)), "K10": K10, "K20": K20, "Kmatch": Km, "fixed": {}, "stop": {}}
    for K in Ks:
        out["fixed"][str(K)] = {a: {e: float(np.mean([r[e] for r in per[a][K]])) for e in EPS} for a in per}
        out["fixed"][str(K)]["mae"] = {a: float(np.mean(mae[a][K])) for a in mae}
        out["fixed"][str(K)]["ours_minus_random_share4"] = boot(np.array([r["0.04"] for r in per["ours_fixed"][K]]) - np.array([r["0.04"] for r in per["random"][K]]))
    for e in EPS:
        hs = np.array([r["eps"][e]["hit_stop"] for r in R]); hf = np.array([r["eps"][e]["hit_fix"] for r in R])
        out["stop"][e] = {"tasks": kstop[e], "runs": 3 * kstop[e], "met": float(hs.mean()), "mae": 100 * float(np.mean([r["eps"][e]["mae_stop"] for r in R])),
                          "fixed_per_split_count": float(hf.mean()), "k_fix_mean": float(np.mean([r["eps"][e]["k_fix"] for r in R])),
                          "fixed_at_overall_mean_count": out["fixed"][str(Km[e])]["ours_fixed"][e], "Kmatch": Km[e],
                          "met_minus_fixed": boot(hs - hf), "met_sd_over_splits": float(hs.std()),
                          "splits_with_all_tasks": int(sum(r["eps"][e]["k_mean"] >= N - 1e-9 for r in R))}
    return out


def atlas_stop():
    R = []
    for rep in range(30):
        f = WORK / f"atlas_work/{TAG}_r{rep:02d}/atlas_stop.json"
        if f.exists():
            R.append(json.loads(f.read_text()))
    out = {"n_splits": len(R)}
    for e in ("0.3", "0.2", "0.1"):
        err = [np.abs(np.array(r["eps"][e]["pred"]) - np.array(r["eps"][e]["truth"])) for r in R]
        I = [np.array(r["eps"][e]["items"]) for r in R]; allI = np.concatenate(I)
        out[e] = {"items": float(np.mean([i.mean() for i in I])), "items_p10": float(np.percentile(allI, 10)), "items_p90": float(np.percentile(allI, 90)),
                  "share_never_reached_threshold": float(np.mean([np.mean(np.array(r["eps"][e]["items"]) >= r["n_clean"]) for r in R])),
                  "mae": 100 * float(np.mean([x.mean() for x in err])),
                  **{f"hit{k}": float(np.mean([(x <= k / 100).mean() for x in err])) for k in (4, 3, 2)},
                  "skipped": float(np.mean([np.mean(r["eps"][e]["skipped"]) for r in R])), "n_clean_mean": float(np.mean([r["n_clean"] for r in R]))}
    return out


def ranking():
    from budgetcert.rebuttal import ttt_unified as T
    from budgetcert.prediction.tasks_to_target import first_k, need, TG
    T.load = load                                         # compare_all.load has no Toolathlon branch; cert_eval.load has
    C, N, R, nA = T.curves_for(TAG)
    rec = {"N": N, "splits": R, "atlas_splits": nA, "targets": list(TG), "need": {}, "paired": {}, "full_bank_tau": {}, "tau_at": {}}
    for m, (Ks, M) in C.items():
        rec["need"][m] = {str(t): need(Ks, M, t) for t in TG}
        rec["full_bank_tau"][m] = T.boot_ci(M[:, -1]) + [float(np.nanstd(M[:, -1]))]
        mean = np.nanmean(M, 0)
        rec["tau_at"][m] = {str(K): float(np.interp(K, Ks, mean)) for K in (11, 22, 32, 54, 81, 108)}
        rec["tau_at"][m]["max_over_K"] = float(np.nanmax(mean)); rec["tau_at"][m]["argmax_K"] = int(Ks[int(np.nanargmax(mean))])
    Ko, Mo = C["Ours"]; g = np.random.default_rng(1); idxs = [g.integers(0, Mo.shape[0], Mo.shape[0]) for _ in range(2000)]
    for m, (Ks, M) in C.items():
        if m == "Ours":
            continue
        rec["paired"][m] = {}
        for t in TG:
            d = []
            for idx in idxs:
                a = first_k(Ks, np.nanmean(M[idx], 0), t); o = first_k(Ko, np.nanmean(Mo[idx], 0), t)
                a = np.inf if a != a else a; o = np.inf if o != o else o
                d.append(0.0 if (a == np.inf and o == np.inf) else a - o)
            d = np.array(d)
            rec["paired"][m][str(t)] = [float(np.percentile(d, 2.5, method="lower")), float(np.percentile(d, 97.5, method="higher")), float((d > 0).mean())]
    return rec


def fmt_need(v):
    pt, lo, hi = v[0], v[1], v[2]
    if pt != pt:
        return "n.r."
    return f"{pt:.0f} [{lo:.0f}, {'n.r.' if hi == float('inf') else f'{hi:.0f}'}]"


def main():
    S = {"fixed_and_stop": fixed_and_stop(), "atlas_stop": atlas_stop(), "ranking": ranking()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    F, A, Rk = S["fixed_and_stop"], S["atlas_stop"], S["ranking"]
    K20 = str(F["K20"]); f20 = F["fixed"][K20]; s4 = F["stop"]["0.04"]
    L = ["# Toolathlon rows for the main-text tables", "",
         f"22 models, {F['N']} tasks, three attempts per task; 30 random 75/25 agent splits; {F['test_agents_per_split']} test agents per split.",
         "A task run = all three attempts (as on Terminal-Bench 2.0). Shares are the mean over splits of the share of test agents within the tolerance.", "",
         "## Table 3 (operating) row, four-point tolerance", "",
         "| Benchmark (tasks) | fifth: tasks | random | TITRATE | ATLAS se<=0.1: tasks | met | TITRATE rule: tasks | met |", "|---|---|---|---|---|---|---|---|",
         f"| Toolathlon ({F['N']}) | {K20} | {f20['random']['0.04']:.2f} | {f20['ours_fixed']['0.04']:.2f} | {A['0.1']['items']:.0f} | {A['0.1']['hit4']:.2f} | {s4['tasks']:.0f} | {s4['met']:.2f} |", "",
         f"- random = majority-label pass rate of one uniform random subset per split (seed 90000+rep), the arm the paper's Terminal-Bench row uses. Mean over {D} further random subsets per split: {f20['random_D']['0.04']:.2f}. Scored on the attempt-level pass rate of the same tasks instead: {f20['random_att']['0.04']:.2f} (expected over {D} subsets {f20['random_att_D']['0.04']:.2f}).",
         f"- TITRATE fixed minus random at {K20} tasks, share within four points: {f20['ours_minus_random_share4'][0]:+.2f} [{f20['ours_minus_random_share4'][1]:+.2f}, {f20['ours_minus_random_share4'][2]:+.2f}] (paired bootstrap over splits). MAE: random {f20['mae']['random']:.2f}, random attempt-level {f20['mae']['random_att']:.2f}, TITRATE {f20['mae']['ours_fixed']:.2f} points.",
         f"- ATLAS: official 03 path cut at the first item >= 30 with SE <= threshold, official 04 p-IRT; {A['n_splits']} splits; items 10-90%: [{A['0.1']['items_p10']:.0f}, {A['0.1']['items_p90']:.0f}]; share of agents whose path ended without reaching SE <= 0.1: {A['0.1']['share_never_reached_threshold']:.2f}; skipped agents {A['0.1']['skipped']:.2f}; cleaned bank {A['0.1']['n_clean_mean']:.0f} tasks on average.", "",
         "| ATLAS threshold | tasks [10-90%] | MAE | <=4 | <=3 | <=2 |", "|---|---|---|---|---|---|"]
    for e in ("0.3", "0.2", "0.1"):
        a = A[e]; L.append(f"| {e} | {a['items']:.1f} [{a['items_p10']:.0f}, {a['items_p90']:.0f}] | {a['mae']:.2f} | {a['hit4']:.2f} | {a['hit3']:.2f} | {a['hit2']:.2f} |")
    L += ["", "Fixed budgets, share within 4 / 3 / 2 points:", "", "| tasks | random | random (attempt-level) | TITRATE fixed |", "|---|---|---|---|"]
    for K in sorted(F["fixed"], key=int):
        x = F["fixed"][K]
        L.append(f"| {K} | " + " | ".join(" / ".join(f"{x[a][e]:.2f}" for e in EPS) for a in ("random", "random_att", "ours_fixed")) + " |")
    L += ["", "## Table 2 (stop) row", "", "| eps | tasks | runs | met | fixed (per-split count, as in Table 2) | fixed (overall mean count) | met - fixed [95%] | splits that ran every task |", "|---|---|---|---|---|---|---|---|"]
    for e in EPS:
        s = F["stop"][e]
        L.append(f"| {int(float(e) * 100)} | {s['tasks']:.1f} | {s['runs']:.0f} | {s['met']:.2f} | {s['fixed_per_split_count']:.2f} | {s['fixed_at_overall_mean_count']:.2f} (K={s['Kmatch']}) | {s['met_minus_fixed'][0]:+.2f} [{s['met_minus_fixed'][1]:+.2f}, {s['met_minus_fixed'][2]:+.2f}] | {s['splits_with_all_tasks']}/30 |")
    L += ["", "## Table ttt (ranking): tasks per test agent to reach a target Kendall tau with the official pass-rate order", "",
          "Every method ranked by its own predicted full-benchmark pass rate; point [95% split-bootstrap interval]; n.r. = the mean curve never reaches the target.", "",
          "| Target | Fluid (score) | ATLAS (score) | TITRATE |", "|---|---|---|---|"]
    for t in Rk["targets"]:
        L.append(f"| {t} | " + " | ".join(fmt_need(Rk["need"][m][str(t)]) for m in ("Fluid (score)", "ATLAS (score)", "Ours")) + " |")
    L += ["", "Mean Kendall tau over splits at selected budgets, the maximum of the mean curve, and tau with every task run (mean [95% CI], sd over splits):", "",
          "| Method | 11 | 22 | 32 | 54 | 81 | 108 | max (at K) | all tasks: mean [CI], sd |", "|---|---|---|---|---|---|---|---|---|"]
    for m in ("Fluid (score)", "ATLAS (score)", "Ours"):
        ta = Rk["tau_at"][m]; fb = Rk["full_bank_tau"][m]
        L.append(f"| {m} | " + " | ".join(f"{ta[str(K)]:.3f}" for K in (11, 22, 32, 54, 81, 108)) + f" | {ta['max_over_K']:.3f} ({ta['argmax_K']}) | {fb[0]:.3f} [{fb[1]:.3f}, {fb[2]:.3f}], sd {fb[4]:.3f} |")
    L += ["", "Paired bootstrap, baseline minus TITRATE tasks [2.5%, 97.5%], share of resamples where TITRATE needs fewer:", ""]
    for m in ("Fluid (score)", "ATLAS (score)"):
        L.append(f"- {m}: " + "; ".join(f"tau {t}: [{v[0]:.0f}, {v[1]:.0f}], {v[2]:.2f}" for t, v in Rk["paired"][m].items()))
    (OUT / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
