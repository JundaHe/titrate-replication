"""PTA-IRT (no-trajectory mode) on Toolathlon, on the 30 splits of the fixed-budget table.

Same code path as the PTA-IRT numbers of the other benchmarks (archive/pta_ours_protocol.py builds the data directory
and the fold manifests, archive/run_pta_ours.py calls pta.e2e, prediction/score_baselines.py collects `pred_full`):
  * matrix.csv holds the MAJORITY label of each agent-task pair (what archive/pta_ours_protocol.load_Y does for `tb2`),
    with empty trajectory files (trajectory mode off: DSF_RELIABILITY_MODE = "none");
  * same settings as run_pta_ours.py: strata k7 / width / prop, a_delta_mode = add, max_epochs = 50, seed 42,
    results/pta_irt/_hp_ref_lupi.json, CALIB_FRACS = 5..90%;
  * collection as in score_baselines.py: the budget whose n_calib_items is within one task of K, reference = mean pass
    rate over all attempts.
Those two archive scripts write into $BUDGETCERT_DATA and run at import, so their steps are repeated here with every
output inside the repository:
  work/toolathlon_table4/pta/<name>/{data,folds/c<chunk>,frozen}
  results/rebuttal/toolathlon_table4/pta/pta_ours_<name>_r30_c<chunk>_seed42.json
  results/rebuttal/toolathlon_table4/score_baselines.json          ({"indep_toolathlon": {"N", "Ks", "pta"}}, same
  results/rebuttal/toolathlon_table4/tb2_check/score_baselines.json  schema as results/score_baselines.json)
The tracked results/score_baselines.json is never written.

Usage (repository root, ~/envs-ptacpu/bin/python):
  python -m budgetcert.rebuttal.toolathlon_table4_pta build   <tag>          tag in {indep_toolathlon, tb2}
  python -m budgetcert.rebuttal.toolathlon_table4_pta run     <tag> <chunk>  chunk in {0, 1, 2}, ten splits each
  python -m budgetcert.rebuttal.toolathlon_table4_pta collect <tag>
"""
import ast, json, sys
import numpy as np
from budgetcert.paths import DATA, RESULTS, WORK, PTA_RESULTS
from budgetcert.core.splits import get_split
from budgetcert.rebuttal import toolathlon_table4_data as TD

REPS, CHUNKS, SEED = 30, 3, 42
FRACS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90]        # archive/run_pta_ours.py
FR = (0.05, 0.10, 0.20, 0.30, 0.50)                                    # prediction/score_baselines.py
NAME = {"indep_toolathlon": "toolathlon", "tb2": "tb2"}
OUT = RESULTS / "rebuttal/toolathlon_table4"


def dirs(tag):
    root = WORK / f"toolathlon_table4/pta/{NAME[tag]}"
    res = OUT / "pta" if tag == TD.TAG else OUT / "tb2_check/pta"
    return root, res


def build(tag):
    import torch
    Y, _ = TD.load(tag); n, N = Y.shape
    root, _ = dirs(tag)
    d = root / "data"; d.mkdir(parents=True, exist_ok=True)
    np.savetxt(d / "matrix.csv", Y.astype(int), fmt="%d", delimiter=",")
    agents = [{"folder": f"a{i:03d}", "name": f"agent {i}"} for i in range(n)]
    (d / "metadata.json").write_text(json.dumps({
        "split": f"ours_{NAME[tag]}", "benchmark": NAME[tag], "encoder": "none", "embed_dim": 384,
        "n_agents": n, "n_items": N, "instance_ids": [f"t{j:03d}" for j in range(N)],
        "agents": agents, "n_summary_cells": 0, "note": "no trajectories; built by toolathlon_table4_pta.py"}))
    torch.save(torch.zeros(n, N, 384), d / "summary_embeddings.pt")
    np.save(d / "summary_mask.npy", np.zeros((n, N), np.float32))
    np.save(d / "quality_weight.npy", np.zeros((n, N), np.float32))
    for c in range(CHUNKS):
        (root / f"folds/c{c}").mkdir(parents=True, exist_ok=True)
    for rep in range(REPS):
        trn, tst = get_split(tag, n, rep)
        pm = np.random.default_rng(20000 + rep).permutation(n)          # archive/pta_ours_protocol.py
        assert np.array_equal(trn, pm[: int(.75 * n)]) and np.array_equal(tst, pm[int(.75 * n):])
        f = {"split": f"ours_{NAME[tag]}_r30", "fold": rep, "n_folds": REPS, "seed": 20000 + rep,
             "train_models": [agents[i] for i in trn], "test_models": [agents[i] for i in tst]}
        (root / f"folds/c{rep // 10}/fold_{rep:02d}.json").write_text(json.dumps(f))
    print(f"{tag}: {n} agents x {N} tasks -> {d}; 30 splits in 3 chunks", flush=True)
    if tag == "tb2":            # the directory the stored TB2 numbers were run on must be the same input
        ref = DATA / "ours_tb2"
        assert np.array_equal(np.loadtxt(ref / "matrix.csv", delimiter=","), Y), "matrix differs from data/ours_tb2"
        for rep in range(REPS):
            a = json.loads((DATA / f"folds/ours_tb2_r30_c{rep // 10}/fold_{rep:02d}.json").read_text())
            b = json.loads((root / f"folds/c{rep // 10}/fold_{rep:02d}.json").read_text())
            for k in ("train_models", "test_models"):
                assert [x["folder"] for x in a[k]] == [x["folder"] for x in b[k]], f"fold {rep} differs from data/folds"
        print("tb2: matrix and 30 fold manifests identical to data/ours_tb2 and data/folds/ours_tb2_r30_c*", flush=True)


def run(tag, chunk):
    import pta.e2e as e2e, pta.selection as sel, pta.estimate as est
    root, res = dirs(tag)
    bench = f"t4_{NAME[tag]}_r30_c{chunk}"
    e2e.DSF_RELIABILITY_MODE = "none"; sel.DSF_RELIABILITY_MODE = "none"       # trajectory mode off
    e2e.CALIB_FRACS = FRACS; est.CALIB_FRACS = FRACS
    e2e.BENCH[bench] = {"data": root / "data", "fold": root / f"folds/c{chunk}", "min_cells": 0}
    frozen = root / f"frozen/{bench}_strata_k7_width_prop_add_seed{SEED}.json"
    e2e.build_strata_frozen(bench=bench, n_bins=7, binning="width", quota="prop", max_epochs=50, seed=SEED,
                            dest=frozen, a_delta_mode="add")
    e2e.run_pta_e2e(bench=bench, frozen=frozen, out_json=res / f"pta_ours_{NAME[tag]}_r30_c{chunk}_seed{SEED}.json",
                    hp_json=PTA_RESULTS / "_hp_ref_lupi.json", max_epochs=50, seed=SEED, a_delta_mode="add")


def collect(tag):
    Y, full = TD.load(tag); n, N = Y.shape
    root, res = dirs(tag)
    Ks = sorted({max(2, int(round(f * N))) for f in FR})
    rec = {"N": N, "Ks": Ks, "pta": {str(K): [None] * REPS for K in Ks}}
    fid = {f"a{i:03d}": i for i in range(n)}
    for c in range(CHUNKS):
        d = json.loads((res / f"pta_ours_{NAME[tag]}_r30_c{c}_seed{SEED}.json").read_text())
        for fo in d["folds"]:
            rep = int(fo["fold"])
            tm = json.loads((root / f"folds/c{c}/fold_{rep:02d}.json").read_text())["test_models"]
            tm = ast.literal_eval(tm) if isinstance(tm, str) else tm
            idx = np.array([fid[x["folder"]] for x in tm])
            assert np.array_equal(idx, get_split(tag, n, rep)[1])
            assert fo["n_test"] == len(idx), f"PTA dropped test agents in split {rep}"
            for e in fo["results"][0]["by_calib_frac"]:
                for K in Ks:
                    if abs(e["n_calib_items"] - K) <= 1 and rec["pta"][str(K)][rep] is None:
                        assert len(e["pred_full"]) == len(idx)
                        rec["pta"][str(K)][rep] = {"pred": list(map(float, e["pred_full"])), "truth": full[idx].tolist(),
                                                   "K_used": e["n_calib_items"]}
    out = (OUT if tag == TD.TAG else OUT / "tb2_check") / "score_baselines.json"
    out.write_text(json.dumps({tag: rec}))
    for K in Ks:
        rows = [r for r in rec["pta"][str(K)] if r]
        mae = np.mean([np.mean(np.abs(np.array(r["pred"]) - np.array(r["truth"]))) for r in rows]) * 100 if rows else float("nan")
        print(f"{tag} K={K}: {len(rows)} splits, K_used {sorted({r['K_used'] for r in rows})}, MAE {mae:.2f}")
    print("wrote", out)


if __name__ == "__main__":
    TD.self_check()
    cmd, tag = sys.argv[1], sys.argv[2]
    assert not RESULTS.samefile(OUT) and tag in NAME
    {"build": lambda: build(tag), "run": lambda: run(tag, int(sys.argv[3])), "collect": lambda: collect(tag)}[cmd]()
