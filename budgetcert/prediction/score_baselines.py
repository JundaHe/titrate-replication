"""从子集预测全题库通过率：baseline 的官方估计。
  Random    Fluid 官方 evaluation.random_accuracy（随机子集原始通过率；与 fluid_official.py 同一随机排列 rng(90000+rep)）
  PTA-IRT   官方包输出的 pred_full（results/pta_ours_<name>_r30_c*_seed42.json）
每个 (benchmark, 预算) 输出每次划分的新 agent 预测分与真值。输出 results/score_baselines.json。
预算 K = round(f·N)，f ∈ {5, 10, 20, 30, 50}%；PTA-IRT 取 n_calib_items 与 K 相差 ≤ 1 的那一档，没有则记缺失。
"""
from budgetcert.paths import DATA, PTA_RESULTS, EXTERNAL
import json, ast, sys
import numpy as np
from pathlib import Path
from budgetcert.core.compare_all import load, split, ROOT, NR
FB = EXTERNAL / "fluid-benchmarking"
sys.path.insert(0, str(FB))
from fluid_benchmarking import evaluation                     # 官方代码

FR = (0.05, 0.10, 0.20, 0.30, 0.50)
BENCH = [("hal:corebench_hard", "corebench_hard"), ("hal:taubench_airline", "taubench_airline"),
         ("indep_verified", "verified"), ("indep_lite", "lite"), ("indep_pro14", "pro14"), ("tb2", "tb2")]


def main():
    out = {}
    for tag, name in BENCH:
        Y, full = load(tag); n, N = Y.shape
        Ks = sorted({max(2, int(round(f * N))) for f in FR})
        rec = {"N": N, "Ks": Ks, "random": {str(K): [] for K in Ks}, "pta": {str(K): [None] * 30 for K in Ks}}
        for rep in range(30):
            trn, tst = split(n, rep)
            perm = np.random.default_rng(90000 + rep).permutation(N)
            for K in Ks:
                rec["random"][str(K)].append({"pred": [float(evaluation.random_accuracy(Y[i], perm[:K])) for i in tst],
                                              "truth": full[tst].tolist()})
        if tag.startswith("indep_"):
            ags = json.loads((DATA / f"{tag}/metadata.json").read_text())["agents"]
            fid = {a["folder"]: i for i, a in enumerate(ags)}
        else:
            fid = {f"a{i:03d}": i for i in range(n)}
        for c in range(3):
            f = PTA_RESULTS / f"pta_ours_{name}_r30_c{c}_seed42.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            for fo in d["folds"]:
                rep = int(fo["fold"])
                fj = json.loads((DATA / f"folds/ours_{name}_r30_c{c}/fold_{rep:02d}.json").read_text())
                tm = fj["test_models"]; tm = ast.literal_eval(tm) if isinstance(tm, str) else tm
                idx = np.array([fid[x["folder"]] for x in tm])
                for e in fo["results"][0]["by_calib_frac"]:
                    for K in Ks:
                        if abs(e["n_calib_items"] - K) <= 1 and rec["pta"][str(K)][rep] is None:
                            rec["pta"][str(K)][rep] = {"pred": list(map(float, e["pred_full"])), "truth": full[idx].tolist(),
                                                       "K_used": e["n_calib_items"]}
        out[tag] = rec
        print(tag, "done", flush=True)
    (NR / "score_baselines.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
