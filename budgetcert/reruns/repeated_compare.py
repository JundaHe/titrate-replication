"""有重复的 benchmark（Terminal-Bench 2.0）：baseline 与我们的方法按"每个新 agent 的运行次数"比较。

真值：官方分数（每格全部尝试的通过率，对 89 题平均）。指标：新 agent 间 Kendall τ（随机打破平局），30 次划分平均。
baseline（全部官方代码）两种跑法：
  ×1  选中的每道题只跑 1 次：新 agent 的作答 = 每格一次真实尝试（tag tb2x1）；已有 agent 用 5 次取多数（其代码只收 0/1）
  ×5  选中的每道题照官方跑 5 次，把 5 次取多数喂给代码（tag tb2）；运行次数 = 5 × 题数
我们：
  ×1  同样每题 1 次，自适应选题（cert_eval_nocap tb2x1）
  动态重跑  89 题各 1 次后，按认识重跑的 IRT 决定重跑哪些格（dyn_repeat.py，只有 ≥ 89 次的预算）
  另列协议族参照：89 题均匀重跑（dyn_repeat 的 uniform 臂）
输出 results/repeated_compare.json 与 .md
"""
from budgetcert.paths import DATA, PTA_RESULTS, EXTERNAL
import json, glob
import numpy as np
from pathlib import Path
from budgetcert.core.compare_all import load, fluid, atlas_paths, pta, tau, split, NR, ROOT, OURS_DIR

RUNS = (9, 18, 27, 45, 89, 134, 178, 267, 356, 445)


def ours_rows(tag):
    rows = {}
    for f in glob.glob(str(NR / f"{OURS_DIR}/{tag}_r*.json")):
        for r in json.loads(Path(f).read_text()):
            rows[r["rep"]] = r
    return rows if len(rows) == 30 else None


def pta_x1(Y, full):
    """PTA 的 tb2x1 数据里新 agent 的行名是 a###s。"""
    import ast
    per = {}
    for c in range(3):
        f = PTA_RESULTS / f"pta_ours_tb2x1_r30_c{c}_seed42.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        for fo in d["folds"]:
            rep = int(fo["fold"])
            fj = json.loads((DATA / f"folds/ours_tb2x1_r30_c{c}/fold_{rep:02d}.json").read_text())
            idx = np.array([int(m["folder"][1:4]) for m in fj["test_models"]])
            for e in fo["results"][0]["by_calib_frac"]:
                per.setdefault(e["n_calib_items"], {})[rep] = tau(full[idx], np.array(e["pred_full"]))
    return per


def main():
    Y, full = load("tb2"); n, N = Y.shape
    table = {}
    def put(name, runs, vals):
        if vals is not None and len(vals) == 30:
            table.setdefault(name, {})[runs] = float(np.nanmean(vals))
    # ---- ×1 ----
    F1 = fluid("tb2x1"); A1 = atlas_paths("tb2x1", Y); P1 = pta_x1(Y, full); O1 = ours_rows("tb2x1")
    # ---- ×5 ----
    F5 = fluid("tb2"); A5 = atlas_paths("tb2", Y); P5 = pta("tb2", "tb2", Y, full); O5 = ours_rows("tb2")
    for R in RUNS:
        if R <= N:                                                   # ×1：题数 = 运行次数
            K = R
            if F1 and K in F1["ks"]:
                for m, lab in (("random_acc", "Random ×1"), ("fluid", "Fluid ×1")):
                    put(lab, R, F1["tau"][f"{m}|{K}"])
            if len(A1) == 30:
                put("ATLAS ×1", R, [tau(full[A1[r]["tst"]], np.array([A1[r]["at"](i, K=K)[0] for i in A1[r]["tst"]])) for r in range(30)])
            if P1 and K in P1:
                put("PTA-IRT ×1", R, [P1[K][r] for r in range(30)])
            if O1:
                put("Ours ×1", R, [O1[r]["obs_tau"][K - 1] for r in range(30)])
        K5 = R // 5                                                  # ×5：题数 = 运行次数 / 5
        if K5 >= 2:
            if F5:
                Kf = min(F5["ks"], key=lambda k: abs(k - K5))
                if abs(Kf - K5) <= 1:
                    for m, lab in (("random_acc", "Random ×5"), ("fluid", "Fluid ×5")):
                        put(lab, R, F5["tau"][f"{m}|{Kf}"])
            if len(A5) == 30:
                put("ATLAS ×5", R, [tau(full[A5[r]["tst"]], np.array([A5[r]["at"](i, K=K5)[0] for i in A5[r]["tst"]])) for r in range(30)])
            if P5:
                fr = min(P5, key=lambda x: abs(P5[x][0][1] - K5))
                if abs(P5[fr][0][1] - K5) <= 1:
                    put("PTA-IRT ×5", R, [P5[fr][r][0] for r in range(30)])
            if O5:
                put("Ours ×5", R, [O5[r]["obs_tau"][K5 - 1] for r in range(30)])
    # ---- ×5 且喂平均通过率（公平性版本）：只有接受小数输入的官方代码能这样用 ----
    import sys as _s; _s.path.insert(0, str(EXTERNAL / "fluid-benchmarking"))
    from fluid_benchmarking import evaluation as _ev
    D2 = DATA / "indep_tbench2"; PM = np.load(D2 / "successes.npy") / np.load(D2 / "trials.npy")
    for R in RUNS:
        K5 = R // 5
        if K5 >= 2:
            v = []
            for rep in range(30):
                _, tst = split(n, rep)
                perm = np.random.default_rng(90000 + rep).permutation(N)
                v.append(tau(full[tst], np.array([_ev.random_accuracy(PM[i], perm[:K5]) for i in tst])))
            put("Random ×5, mean", R, v)
    PMn = pta("tb2mean", "tb2mean", Y, full) if (PTA_RESULTS / "pta_ours_tb2mean_r30_c2_seed42.json").exists() else None
    if PMn:
        for R in RUNS:
            K5 = R // 5
            if K5 >= 2:
                fr = min(PMn, key=lambda x: abs(PMn[x][0][1] - K5))
                if abs(PMn[fr][0][1] - K5) <= 1:
                    put("PTA-IRT ×5, mean", R, [PMn[fr][r][0] for r in range(30)])
    # ---- 动态重跑（≥ 89 次）----
    rows = {}
    for f in glob.glob(str(NR / "dyn_repeat/*.json")):
        for r in json.loads(Path(f).read_text()):
            rows[r["rep"]] = r
    if len(rows) == 30:
        for R in RUNS:
            if str(R) in rows[0]["arms"]["ours"]:
                put("Ours, dynamic reruns", R, [rows[k]["arms"]["ours"][str(R)]["tau"] for k in range(30)])
                put("All 89 tasks, uniform reruns", R, [rows[k]["arms"]["uniform"][str(R)]["tau"] for k in range(30)])
    (NR / "repeated_compare.json").write_text(json.dumps(table, indent=1))
    L = ["| 方法 | " + " | ".join(f"{R} 次" for R in RUNS) + " |", "|---|" + "---|" * len(RUNS)]
    for m, v in table.items():
        L.append(f"| {m} | " + " | ".join(f"{v[R]:.3f}" if R in v else "·" for R in RUNS) + " |")
    s = "\n".join(L); (NR / "repeated_compare.md").write_text(s); print(s)


if __name__ == "__main__":
    main()
