"""用 Fluid Benchmarking 官方仓库（allenai/fluid-benchmarking，vendored 于 data/external/fluid-benchmarking）的代码跑 Fluid。

调用的全部是官方函数，本文件只做数据格式转换与结果记账：
  拟合 IRT     irt/fit_irt_model.py（py-irt，2PL，hierarchical 先验，1000 epochs，--device cpu）
  选题与估计   fluid_benchmarking.evaluation.fluid_benchmarking(responses, irt, start_ability, n_max, "map")
  起点能力     与官方 run_experiments.py 相同：参照人群能力均值；我们的参照人群 = 已有 agent
               （其能力用官方 evaluation.full_ability 估）
  随机基线     官方 evaluation.random_accuracy（随机子集原始正确率）与 evaluation.random_ability（随机子集 + IRT）
  停止规则     官方代码没有实现，因此不跑（只用官方代码的结果）。Fluid 只按固定 n_max 出题。
划分、真值与 equal_hit*.py 完全相同（种子 20000+rep，75/25 按 agent 划分）。
用法：fluid_official.py <tag>   tag ∈ tb2 hal:corebench_hard hal:taubench_airline indep_verified indep_lite
"""
from budgetcert.paths import RESULTS, DATA, WORK, EXTERNAL, REPO_LEGACY_ROOT
import os, sys, json, subprocess, collections, time
import numpy as np
from budgetcert.core.splits import get_split, n_reps      # 随机划分或按时间划分（tag@chrono）
from pathlib import Path
from scipy.stats import kendalltau

ROOT = REPO_LEGACY_ROOT
FB = EXTERNAL / "fluid-benchmarking"
sys.path.insert(0, str(FB))
from fluid_benchmarking import evaluation                     # 官方代码

REPS = 30
TG = (0.75, 0.80, 0.85, 0.90)
rng = np.random.default_rng(555)
PY = os.environ.get("BUDGETCERT_FLUID_PY", sys.executable)   # env with py-irt


def load(tag):
    tag = tag.split("@")[0]                 # 划分方式后缀（@chrono）不影响数据
    if tag.startswith("hal:"):
        Y = (np.load(DATA / f"hal_matrices/{tag[4:]}_Y.npy") > 0.5).astype(float)
        return Y, Y.mean(1)
    if tag == "tb2x1":                    # 有重复：已有 agent 用 5 次取多数，新 agent 每题只跑 1 次（见 load_new）
        D = DATA / "indep_tbench2"
        P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        return (P > 0.5).astype(float), P.mean(1)
    if tag == "tb2":
        D = DATA / "indep_tbench2"
        P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        return (P > 0.5).astype(float), P.mean(1)
    if tag in ("indep_tbench", "indep_tbench3", "indep_tbench4", "indep_toolathlon") or tag.startswith("rsi_"):    # 事前确认集：与 TB 2.0 同一口径（多数标签，真值为通过率）
        D = DATA / f"{tag}"
        if (D / "successes.npy").exists():
            P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        else:
            P = np.loadtxt(D / "matrix.csv", delimiter=",")          # TB 1.0 只存了通过率矩阵
        return (P > 0.5).astype(float), P.mean(1)
    Y = np.loadtxt(DATA / f"{tag}/matrix.csv", delimiter=",")
    return Y, Y.mean(1)

def load_new(tag):
    """新 agent 的作答矩阵。只有 tb2x1 与已有 agent 的矩阵不同：每格一次真实尝试（matrix_single.csv，seed 2026 抽取）。"""
    tag = tag.split("@")[0]
    if tag == "tb2x1":
        return np.loadtxt(DATA / "indep_tbench2/matrix_single.csv", delimiter=",").astype(float)
    return None


def tau(t, p, J=12):
    return float(np.mean([kendalltau(t, p + rng.normal(0, 1e-9, len(p)))[0] for _ in range(J)])) if np.std(p) else np.nan


def fit_official(Yc, name):
    """用官方 fit_irt_model.py 拟合 2PL；输出在官方仓库的 irt/params/<stem>.csv。"""
    work = WORK / "fluid_work"; work.mkdir(exist_ok=True)
    inp = work / f"{name}.jsonl"
    import pandas as pd
    if not (FB / f"irt/params/{name}.csv").exists() or os.environ.get("FLUID_REFIT"):   # the official fit is deterministic; reuse it
        with inp.open("w") as fh:
            for i, row in enumerate(Yc):
                fh.write(json.dumps({"subject_id": f"s{i}", "responses": {f"item_{j}": int(v) for j, v in enumerate(row)}}) + "\n")
        subprocess.run([PY, str(FB / "irt/fit_irt_model.py"), "--input_path", str(inp), "--device", "cpu"],
                       check=True, cwd=str(FB / "irt"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "4"})
    df = pd.read_csv(FB / f"irt/params/{name}.csv", index_col=0)
    irt = np.zeros((Yc.shape[1], 2)); irt[:, 0] = 1.0                 # 未出现的题：a=1,b=0（实际上所有题都会出现）
    for iid, (a, b) in zip(df.index, df[["a", "b"]].to_numpy()):
        irt[int(str(iid).split("_")[1])] = (a, b)
    return irt


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    YN = load_new(tag)
    label0 = {"tb2x1": "Terminal-Bench 2.0 (new agents: one attempt per task)", "tb2": "Terminal-Bench 2.0", "hal:corebench_hard": "CORE-bench Hard", "hal:taubench_airline": "tau-bench airline",
             "indep_verified": "SWE-bench Verified", "indep_lite": "SWE-bench Lite", "indep_pro14": "SWE-bench Pro",
             "indep_full": "SWE-bench Full", "indep_tbench": "Terminal-Bench 1.0",
             "indep_tbench3": "Terminal-Bench 3.0", "indep_tbench4": "Terminal-Bench 4.0"}
    label = label0.get(tag.split("@")[0], tag.split("@")[0]) + (" (chronological)" if "@chrono" in tag else "")
    KS = sorted({k for k in (2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 24, 27, 30, 35, 40, 45, 50, 60, 70, 80, 89, 100,
                             120, 150, 200, 250, 300, 400, 500) if k <= N} | {N}
                | {max(2, int(round(f * N))) for f in (0.1, 0.2, 0.3, 0.5)})      # 10/20/30/50% 预算点
    per = collections.defaultdict(list)          # (method, K) -> [tau per split]
    # Per-split predictions at every K, so that MAE, Kendall τ and Spearman ρ can all be computed from the same
    # quantity (added 2026-09-13 for the main table).  "ability" is Fluid's MAP ability; "score" is the predicted
    # full-bank pass rate from Fluid's own item parameters: observed outcomes on the administered tasks plus the 2PL
    # probability on the rest, which is how the IRT baselines of PTA-IRT are scored.
    est = {"truth": [], "ability": collections.defaultdict(list), "score": collections.defaultdict(list)}
    t0 = time.time()
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        Yr = Y.copy()
        if YN is not None:
            Yr[tst] = YN[tst]
        irt = fit_official(Yr[trn], f"{tag.replace(':', '')}_r{rep:02d}")
        th_cal = np.array([evaluation.full_ability(Yr[i], irt, "map") for i in trn])
        start = float(np.mean(th_cal))
        paths = []
        for i in tst:
            ab, items = evaluation.fluid_benchmarking(Yr[i], irt, start, N, "map")
            paths.append((np.array(ab), np.array(items)))
        g = np.random.default_rng(90000 + rep); perm = g.permutation(N)
        est["truth"].append([float(x) for x in full[tst]])
        for K in KS:
            ab_K = np.array([p[0][K - 1] for p in paths])
            sc_K = []
            for (ab, items), i in zip(paths, tst):
                run = items[:K].astype(int); rest = np.setdiff1d(np.arange(N), run)
                pr = 1 / (1 + np.exp(-irt[rest, 0] * (ab[K - 1] - irt[rest, 1])))
                sc_K.append(float((Yr[i][run].sum() + pr.sum()) / N))
            est["ability"][str(K)].append([float(x) for x in ab_K]); est["score"][str(K)].append(sc_K)
            per[("fluid", K)].append(tau(full[tst], ab_K))
            per[("random_acc", K)].append(tau(full[tst], np.array([evaluation.random_accuracy(Yr[i], perm[:K]) for i in tst])))
            per[("random_irt", K)].append(tau(full[tst], np.array([evaluation.random_ability(Yr[i], irt, perm[:K], "map") for i in tst])))
        if rep % 5 == 4:
            print(f"  {rep+1}/{n_reps(tag)} ({time.time()-t0:.0f}s)", flush=True)

    out = dict(bench=label, n_agents=n, n_items=N, ks=KS,
               tau={f"{m}|{K}": per[(m, K)] for (m, K) in per},
               est={"truth": est["truth"], "ability": dict(est["ability"]), "score": dict(est["score"])})
    Path(RESULTS / f"fluid_official_{tag.replace(':', '')}.json").write_text(json.dumps(out))
    print(f"\n{label}: {n} agents × {N} items")
    for m in ("fluid", "random_acc", "random_irt"):
        print(f"  {m:<11}" + "".join(f" K{K}={np.nanmean(per[(m, K)]):.3f}" for K in KS if K in (5, 10, 20, 40) or K == N))
    for t in TG:
        for m in ("fluid", "random_acc", "random_irt"):
            k = next((K for K in KS if all(x >= t for x in per[(m, K)])), None)
            print(f"  30/30 @τ{t} {m:<11}: {k if k else '✗'}")


main(sys.argv[1])
