"""用 ATLAS 官方仓库（github.com/Peiyu-Georgia-Li/ATLAS）的 R 代码跑 ATLAS。

算法部分一行不改，全部调用官方脚本：
  scripts/01_fit_irt.r     mirt 拟合，默认 3PL（官方 run_pipeline.sh 不传 --itemtype，即 3PL）
  scripts/02_wle_scoring.r 分块参数链接合并 + 测试集 WLE 参考分
  scripts/03_atlas_cat.r   catR：首题在 |b - 0| < 0.5 的题里随机选，其后 MFI + randomesque=5，EAP 估计，
                           semTheta <= ε 且已出 >= 30 题即停，最多 500 题
本文件只做四件事（第 4 件是修复官方脚本的一处边界缺陷）：
  1. 在 01/02 的 CONFIGS 表里加一项我们的 benchmark（只含数据路径与分块；分块按官方惯例每块约 105 题，≤110 题为单块）；
  2. 按官方格式写数据 CSV（首列模型名，其后每列一道题，列名 1..N）；
  3. 以 ε=0 运行 03 得到完整出题路径（每步的 θ 与 SE 都由 03 写入 selected_items_0/*.csv），
     再按官方停止规则读出任意 ε 下的结果。随机种子由 03 内部 set.seed(123+i) 固定，
     路径在停止前与 ε 无关，所以这与逐个 ε 运行 03 完全等价。
4. 02_wle_scoring.r 第 64 行 `for (j in 2:length(scores_list))` 在只有一块时越界，改为
     `seq_len(length(scores_list))[-1]`；多块时行为完全不变。
另报一个"去掉 30 题下限"的变体（我们的改动，标明）。
03 会跳过新 agent 里全对或全错的行（其清洗步骤）；这些 agent 按原始通过率放在排名两端，题数记为 0。
划分、真值与 equal_hit*.py 完全相同。用法：atlas_official.py <tag> <rep_from> <rep_to>
"""
from budgetcert.paths import DATA, WORK, EXTERNAL, REPO_LEGACY_ROOT
import os, sys, json, shutil, subprocess, re
import numpy as np
from budgetcert.core.splits import get_split, n_reps      # 随机划分或按时间划分（tag@chrono）
from pathlib import Path
from scipy.stats import kendalltau

ROOT = REPO_LEGACY_ROOT
SRC = EXTERNAL / "ATLAS"   # github.com/Peiyu-Georgia-Li/ATLAS @ c0bc19b (scripts/fetch_external.sh)
RS = (os.environ["BUDGETCERT_R_ENV"] + "/bin/Rscript") if os.environ.get("BUDGETCERT_R_ENV") else "Rscript"
rng = np.random.default_rng(555)


def load(tag):
    tag = tag.split("@")[0]                 # 划分方式后缀（@chrono）不影响数据
    if tag.startswith("hal:"):
        Y = (np.load(DATA / f"hal_matrices/{tag[4:]}_Y.npy") > 0.5).astype(int)
        return Y, Y.mean(1)
    if tag == "tb2x1":                    # 有重复：已有 agent 用 5 次取多数，新 agent 每题只跑 1 次（见 load_new）
        D = DATA / "indep_tbench2"
        P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        return (P > 0.5).astype(float), P.mean(1)
    if tag == "tb2":
        D = DATA / "indep_tbench2"
        P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        return (P > 0.5).astype(int), P.mean(1)
    if tag in ("indep_tbench", "indep_tbench3", "indep_tbench4", "indep_toolathlon") or tag.startswith("rsi_"):    # 事前确认集：多数标签，真值为通过率
        D = DATA / f"{tag}"
        if (D / "successes.npy").exists():
            P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        else:
            P = np.loadtxt(D / "matrix.csv", delimiter=",")
        return (P > 0.5).astype(int), P.mean(1)
    Y = np.loadtxt(DATA / f"{tag}/matrix.csv", delimiter=",").astype(int)
    return Y, Y.mean(1)

def load_new(tag):
    """新 agent 的作答矩阵。只有 tb2x1 与已有 agent 的矩阵不同：每格一次真实尝试（matrix_single.csv，seed 2026 抽取）。"""
    tag = tag.split("@")[0]
    if tag == "tb2x1":
        return np.loadtxt(DATA / "indep_tbench2/matrix_single.csv", delimiter=",").astype(float)
    return None


def write_csv(path, names, M):
    with open(path, "w") as fh:
        fh.write("model," + ",".join(str(j + 1) for j in range(M.shape[1])) + "\n")
        for nm, row in zip(names, M):
            fh.write(nm + "," + ",".join(str(int(v)) for v in row) + "\n")


def run_split(tag, rep):
    Y, full = load(tag); n, N = Y.shape
    trn, tst = get_split(tag, n, rep)
    YN = load_new(tag)
    if YN is not None:
        Y = Y.copy(); Y[tst] = YN[tst]
    W = WORK / f"atlas_work/{tag.replace(':', '')}_r{rep:02d}"
    if (W / "done.json").exists():
        return json.loads((W / "done.json").read_text())
    import os
    try:                                             # 多个队列并行时，同一划分只允许一个进程做
        os.close(os.open(str(W.parent / f"{W.name}.lock"), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return None
    shutil.rmtree(W, ignore_errors=True); (W / "data").mkdir(parents=True)
    shutil.copytree(SRC / "scripts", W / "scripts")
    names = [f"a{i:03d}" for i in range(n)]
    write_csv(W / "data/gaussian_sampled_ours_response_matrix_train_with_scores.csv", [names[i] for i in trn], Y[trn])
    write_csv(W / "data/gaussian_sampled_ours_response_matrix_test.csv", [names[i] for i in tst], Y[tst])
    # 官方 01 的清洗：去掉常数列、常数行；单块的 chunk_end = 1 + 清洗后题数
    Yc = Y[trn][:, Y[trn].min(0) != Y[trn].max(0)]
    Yc = Yc[Yc.min(1) != Yc.max(1)]
    ce = 1 + Yc.shape[1]
    # 分块与官方一致：官方 CONFIGS 每块约 105 题（如 arc: seq(106, 737, by=105), 840），块间由 02 做 mean/sigma 链接。
    # 题数不超过 110 的题库只有一块。
    ends = list(range(106, ce, 105)) + [ce] if ce - 1 > 110 else [ce]
    if len(ends) > 1 and ends[-1] - ends[-2] < 20:              # 末块太小则并入前一块（官方各块 105–112 题）
        ends = ends[:-2] + [ce]
    cv = ", ".join(f"{e}L" for e in ends)
    for f, entry in (("01_fit_irt.r", f'  ours = list(data_file = "data/gaussian_sampled_ours_response_matrix_train_with_scores.csv", chunk_ends = c({cv}), outdir = "ours"),\n'),
                     ("02_wle_scoring.r", f'  ours = list(chunk_ends = c({cv})),\n')):
        s = (W / "scripts" / f).read_text()
        s = s.replace("CONFIGS <- list(\n", "CONFIGS <- list(\n" + entry, 1)
        # 官方 02 的边界缺陷：只有一块参数时 2:length(x) 生成 c(2,1)，越界读取第 2 块。改为 seq_len(...)[-1]，
        # 多块时行为不变。这是唯一一处对官方算法文件的改动。
        s = s.replace("for (j in 2:length(scores_list)) {", "for (j in seq_len(length(scores_list))[-1]) {")
        # 官方 01 在拟合之后、写参数之前调用 mirt::M2 算拟合优度；校准 agent 很少时（SWE-bench Pro 每次划分 10 个）
        # M2 因矩阵不可逆报错并中止，参数因此没写盘。M2 只是诊断输出，不参与拟合、选题或估分；这里让它失败时记
        # 错误信息而不中止。参数、能力、CAT 与 p-IRT 的计算路径一字不改。这是对官方文件的第二处改动（第一处是上面 02 的边界缺陷）。
        s = s.replace("m2           <- M2(model)",
                      "m2           <- tryCatch(M2(model), error = function(e) data.frame(error = conditionMessage(e)))")
        (W / "scripts" / f).write_text(s)
    log = open(W / "r.log", "w")
    env = {"PATH": ((os.environ["BUDGETCERT_R_ENV"] + "/bin:") if os.environ.get("BUDGETCERT_R_ENV") else "") + os.environ.get("PATH", "/usr/bin:/bin"), "OMP_NUM_THREADS": "1"}
    for e in ends:                                                   # 官方 run_pipeline.sh 并行跑各块；这里顺序跑以控制内存
        subprocess.run([RS, "scripts/01_fit_irt.r", "--benchmark=ours", f"--chunk_end={e}"], cwd=W, stdout=log, stderr=log, env=env, check=True)
    subprocess.run([RS, "scripts/02_wle_scoring.r", "--benchmark=ours"], cwd=W, stdout=log, stderr=log, env=env, check=True)
    subprocess.run([RS, "scripts/03_atlas_cat.r", "--benchmark_name=ours", "--se_theta_stop=0", "--n_cores=4"],
                   cwd=W, stdout=log, stderr=log, env=env, check=True)
    import pandas as pd
    paths = {}
    for i in tst:
        f = W / f"ours/atlas_ours_random/selected_items_0/{names[i]}_items.csv"
        if f.exists():
            d = pd.read_csv(f)
            paths[int(i)] = (d["theta"].to_numpy(float), d["se"].to_numpy(float))
    res = {"rep": rep, "tst": [int(i) for i in tst], "paths": {str(k): [v[0].tolist(), v[1].tolist()] for k, v in paths.items()},
           "n_items_bank": int(Yc.shape[1])}
    (W / "done.json").write_text(json.dumps(res))
    for sub in ("data", "ours/atlas_ours_random/selected_items_0"):
        shutil.rmtree(W / sub, ignore_errors=True)          # 省空间，结果已存 done.json
    return res


if __name__ == "__main__":
    tag, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for rep in range(a, b):
        r = run_split(tag, rep)
        if r is None:
            print(f"{tag} rep {rep}: 已由另一进程处理，跳过", flush=True); continue
        print(f"{tag} rep {rep}: {len(r['paths'])}/{len(r['tst'])} agents with ATLAS paths, bank {r['n_items_bank']}", flush=True)
