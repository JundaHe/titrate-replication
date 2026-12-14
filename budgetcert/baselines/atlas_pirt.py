"""ATLAS 官方的分数估计（scripts/04_pirt_accuracy.r，p-IRT）：从子集预测全题库通过率。

对每个已完成的划分（atlas_work/<tag>_rXX，官方 01/02 拟合的 3PL 参数已在 ours/ 下）：
  1. 按 atlas_official.py 的格式重建数据 CSV，重跑官方 03（se=0 得完整出题路径，随机种子由其内部 set.seed(123+i) 固定，
     与此前的路径完全相同），这次保留 selected_items；
  2. 对每个预算 K，把每个新 agent 的出题文件截到前 K 道，放进 selected_items_K<K>/，再调用官方 04（--se_theta_stop=K<K>，
     该参数在 04 里只用于拼路径）；
  3. 04 给出的是"清洗后题库"上的通过率（它会删去已有 agent 全对或全错的题）。换算到全题库：
     全题库估计 = (清洗后题数 × p-IRT + 已有 agent 全对的题数) / N（全错的题贡献 0）。这是对其输出的唯一换算，论文写明。
  4. 03 会跳过全对/全错的新 agent，这些 agent 的预测记为其真实通过率（0 或 1），偏向 ATLAS。
用法：python atlas_pirt.py <tag> <rep_from> <rep_to>；输出 atlas_work/<dir>/pirt.json
"""
import os
from budgetcert.paths import WORK
import sys, json, shutil, subprocess
import numpy as np
import pandas as pd
from pathlib import Path
from budgetcert.baselines.atlas_official import load, write_csv, load_new, RS, ROOT
from budgetcert.core.splits import get_split

FR = tuple(float(x) for x in os.environ["PIRT_FR"].split(",")) if os.environ.get("PIRT_FR") else (0.05, 0.10, 0.20, 0.30, 0.50)
OUT = os.environ.get("PIRT_OUT", "pirt.json")   # a denser grid goes to its own file; pirt.json is never overwritten


def run(tag, rep):
    Y, full = load(tag); n, N = Y.shape
    trn, tst = get_split(tag, n, rep)
    YN = load_new(tag)
    if YN is not None:
        Y = Y.copy(); Y[tst] = YN[tst]
    W = WORK / f"atlas_work/{tag.replace(':', '')}_r{rep:02d}"
    if (W / OUT).exists() or not (W / "ours/irt_item_parameters_combined.csv").exists():
        return
    names = [f"a{i:03d}" for i in range(n)]
    (W / "data").mkdir(exist_ok=True)
    write_csv(W / "data/gaussian_sampled_ours_response_matrix_train_with_scores.csv", [names[i] for i in trn], Y[trn])
    write_csv(W / "data/gaussian_sampled_ours_response_matrix_test.csv", [names[i] for i in tst], Y[tst])
    keep = Y[trn].min(0) != Y[trn].max(0)
    allpass = int(((Y[trn].min(0) == 1)).sum())
    env = {"PATH": ((os.environ["BUDGETCERT_R_ENV"] + "/bin:") if os.environ.get("BUDGETCERT_R_ENV") else "") + os.environ.get("PATH", "/usr/bin:/bin"), "OMP_NUM_THREADS": "1"}
    log = open(W / "r_pirt.log", "w")
    sel0 = W / "ours/atlas_ours_random/selected_items_0"
    if not sel0.exists() or not any(sel0.iterdir()):
        subprocess.run([RS, "scripts/03_atlas_cat.r", "--benchmark_name=ours", "--se_theta_stop=0", "--n_cores=2"],
                       cwd=W, stdout=log, stderr=log, env=env, check=True)
    Ks = sorted({max(2, int(round(f * N))) for f in FR})
    out = {"rep": rep, "tst": [int(i) for i in tst], "K": {}}
    for K in Ks:
        d = W / f"ours/atlas_ours_random/selected_items_K{K}"; d.mkdir(exist_ok=True)
        for f in sel0.glob("*_items.csv"):
            pd.read_csv(f).head(K).to_csv(d / f.name, index=False)
        subprocess.run([RS, "scripts/04_pirt_accuracy.r", "--benchmark=ours", f"--se_theta_stop=K{K}"],
                       cwd=W, stdout=log, stderr=log, env=env, check=True)
        r = pd.read_csv(W / f"ours/pirt_accuracy_se_K{K}.csv")
        acc = dict(zip(r.iloc[:, 0].astype(str), r["pirt_accuracy"]))
        pred = []
        for i in tst:
            if names[i] in acc and np.isfinite(acc[names[i]]):
                pred.append(float((keep.sum() * acc[names[i]] + allpass) / N))
            else:
                pred.append(float(full[i]))                       # 被官方清洗跳过的新 agent：记真值（偏向 ATLAS）
        out["K"][str(K)] = {"pred": pred, "truth": full[tst].tolist()}
    (W / OUT).write_text(json.dumps(out))
    shutil.rmtree(W / "data", ignore_errors=True)


if __name__ == "__main__":
    tag, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for rep in range(a, b):
        run(tag, rep); print(f"{tag} rep {rep} pirt done", flush=True)
