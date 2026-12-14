"""主对比：我们的方法 vs 全部 baseline，全部 baseline 的数字都来自其官方代码的输出。

同一套 30 次划分（rng(20000+rep)，75% 已有 agent / 25% 新 agent），同一个真值（全题库通过率，TB2 为五次尝试平均），
同一个指标（Kendall τ-b，随机打破平局）。本文件只读各方法的输出并记账，不实现任何 baseline。

来源：
  ours          results/cert_eval/<tag>_r*.json            （cert_eval.py，我们的方法）
  Fluid 系列    results/fluid_official_<tag>.json         （fluid_official.py 调用 allenai/fluid-benchmarking）
                  fluid        官方 fluid_benchmarking()：MFI 选题 + MAP，按固定 n_max 出题
                  random_acc   官方 random_accuracy()：随机题 + 原始通过率
                  random_irt   官方 random_ability()：随机题 + IRT 能力
  ATLAS         work/atlas_work/<tag>_rXX/done.json     （atlas_official.py 调用 Peiyu-Georgia-Li/ATLAS 的 R 脚本）
                  每个新 agent 的完整出题路径（每步 θ、SE），官方停止规则：已出 ≥ 30 题且 SE ≤ ε
  PTA-IRT       results/pta_ours_<name>_r30_c*_seed42.json （run_pta_ours.py 调用本仓库 pta/ 官方包）

两种比法（不做"事后对齐"：它要看新 agent 的答案来调预算，实际评测时做不到）：
  A 固定预算    每个方法在预算 = 题库的 10/20/30/50% 时的平均 τ（ATLAS、Fluid、PTA-IRT 论文用的指标）
  C 事先定预算  不看新 agent 的答案，方法自己决定每个新 agent 跑多少题；报 30 次划分的达标率与平均题数。
                有官方停止规则的只有 ATLAS（ε 取其论文的 0.1/0.2/0.3）；Fluid、PTA-IRT、随机的官方代码没有这种规则，只出现在 A
"""
from budgetcert.paths import RESULTS, DATA, WORK, PTA_RESULTS, REPO_LEGACY_ROOT
import json, glob, ast, collections
import numpy as np
from budgetcert.core.splits import get_split, n_reps      # 随机划分或按时间划分（tag@chrono）
from pathlib import Path
from scipy.stats import kendalltau

ROOT = REPO_LEGACY_ROOT
NR = RESULTS
TARGETS = (0.75, 0.80, 0.85, 0.90)
FRACS = (0.10, 0.20, 0.30, 0.50)
BENCH = [("tb2", "Terminal-Bench 2.0", "tb2"), ("hal:corebench_hard", "CORE-bench Hard", "corebench_hard"),
         ("hal:taubench_airline", "τ-bench airline", "taubench_airline"),
         ("indep_verified", "SWE-bench Verified", "verified"), ("indep_lite", "SWE-bench Lite", "lite")]
rng = np.random.default_rng(555)
import os
OURS_DIR = os.environ.get("OURS_DIR", "cert_eval_nocap_v11")  # v10：收缩强度自适应（G1）为主方法；旧版为 cert_eval_nocap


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
    if tag in ("indep_tbench", "indep_tbench3", "indep_tbench4") or tag.startswith("rsi_"):    # 事前确认集：多数标签，真值为通过率
        D = DATA / f"{tag}"
        if (D / "successes.npy").exists():
            P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        else:
            P = np.loadtxt(D / "matrix.csv", delimiter=",")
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


def split(n, rep, tag=""):
    return get_split(tag, n, rep)


def ours(tag):
    rows = {}
    for f in glob.glob(str(NR / f"{OURS_DIR}/{tag.replace(':', '')}_r*.json")):
        for r in json.loads(Path(f).read_text()):
            rows[r["rep"]] = r
    return rows if len(rows) == 30 else None


def fluid(tag):
    f = NR / f"fluid_official_{tag.replace(':', '')}.json"
    return json.loads(f.read_text()) if f.exists() else None


def atlas(tag, Y, full):
    n, N = Y.shape
    reps = {}
    for rep in range(30):
        f = WORK / f"atlas_work/{tag.replace(':', '')}_r{rep:02d}/done.json"
        if f.exists():
            reps[rep] = json.loads(f.read_text())
    out = {}
    for rep, d in reps.items():
        tst = d["tst"]; P = d["paths"]
        # 官方清洗会跳过全对/全错的新 agent：按原始通过率放在排名两端；题数按下限（min_items）记，偏向 ATLAS
        def at(i, K=None, eps=None, mn=30):
            if str(i) not in P:
                return (100.0 if Y[i].mean() == 1 else -100.0), (mn if K is None else K)
            th, se = P[str(i)]
            L = len(th)
            if K is not None:
                return th[min(K, L) - 1], min(K, L)
            for t in range(max(mn, 1), L + 1):
                if se[t - 1] <= eps:
                    return th[t - 1], t
            return th[L - 1], L
        res = {"fixed": {}, "stop": {}}
        for f_ in FRACS:
            K = max(2, int(round(f_ * N)))
            res["fixed"][f_] = tau(full[tst], np.array([at(i, K=K)[0] for i in tst]))
        for mn in (30,):
            for e in (0.3, 0.2, 0.1):
                v = [at(i, eps=e, mn=mn) for i in tst]
                res["stop"][(mn, e)] = (tau(full[tst], np.array([x[0] for x in v])), float(np.mean([x[1] for x in v])))
        out[rep] = res
    return out


def atlas_paths(tag, Y):
    """ATLAS 官方出题路径：rep -> {tst, at(i, K=None, eps=None, mn=30) -> (θ, 题数)}。
    官方清洗跳过全对/全错的新 agent：按原始通过率放在排名两端，题数按下限记（偏向 ATLAS）。"""
    out = {}
    for rep in range(30):
        f = WORK / f"atlas_work/{tag.replace(':', '')}_r{rep:02d}/done.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text()); P = d["paths"]

        def at(i, K=None, eps=None, mn=30, P=P):
            if str(i) not in P:
                return (100.0 if Y[i].mean() == 1 else -100.0), (mn if K is None else K)
            th, se = P[str(i)]; L = len(th)
            if K is not None:
                return th[min(K, L) - 1], min(K, L)
            for t in range(max(mn, 1), L + 1):
                if se[t - 1] <= eps:
                    return th[t - 1], t
            return th[L - 1], L
        out[rep] = {"tst": d["tst"], "at": at}
    return out


def pta(name, tag, Y, full):
    n = Y.shape[0]
    if tag.startswith("indep_"):
        ags = json.loads((DATA / f"{tag}/metadata.json").read_text())["agents"]
        fid = {a["folder"]: i for i, a in enumerate(ags)}
    else:
        fid = {f"a{i:03d}": i for i in range(n)}
    per = collections.defaultdict(dict)          # frac -> rep -> (tau, items)
    for c in range(3):
        f = PTA_RESULTS / f"pta_ours_{name}_r30_c{c}_seed42.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        for fo in d["folds"]:
            rep = int(fo["fold"])
            fj = json.loads((DATA / f"folds/ours_{name}_r30_c{c}/fold_{rep:02d}.json").read_text())
            tm = fj["test_models"]; tm = ast.literal_eval(tm) if isinstance(tm, str) else tm
            idx = np.array([fid[x["folder"]] for x in tm])
            assert sorted(idx.tolist()) == sorted(split(n, rep)[1].tolist())
            for e in fo["results"][0]["by_calib_frac"]:
                per[round(e["calib_frac"], 3)][rep] = (tau(full[idx], np.array(e["pred_full"])), e["n_calib_items"])
    return per


def main():
    table = []
    for tag, label, name in BENCH:
        Y, full = load(tag); n, N = Y.shape
        O, F, A, P = ours(tag), fluid(tag), atlas(tag, Y, full), pta(name, tag, Y, full)
        row = dict(bench=label, n=n, N=N, n_cal=int(.75 * n), n_new=n - int(.75 * n),
                   status=dict(ours=O is not None, fluid=F is not None, atlas=len(A), pta=P is not None))
        # ---- A 固定预算 ----
        fx = collections.defaultdict(dict)
        for f_ in FRACS:
            K = max(2, int(round(f_ * N)))
            if O:
                fx["Ours (adaptive, no stop)"][f_] = float(np.nanmean([O[r]["obs_tau"][K - 1] for r in O]))
            if F:
                Kf = min(F["ks"], key=lambda k: abs(k - K))
                for m, lab in (("random_acc", "Random (pass rate)"), ("random_irt", "Random (IRT ability)"), ("fluid", "Fluid")):
                    fx[lab][f_] = float(np.nanmean(F["tau"][f"{m}|{Kf}"]))
            if len(A) == 30:
                fx["ATLAS"][f_] = float(np.nanmean([A[r]["fixed"][f_] for r in A]))
            if P:
                fr = min(P, key=lambda x: abs(x - f_))
                fx["PTA-IRT"][f_] = float(np.nanmean([P[fr][r][0] for r in P[fr]]))
        row["fixed"] = fx
        # ---- C 事先定预算 ----
        df = {}
        for tgt in TARGETS:
            d_ = {}
            if O:
                T = [O[r]["targets"][str(tgt)] for r in sorted(O)]
                for arm in ("cert_cal", "cert_mult"):
                    d_[f"Ours ({'margin' if arm == 'cert_cal' else 'multiplier'})"] = (
                        float(np.mean([t[arm][0] for t in T])), float(np.mean([t[arm][1] for t in T])))
            if len(A) == 30:
                for e in (0.3, 0.2, 0.1):
                    d_[f"ATLAS ε={e}"] = (float(np.mean([A[r]["stop"][(30, e)][0] >= tgt for r in A])),
                                          float(np.mean([A[r]["stop"][(30, e)][1] for r in A])))
            df[tgt] = d_
        row["default"] = df
        table.append(row)
    return table


def fmt(table):
    L = []
    for r in table:
        st = r["status"]
        L.append(f"\n## {r['bench']}  （{r['n']} agents × {r['N']} 题；已有 {r['n_cal']} / 新 {r['n_new']}）"
                 f"  完成情况：ours={'✓' if st['ours'] else '…'} Fluid={'✓' if st['fluid'] else '…'} "
                 f"ATLAS={st['atlas']}/30 PTA={'✓' if st['pta'] else '…'}")
        L.append("\n**A 固定预算的平均 τ**\n\n| 方法 | " + " | ".join(f"{int(f*100)}%" for f in FRACS) + " |\n|---|" + "---|" * len(FRACS))
        for m, v in r["fixed"].items():
            L.append(f"| {m} | " + " | ".join(f"{v[f]:.3f}" if f in v else "…" for f in FRACS) + " |")
        L.append("\n**C 事先定预算（不看新 agent 答案）：达标率 / 平均题数**\n\n| 方法 | " +
                 " | ".join(f"τ*={t}" for t in TARGETS) + " |\n|---|" + "---|" * len(TARGETS))
        meths = list(dict.fromkeys(k for t in TARGETS for k in r["default"][t]))
        for m in meths:
            L.append(f"| {m} | " + " | ".join(f"{r['default'][t][m][0]:.2f} / {r['default'][t][m][1]:.1f}"
                                              if m in r["default"][t] else "…" for t in TARGETS) + " |")
    return "\n".join(L)


if __name__ == "__main__":
    T = main()
    (NR / "compare_all.json").write_text(json.dumps(T, indent=1, default=str))
    s = fmt(T)
    (NR / "compare_all.md").write_text(s)
    print(s)
