"""tinyBenchmarks 基线，全部调用作者 repo 的代码（data/external/tinyBenchmarks/tutorials）。
协议与 tutorials 的三个 notebook 完全一致：
  1) 维度选择：校准 agent 里每第 5 个作验证，其余训练；D ∈ {5, 10}，py-irt multidim_2pl，
     hierarchical 先验，lr = 0.1，epochs = 2000（py-irt 与作者的默认值）；
     验证误差 = 用偶数号题估能力、在奇数号题上预测通过率与真值的平均绝对差（training_irt.ipynb 的公式）。
  2) 用选中的 D 在全部校准 agent 上重训；锚点 = 对"题 × 校准 agent 正确矩阵"做 KMeans（clustering='correct.'），
     取离质心最近的题，权重为簇内题数占比（anchor_points.ipynb）。
  3) 三个估计器（estimating_performance.ipynb / evaluate()）：
     irt   = 锚点的加权平均
     pirt  = λ_p · 锚点实测均值 + (1 − λ_p) · 未见题的 IRT 预测均值，λ_p = 锚点数 / 题数
     gpirt = λ · irt + (1 − λ) · pirt，λ = get_lambda(b, v / (4·锚点数)) = b²/(v + b²)，b 为上面的验证误差
若作者的训练在某个划分上报错（2000 轮在小池子上会数值发散），记为失败；同时跑一个统一的稳定化变体
（epochs = 300，对所有 benchmark 同一设定），两者都汇报。
用法：PATH 含 envs-tinybench；envs-tinybench/bin/python tiny_official.py <tag> [epochs]
输出 results/tiny/<tag>.json（epochs=2000）或 results/tiny/<tag>_e300.json
"""
from budgetcert.paths import RESULTS, WORK, EXTERNAL, REPO_LEGACY_ROOT
import sys, json, os
import numpy as np
from pathlib import Path

ROOT = REPO_LEGACY_ROOT
TB = EXTERNAL / "tinyBenchmarks/tutorials"
sys.path.insert(0, str(TB))
os.environ["PATH"] = ((os.environ["BUDGETCERT_TINY_ENV"] + "/bin:") if os.environ.get("BUDGETCERT_TINY_ENV") else "") + os.environ.get("PATH", "")
os.chdir(TB)
import irt as TIRT
from utils import item_curve
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import pairwise_distances

WORK = WORK / "tiny_work"
DS = (5, 10)
LR = 0.1


def get_lambda(b, v):
    return (b ** 2) / (v + (b ** 2))


def train(ds_path, mdl, D, epochs):
    """调用作者的 train_irt_model；返回是否成功（发散时 py-irt 抛错、不落盘）。"""
    for f in ("best_parameters.json", "parameters.json"):
        p = Path(mdl) / f
        if p.exists():
            p.unlink()
    TIRT.train_irt_model(ds_path, mdl if mdl.endswith("/") else mdl + "/", D, LR, epochs, "cpu")
    return (Path(mdl) / "best_parameters.json").exists()


def anchors(Y_train, K, seed=42):
    X = Y_train.T
    w = np.ones(X.shape[0]) / X.shape[0]
    km = KMeans(n_clusters=K, n_init="auto", random_state=seed).fit(X, sample_weight=w)
    pts = pairwise_distances(km.cluster_centers_, X, metric="euclidean").argmin(axis=1)
    wts = np.array([np.sum(w[km.labels_ == c]) for c in range(K)])
    return pts, wts / wts.sum()


def main(tag, epochs=2000):
    from budgetcert.core.compare_all import load
    from budgetcert.core.splits import get_split, n_reps
    Y, full = load(tag); n, N = Y.shape
    Ks = sorted({max(2, int(round(f * N))) for f in (0.10, 0.20)})
    WORK.mkdir(exist_ok=True)
    base = f"{tag.replace(':', '')}_e{epochs}"
    rows, fails = [], 0
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        Yt = Y[trn]
        val = list(range(0, len(trn), 5)); tr2 = [i for i in range(len(trn)) if i not in val]
        seen = list(range(0, N, 2)); unseen = list(range(1, N, 2))
        ds_v = str(WORK / f"{base}_r{rep:02d}_val.jsonlines")
        TIRT.create_irt_dataset(Yt[tr2], ds_v)
        errs = {}
        for D in DS:
            mdl = str(WORK / f"{base}_r{rep:02d}_val_D{D}")
            if not train(ds_v, mdl, D, epochs):
                continue
            A, B, _ = TIRT.load_irt_parameters(mdl + "/")
            e = []
            for j in val:
                th = TIRT.estimate_ability_parameters(Yt[j][seen], A[:, :, seen], B[:, :, seen])
                e.append(abs(item_curve(th, A, B)[0, unseen].mean() - Yt[j][unseen].mean()))
            errs[D] = float(np.mean(e))
        if not errs:
            fails += 1
            print(f"tiny {tag} rep {rep}: 作者的训练在两个维度上都失败", flush=True)
            continue
        D = min(errs, key=errs.get); b = errs[D]
        ds = str(WORK / f"{base}_r{rep:02d}.jsonlines")
        TIRT.create_irt_dataset(Yt, ds)
        mdl = str(WORK / f"{base}_r{rep:02d}_model")
        if not train(ds, mdl, D, epochs):
            fails += 1
            print(f"tiny {tag} rep {rep}: 最终训练失败（D={D}）", flush=True)
            continue
        A, B, _ = TIRT.load_irt_parameters(mdl + "/")
        v = float(np.var(Yt, axis=1).mean())
        rec = {"rep": rep, "D": D, "val_err": b, "K": {}}
        for K in Ks:
            pts, wts = anchors(Yt, K)
            uns = np.setdiff1d(np.arange(N), pts)
            lam_p = len(pts) / N
            lam = get_lambda(b, v / (4 * K))
            e_i, e_p, e_g = [], [], []
            for i in tst:
                th = TIRT.estimate_ability_parameters(Y[i][pts], A[:, :, pts], B[:, :, pts])
                p_all = item_curve(th, A, B)[0]
                irt = float((Y[i, pts] * wts).sum())
                pirt = float(lam_p * Y[i, pts].mean() + (1 - lam_p) * p_all[uns].mean())
                e_i.append(irt); e_p.append(pirt); e_g.append(float(lam * irt + (1 - lam) * pirt))
            t = full[tst]
            rec["K"][str(K)] = {"lambda": lam, "truth": [float(x) for x in t]}
            for m, vv in (("irt", e_i), ("pirt", e_p), ("gpirt", e_g)):
                rec["K"][str(K)][m] = dict(mae=float(np.mean(np.abs(np.array(vv) - t))), est=[float(x) for x in vv])
        rows.append(rec)
        c = rec["K"][str(Ks[0])]
        print(f"tiny {tag} rep {rep}: D={D} K={Ks[0]} MAE irt {c['irt']['mae']*100:.2f} "
              f"pirt {c['pirt']['mae']*100:.2f} gpirt {c['gpirt']['mae']*100:.2f}", flush=True)
    d = RESULTS / "tiny"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{base}.json").write_text(json.dumps({"Ks": Ks, "rows": rows, "fails": fails, "n_reps": n_reps(tag)}))
    print(f"\n{tag}（epochs={epochs}）：失败 {fails}/{n_reps(tag)} 个划分")
    for K in Ks:
        for m in ("irt", "pirt", "gpirt"):
            if rows:
                print(f"  K={K} {m}: MAE {np.mean([r['K'][str(K)][m]['mae'] for r in rows])*100:.2f} 点")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
