"""实验 7：校准完一个新 agent 之后，预测它在没做过的题上能不能做对。

每次划分、每个新 agent：先自适应地做 K 道题（K = 题库的 10% / 20%），再预测其余 N−K 道题的成败，
用这些题的真实结果评估。所有方法看到的信息相同：已有 agent 的全部结果 + 该新 agent 自己选中的 K 道题。
  ours        我们的方法：收缩 2PL + 最大信息选题（无曝光上限）+ 网格 EAP；预测 = 后验预测概率 ∫P(θ)w(θ)dθ
  fluid       Fluid 官方：irt/fit_irt_model.py 拟合的参数 + evaluation.fluid_benchmarking() 选 K 题并给出 MAP 能力；
              预测 = 其模型在该能力下的成功概率
  agent-rate  只用该 agent 在自己 K 道题上的通过率（对所有未做题给同一个概率，拉普拉斯平滑）
  task-rate   只用每道题在已有 agent 中的通过率（不看新 agent）
指标：AUC、准确率（阈值 0.5）、Brier、对数损失、ECE（10 档）。按划分汇总后取 30 次平均。
Terminal-Bench 2.0 输入为 5 次取多数（与单次对比一致），另报对逐次尝试的 Brier（预测概率 vs 每次尝试的 0/1）。
用法：python predict_unseen.py <tag>；输出 results/predict_unseen_<tag>.json
"""
from budgetcert.paths import RESULTS, DATA, EXTERNAL
import sys, json, os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from budgetcert.core.splits import get_split, n_reps

from budgetcert.core.method_v1 import fit_2pl, P2
from budgetcert.core.fit_auto import fit_cal, AUTO
from budgetcert.core.compare_all import load, ROOT
FB = EXTERNAL / "fluid-benchmarking"
sys.path.insert(0, str(FB))
from fluid_benchmarking import evaluation                       # 官方代码

G = np.linspace(-4, 4, 161)
FR = (0.10, 0.20)


def ours_path(yi, a, b, mu, sd, Kmax):
    used = []; lp = -.5 * ((G - mu) / sd) ** 2
    PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    out = {}; th = mu
    for k in range(1, Kmax + 1):
        P = P2(a, b, th); I = a ** 2 * P * (1 - P); I[used] = -np.inf
        j = int(np.argmax(I)); used.append(j)
        lp = lp + (np.log(PG[:, j]) if yi[j] else np.log(1 - PG[:, j]))
        w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
        out[k] = (list(used), (w[:, None] * PG).sum(0))            # 后验预测概率
    return out


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(y[bins == k].mean() - p[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any())
    return dict(auc=float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"), acc=float(np.mean((p > .5) == y)),
                brier=float(np.mean((p - y) ** 2)), logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), ece=float(ece))


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    rate = None
    if tag == "tb2":
        D = DATA / "indep_tbench2"; S = np.load(D / "successes.npy"); T = np.load(D / "trials.npy"); rate = S / T
    Ks = sorted({max(2, int(round(f * N))) for f in FR})
    MS = ("ours", "fluid", "agent-rate", "task-rate") + (("ours-auc",) if os.environ.get("LAM_AUC") else ())
    res = {K: {m: [] for m in MS} for K in Ks}
    cres = {K: {m: [] for m in MS} for K in Ks}
    att = {K: {m: [] for m in MS} for K in Ks}
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        a, b, th_tr = fit_cal(Y, trn, rep, tag)[:3]                      # 施测用（LAM_SRC 指定时即 λ_cert）
        ap, bp, thp = (a, b, th_tr)
        if os.environ.get("LAM_SPLIT"):                                  # G4：预测另用 λ_pred 重新拟合
            from budgetcert.core.fit_auto import pick_lambda
            from budgetcert.core.method_v10 import fit_2pl_lam
            ap, bp, thp = fit_2pl_lam(Y[trn], pick_lambda(Y, trn, rep, full=full))
        df = pd.read_csv(FB / f"irt/params/{tag.replace(':', '')}_r{rep:02d}.csv", index_col=0)
        F = np.zeros((N, 2)); F[:, 0] = 1.0
        for iid, (fa, fb) in zip(df.index, df[["a", "b"]].to_numpy()):
            F[int(str(iid).split("_")[1])] = (fa, fb)
        start = float(np.mean([evaluation.full_ability(Y[i], F, "map") for i in trn]))
        trate = (Y[trn].sum(0) + .5) / (len(trn) + 1)
        pool = {K: {m: ([], [], []) for m in res[K]} for K in Ks}           # (y, p, 逐次成功率)
        cpool = {K: {m: ([], []) for m in res[K]} for K in Ks}               # S2：两者都没做过的题
        PGp = np.clip(P2(ap[None, :], bp[None, :], G[:, None]), 1e-6, 1 - 1e-6)
        mup, sdp = float(thp.mean()), float(thp.std())
        if os.environ.get("LAM_AUC"):                              # S1：排序另用 λ_auc 重新拟合（施测不变）
            from budgetcert.core.fit_auto import pick_lambda_auc
            from budgetcert.core.method_v10 import fit_2pl_lam as _f
            aa, ba, tha = _f(Y[trn], pick_lambda_auc(Y, trn, rep))
            PGa = np.clip(P2(aa[None, :], ba[None, :], G[:, None]), 1e-6, 1 - 1e-6)
            mua, sda = float(tha.mean()), float(tha.std())
        for i in tst:
            op = ours_path(Y[i], a, b, float(th_tr.mean()), float(th_tr.std()), max(Ks))
            if os.environ.get("LAM_SPLIT"):                            # G4：施测同上，预测改用 λ_pred 的参数
                for K in Ks:
                    used_ = op[K][0]
                    lw = -.5 * ((G - mup) / sdp) ** 2 + sum((np.log(PGp[:, j]) if Y[i, j] else np.log(1 - PGp[:, j])) for j in used_)
                    w_ = np.exp(lw - lw.max()); w_ /= w_.sum()
                    op[K] = (used_, (w_[:, None] * PGp).sum(0))
            ab, items = evaluation.fluid_benchmarking(Y[i], F, start, max(Ks), "map")
            for K in Ks:
                used_o, pred_o = op[K]
                rest_o = np.setdiff1d(np.arange(N), used_o)
                used_f = list(np.asarray(items)[:K]); rest_f = np.setdiff1d(np.arange(N), used_f)
                pf = 1 / (1 + np.exp(-F[:, 0] * (ab[K - 1] - F[:, 1])))
                ar = (Y[i, used_o].sum() + 1) / (K + 2)
                arms = [("ours", rest_o, pred_o), ("fluid", rest_f, pf),
                        ("agent-rate", rest_o, np.full(N, ar)), ("task-rate", rest_o, trate)]
                if os.environ.get("LAM_AUC"):
                    lw = -.5 * ((G - mua) / sda) ** 2 + sum((np.log(PGa[:, j]) if Y[i, j] else np.log(1 - PGa[:, j])) for j in used_o)
                    w_ = np.exp(lw - lw.max()); w_ /= w_.sum()
                    arms.append(("ours-auc", rest_o, (w_[:, None] * PGa).sum(0)))
                if os.environ.get("COMMON"):
                    rest_c = np.setdiff1d(np.arange(N), np.union1d(used_o, used_f))
                    for m, _r, p in arms:
                        cpool[K][m][0].append(Y[i, rest_c]); cpool[K][m][1].append(p[rest_c])
                for m, rest, p in arms:
                    pool[K][m][0].append(Y[i, rest]); pool[K][m][1].append(p[rest])
                    if rate is not None:
                        pool[K][m][2].append(rate[i, rest])
        if os.environ.get("COMMON"):
            for K in Ks:
                for m, (ys, ps) in cpool[K].items():
                    cres[K][m].append(metrics(np.concatenate(ys), np.concatenate(ps)))
        for K in Ks:
            for m, (ys, ps, rs) in pool[K].items():
                y = np.concatenate(ys); p = np.concatenate(ps)
                res[K][m].append(metrics(y, p))
                if rs:
                    r_ = np.concatenate(rs); pc = np.clip(p, 1e-6, 1 - 1e-6)
                    # 对逐次尝试的 Brier：E[(p − Y_attempt)²] = (p − r)² + r(1 − r)
                    att[K][m].append(float(np.mean((pc - r_) ** 2 + r_ * (1 - r_))))
        print(f"{tag} rep {rep}", flush=True)
    out = {str(K): {m: {k: float(np.nanmean([x[k] for x in v])) for k in v[0]} for m, v in res[K].items()} for K in Ks}
    per = {str(K): {m: v for m, v in res[K].items()} for K in Ks}
    if rate is not None:
        for K in Ks:
            for m in att[K]:
                out[str(K)][m]["brier_per_attempt"] = float(np.mean(att[K][m]))
    suffix = ("_v15" if os.environ.get("SEL") == "mae" else "_v14" if os.environ.get("COMMON") else ("_v13" if os.environ.get("LAM_AUC") else "_v12")) if os.environ.get("LAM_SPLIT") else ("_v11" if os.environ.get("LAM_SRC") else "_v10")
    Path(RESULTS / f"predict_unseen{suffix if AUTO else ''}_{tag.replace(':', '')}.json").write_text(json.dumps({"mean": out, "per_split": per,
        "common": {str(K): {m: v for m, v in cres[K].items()} for K in Ks} if os.environ.get("COMMON") else None}))
    for K in Ks:
        print(f"\n{tag} K={K}")
        for m, v in out[str(K)].items():
            print(f"  {m:<11} " + "  ".join(f"{k} {x:.3f}" for k, x in v.items()))


if __name__ == "__main__":
    main(sys.argv[1])
