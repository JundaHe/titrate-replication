"""统一入口：收缩强度 λ 由校准 agent 内部选（G1，2026-09-12 采纳）。
λ ∈ {1,3,10,30,100}；内部随机切 3 次（75/25，rng 7000+10·rep+j），在 A 上以各 λ 拟合，对 B 走同样的自适应施测到 K，
取未做题预测对数损失最小的 λ；再用该 λ 在全部校准 agent 上拟合。K 默认取题库的 10%。
环境变量 LAMBDA_AUTO=0 可退回固定 λ=10（旧版本），便于对照。
"""
from budgetcert.paths import RESULTS
import os
import numpy as np
from budgetcert.core.method_v1 import P2
from budgetcert.core.method_v10 import fit_2pl_lam

LAMS = (1.0, 3.0, 10.0, 30.0, 100.0)
AUTO = os.environ.get("LAMBDA_AUTO", "1") != "0"
LAM_SRC = os.environ.get("LAM_SRC", "")      # 若指定，λ 直接取自该结果目录里同一 (tag, rep) 的记录（证书选出的 λ）
G = np.linspace(-4, 4, 161)


def _path_pred(yi, a, b, mu, sd, K, PG, N):
    used = []; lp = -.5 * ((G - mu) / sd) ** 2; th = mu
    for _ in range(K):
        P = P2(a, b, th); I = a ** 2 * P * (1 - P); I[used] = -np.inf
        j = int(np.argmax(I)); used.append(j)
        lp = lp + (np.log(PG[:, j]) if yi[j] else np.log(1 - PG[:, j]))
        w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
    return used, (np.exp(lp - lp.max()) / np.exp(lp - lp.max()).sum())[:, None].T @ PG


FOLDS = int(os.environ.get("FOLDS", "3"))   # E5：内部验证折数
SEL = os.environ.get("SEL", "logloss")       # E3：mae = 按内部留出 agent 的全库分数 MAE 选 λ_pred


def pick_lambda(Y, trn, rep, K=None, full=None):
    """内部验证选 λ。判据默认是未做题预测的对数损失；SEL=mae 时改为全库分数的 MAE（E3）。"""
    N = Y.shape[1]; K = K or max(4, round(.1 * N)); tot = {l: [] for l in LAMS}
    if full is None:
        full = Y.mean(1)
    for j in range(FOLDS):
        q = np.random.default_rng(7000 + 10 * rep + j).permutation(len(trn)); nB = max(3, len(trn) // 4)
        A, B = trn[q[nB:]], trn[q[:nB]]
        if len(A) < 4:
            return 10.0
        for l in LAMS:
            a, b, th = fit_2pl_lam(Y[A], l)
            PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
            mu, sd = float(th.mean()), float(th.std())
            for i in B:
                used, pp = _path_pred(Y[i], a, b, mu, sd, K, PG, N)
                rest = np.setdiff1d(np.arange(N), used)
                if SEL == "mae":                       # E3：按要报告的量（全库分数）选
                    est = (Y[i, used].sum() + pp[0][rest].sum()) / N
                    tot[l].append(float(abs(est - full[i])))
                else:
                    pr = np.clip(pp[0][rest], 1e-6, 1 - 1e-6); y = Y[i, rest]
                    tot[l].append(float(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr))))
    return min(LAMS, key=lambda l: np.mean(tot[l]))


def pick_lambda_auc(Y, trn, rep, K=None):
    """S1：同一批内部切分，但以未做题预测的 AUC 最大来选 λ（服务"题与题之间的排序"）。"""
    from sklearn.metrics import roc_auc_score
    N = Y.shape[1]; K = K or max(4, round(.1 * N)); tot = {l: [] for l in LAMS}
    for j in range(FOLDS):
        q = np.random.default_rng(7000 + 10 * rep + j).permutation(len(trn)); nB = max(3, len(trn) // 4)
        A, B = trn[q[nB:]], trn[q[:nB]]
        if len(A) < 4:
            return 10.0
        for l in LAMS:
            a, b, th = fit_2pl_lam(Y[A], l)
            PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
            mu, sd = float(th.mean()), float(th.std())
            ys, ps = [], []
            for i in B:
                used, pp = _path_pred(Y[i], a, b, mu, sd, K, PG, N)
                rest = np.setdiff1d(np.arange(N), used)
                ys.append(Y[i, rest]); ps.append(pp[0][rest])
            y = np.concatenate(ys); p = np.concatenate(ps)
            tot[l].append(float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else 0.5)
    return max(LAMS, key=lambda l: np.mean(tot[l]))


def lam_from(tag, rep):
    """读取 cert_eval 保存的 λ（G3：证书自己的内部验证选出的）。"""
    import json, glob
    from pathlib import Path as _P
    for f in glob.glob(str(_P(RESULTS) / LAM_SRC / f"{tag.replace(':', '')}_r*.json")):
        for r in json.loads(_P(f).read_text()):
            if r["rep"] == rep and "lam" in r:
                return float(r["lam"])
    return None


def fit_cal(Y, trn, rep, tag=None):
    """返回 (a, b, θ, λ)：λ 自适应（默认）、取自证书（LAM_SRC）或固定 10。"""
    lam = None
    if LAM_SRC and tag:
        lam = lam_from(tag, rep)
    if lam is None:
        lam = pick_lambda(Y, trn, rep) if AUTO else 10.0
    a, b, th = fit_2pl_lam(Y[trn], lam)
    return a, b, th, lam
