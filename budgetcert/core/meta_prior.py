"""I1（IMPROVE_PLAN 预注册）：用 model 与脚手架把能力分解，给新 agent 一个信息先验。
借鉴 Agent Psychometrics 的 θ_agent = θ_model + θ_scaffold，但只用来当先验，不改动响应模型本身。

  分解   只在校准 agent 上：θ_i ≈ μ + α_{model(i)} + γ_{scaffold(i)}，one-hot 岭回归，
         岭系数由校准 agent 内部 5 折交叉验证选（网格 0.3–100）。
  先验   新 agent 的 model 与脚手架都在校准集中出现过 → 先验均值 = 预测值、标准差 = 残差标准差；
         否则退回现方法（整批校准 agent 的均值与标准差）。不使用新 agent 的任何作答。
  元数据 data/<tag>/metadata.json 的 model 与 family；HAL 矩阵用 hal_matrices/<name>_meta.json 的 model 与 agent 名前缀。
用法：import meta_prior; meta_prior.load(tag) -> (model_id, scaffold_id) 数组
"""
from budgetcert.paths import DATA, REPO_LEGACY_ROOT
import json, re
import numpy as np
from pathlib import Path

ROOT = REPO_LEGACY_ROOT


def _norm(x):
    if x is None:
        return None
    if isinstance(x, list):
        return x[0] if len(x) == 1 else None      # 多模型 agent：按原文做法排除
    return str(x)


def load(tag):
    """返回 (models, scaffolds)：每个 agent 的模型名与脚手架名，未知为 None。"""
    base = tag.split("@")[0]
    if base.startswith("hal:"):
        d = json.loads((DATA / f"hal_matrices/{base[4:]}_meta.json").read_text())["agents"]
        models = [_norm(a.get("model")) for a in d]
        # 脚手架：agent 名里括号前的部分，例如 "Claude Code (claude-opus-4-1)" -> "Claude Code"
        scaf = [re.split(r"\s*\(", a.get("agent", ""))[0].strip() or None for a in d]
        return np.array(models, dtype=object), np.array(scaf, dtype=object)
    src = {"tb2": "indep_tbench2", "tb2x1": "indep_tbench2"}.get(base, base)
    d = json.loads((DATA / f"{src}/metadata.json").read_text())["agents"]
    models = [_norm(a.get("model")) for a in d]
    scaf = [_norm(a.get("family")) for a in d]
    return np.array(models, dtype=object), np.array(scaf, dtype=object)


def fit_prior(th_cal, models, scaf, trn, seed=0, gate=False, min_support=3, min_r2=0.25):
    """在校准 agent 上拟合 μ + α_model + γ_scaffold，返回 predict(i) -> (先验均值, 先验标准差) 或 None。
    gate=True（I2）：仅当 (i) 该 model 与脚手架在校准集中各出现 ≥ min_support 次，且
    (ii) 分解在校准 agent 上的 5 折交叉验证 R² ≥ min_r2 时才给出先验；否则返回 None（退回整批先验）。"""
    ms = sorted({m for m in models[trn] if m is not None})
    ss = sorted({s for s in scaf[trn] if s is not None})
    mi = {m: k for k, m in enumerate(ms)}; si = {s: k for k, s in enumerate(ss)}
    X = np.zeros((len(trn), len(ms) + len(ss)))
    for r, i in enumerate(trn):
        if models[i] in mi:
            X[r, mi[models[i]]] = 1
        if scaf[i] in si:
            X[r, len(ms) + si[scaf[i]]] = 1
    y = np.asarray(th_cal, dtype=float); mu = float(y.mean()); yc = y - mu
    rng = np.random.default_rng(3000 + seed); order = rng.permutation(len(trn))
    best, bl = 10.0, np.inf
    for lam in (0.3, 1, 3, 10, 30, 100):
        err = []
        for f in range(5):                                     # 5 折交叉验证，只用校准 agent
            te = order[f::5]; tr = np.setdiff1d(order, te)
            if len(tr) < 4:
                continue
            A = X[tr]; w = np.linalg.solve(A.T @ A + lam * np.eye(X.shape[1]), A.T @ yc[tr])
            err.append(float(np.mean((yc[te] - X[te] @ w) ** 2)))
        if err and np.mean(err) < bl:
            bl, best = float(np.mean(err)), lam
    # 交叉验证 R²（闸门条件 ii），用选中的岭系数
    cv_pred = np.zeros(len(trn))
    for f in range(5):
        te = order[f::5]; tr = np.setdiff1d(order, te)
        if len(tr) < 4:
            cv_pred[te] = 0.0; continue
        A = X[tr]; wf = np.linalg.solve(A.T @ A + best * np.eye(X.shape[1]), A.T @ yc[tr])
        cv_pred[te] = X[te] @ wf
    ss_res = float(np.sum((yc - cv_pred) ** 2)); ss_tot = float(np.sum(yc ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    cm = {m: int(np.sum(models[trn] == m)) for m in ms}; cs = {x: int(np.sum(scaf[trn] == x)) for x in ss}
    w = np.linalg.solve(X.T @ X + best * np.eye(X.shape[1]), X.T @ yc)
    resid = yc - X @ w
    sd = float(np.sqrt(max(resid.var(), 1e-4)))

    def predict(i):
        if models[i] not in mi or scaf[i] not in si:
            return None
        if gate and (r2 < min_r2 or cm.get(models[i], 0) < min_support or cs.get(scaf[i], 0) < min_support):
            return None
        x = np.zeros(X.shape[1]); x[mi[models[i]]] = 1; x[len(ms) + si[scaf[i]]] = 1
        return float(mu + x @ w), sd
    return predict, best, sd, r2
