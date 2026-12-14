"""v9 候选（IMPROVE_PLAN C4）：题目校准从联合最大似然（JML）改为边际最大似然（MML，Bock–Aitkin EM），
吸收 baseline 的做法：ATLAS 用 mirt 的 MML，Fluid 用带先验的贝叶斯 2PL。我们原有的小池子收缩原样保留为先验：
  a ~ N(1, 1/λ)，λ = 10（与 fit_2pl 的惩罚 10·(a−1)² 同一强度），a 仍截断在 [0.4, 2.5]；
  b ~ N(0, 3²)（弱先验，只为让全对/全错的题有有限的难度）；
  θ ~ N(0, σ²)，σ 在 EM 里估计：收缩先验"a 靠向 1"只在 θ 的尺度与 JML 一致时才有同样含义，所以尺度交给 σ；
  收敛后换算到 θ ~ N(0, 1) 的尺度输出（a·σ, b/σ, θ/σ），选题与预测对这种换算不变。
返回 (a, b, θ_EAP)，接口与 method_v1.fit_2pl 相同。
"""
import numpy as np

GQ = np.linspace(-4, 4, 41)
LPQ = -.5 * GQ ** 2


def fit_2pl_mml(Yt, iters=100, lam=10.0, b_sd=3.0, tol=1e-5):
    n, N = Yt.shape
    p = Yt.mean(0).clip(.02, .98); b = -np.log(p / (1 - p)); a = np.ones(N); sig = 1.0
    for _ in range(iters):
        Q_ = sig * GQ
        P = 1 / (1 + np.exp(-a[None, :] * (Q_[:, None] - b[None, :]))); P = P.clip(1e-9, 1 - 1e-9)       # (Q, N)
        L = Yt @ np.log(P).T + (1 - Yt) @ np.log(1 - P).T + LPQ[None, :]                                  # (n, Q)
        W = np.exp(L - L.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)                             # 后验权重
        nq = W.sum(0); rq = W.T @ Yt                                                                      # (Q,), (Q, N) 期望人数与答对数
        a0, b0, s0 = a.copy(), b.copy(), sig
        for _ in range(3):                                                                                # M 步：每题两参数的牛顿步
            z = Q_[:, None] - b[None, :]
            P = 1 / (1 + np.exp(-a[None, :] * z)); R = rq - nq[:, None] * P; V = nq[:, None] * P * (1 - P)
            ga = (R * z).sum(0) - lam * (a - 1.0); gb = -(a[None, :] * R).sum(0) - b / b_sd ** 2
            haa = -(V * z ** 2).sum(0) - lam; hbb = -(V * a[None, :] ** 2).sum(0) - 1 / b_sd ** 2
            hab = (V * a[None, :] * z).sum(0) - R.sum(0)
            det = haa * hbb - hab ** 2
            ok = det > 1e-8
            da = np.where(ok, -(hbb * ga - hab * gb) / np.where(ok, det, 1), -ga / haa)
            db = np.where(ok, -(haa * gb - hab * ga) / np.where(ok, det, 1), -gb / hbb)
            a = (a + np.clip(da, -.5, .5)).clip(0.4, 2.5); b = b + np.clip(db, -1, 1)
        sig = float(np.sqrt((W @ Q_ ** 2).mean()))                                                     # 能力分布的尺度
        if max(np.abs(a - a0).max(), np.abs(b - b0).max(), abs(sig - s0)) < tol:
            break
    Q_ = sig * GQ
    P = 1 / (1 + np.exp(-a[None, :] * (Q_[:, None] - b[None, :]))); P = P.clip(1e-9, 1 - 1e-9)
    L = Yt @ np.log(P).T + (1 - Yt) @ np.log(1 - P).T + LPQ[None, :]
    W = np.exp(L - L.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)
    return a * sig, b / sig, (W @ Q_) / sig
