"""G1（IMPROVE_PLAN 预注册）：收缩强度 λ 随校准池大小自适应。
method_v1.fit_2pl 的惩罚固定为 10·(a−1)²；这里把 λ 作为参数，并由校准 agent 内部选出。
"""
import numpy as np


def fit_2pl_lam(Yt, lam=10.0, iters=60):
    n, N = Yt.shape
    th = np.log((Yt.mean(1) + 1e-2) / (1 - Yt.mean(1) + 1e-2)); p = Yt.mean(0).clip(.01, .99)
    b = -np.log(p / (1 - p)); a = np.ones(N)
    for _ in range(iters):
        z = a[None, :] * (th[:, None] - b[None, :]); P = 1 / (1 + np.exp(-z)); W = (P * (1 - P)).clip(1e-3)
        th += ((Yt - P) * a[None, :]).sum(1) / ((W * a[None, :] ** 2).sum(1)); th = (th - th.mean()) / th.std()
        b -= ((Yt - P) * a[None, :]).sum(0) / ((W * a[None, :] ** 2).sum(0))
        a += 0.5 * (((Yt - P) * (th[:, None] - b[None, :])).sum(0) - lam * (a - 1.0)) / ((W * (th[:, None] - b[None, :]) ** 2).sum(0) + lam)
        a = a.clip(0.4, 2.5)
    return a, b, th
