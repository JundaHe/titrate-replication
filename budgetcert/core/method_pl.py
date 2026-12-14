"""K1（IMPROVE_PLAN 预注册）：同一估计方式下的 2PL / 3PL / 4PL。
P = g + (u − g)·σ(a(θ − b))；2PL 即 g=0,u=1；3PL 即 u=1。
拟合：联合最大似然 + 对 a 的收缩（与 method_v10 同一惩罚），g、u 在 logit 尺度上带强先验，避免小池子不可识别。
用法：from method_pl import fit_pl; a,b,g,u,th = fit_pl(Y, form="4pl", lam=10.0)
"""
import numpy as np

# g 往 0 收缩、u 往 1 收缩（概率尺度上的软 L2，尺度 0.05）：边界不受罚，由数据决定是否偏离
PEN_SCALE = 0.05
LG0, LG1, PSD = np.log(1e-3 / (1 - 1e-3)), np.log((1 - 1e-3) / 1e-3), 0.5


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def fit_pl(Yt, form="2pl", lam=10.0, iters=80):
    n, N = Yt.shape
    th = np.log((Yt.mean(1) + 1e-2) / (1 - Yt.mean(1) + 1e-2))
    p = Yt.mean(0).clip(.01, .99); b = -np.log(p / (1 - p)); a = np.ones(N)
    lg = np.full(N, LG0); lu = np.full(N, LG1)
    for it in range(iters):
        g = _sig(lg) if form in ("3pl", "4pl") else np.zeros(N)
        u = _sig(lu) if form == "4pl" else np.ones(N)
        S = _sig(a[None, :] * (th[:, None] - b[None, :]))
        P = (g[None, :] + (u - g)[None, :] * S).clip(1e-6, 1 - 1e-6)
        W = (S * (1 - S)).clip(1e-6); R = (Yt - P) / (P * (1 - P)) * (u - g)[None, :] * W
        th += (R * a[None, :]).sum(1) / ((W * a[None, :] ** 2).sum(1) + 1e-9); th = (th - th.mean()) / (th.std() + 1e-9)
        b -= (R * a[None, :]).sum(0) / ((W * a[None, :] ** 2).sum(0) + 1e-9)
        ga = (R * (th[:, None] - b[None, :])).sum(0) - lam * (a - 1.0)
        a = (a + 0.5 * ga / ((W * (th[:, None] - b[None, :]) ** 2).sum(0) + lam)).clip(0.4, 2.5)
        if form in ("3pl", "4pl") and it % 5 == 4:      # g、u：每题一维网格搜索 + 先验（比梯度步稳）
            Sc = _sig(a[None, :] * (th[:, None] - b[None, :]))
            GG = np.array([0.0, 0.02, 0.05, 0.10, 0.20])
            UU = np.array([1.0, 0.98, 0.95, 0.90, 0.80]) if form == "4pl" else np.array([1.0])
            best = np.full(N, -np.inf); bg = np.zeros(N); bu = np.ones(N)
            for gv in GG:
                for uv in UU:
                    if uv <= gv + 0.05:
                        continue
                    Pv = (gv + (uv - gv) * Sc).clip(1e-6, 1 - 1e-6)
                    ll = (Yt * np.log(Pv) + (1 - Yt) * np.log(1 - Pv)).sum(0)
                    pen = ((gv / PEN_SCALE) ** 2 + ((1.0 - uv) / PEN_SCALE) ** 2) / 2.0
                    v = ll - pen
                    m = v > best
                    best = np.where(m, v, best); bg = np.where(m, gv, bg); bu = np.where(m, uv, bu)
            lg = np.log(np.clip(bg, 1e-3, .5) / (1 - np.clip(bg, 1e-3, .5)))
            lu = np.log(np.clip(bu, .5, 1 - 1e-3) / (1 - np.clip(bu, .5, 1 - 1e-3)))
    return a, b, _sig(lg) if form in ("3pl", "4pl") else np.zeros(N), _sig(lu) if form == "4pl" else np.ones(N), th
