"""第 1 步：认识重跑的 IRT 能不能比标准 IRT 更准地预测"再跑一次会怎样"。

模型（我们的）：
    logit p_ij = a_j (θ_i − b_j) + ε_ij,   ε_ij ~ N(0, σ_j²)      每个 agent×题 一个"对不对路"随机项
    每次运行 y_ijr ~ Bernoulli(p_ij)，同一格的多次运行共享 p_ij，所以彼此相关
    σ_j 越大，这道题上"agent 与题的交互"越强，重跑越一致（格内相关越高）
对照：
    2PL-indep   标准 2PL，把同一格的每次运行当成独立证据（σ_j = 0）
    task-rate   只用题目通过率，不看 agent
协议（与主实验同一套划分）：rng(20000+rep) 打乱 agent，75% 已有 agent 用全部尝试拟合题目参数；
    25% 新 agent：每格先"跑一次"（从该格的真实记录里不放回抽一条），只用这一次估能力；
    然后预测该格剩下的真实记录。指标：每条留出记录的平均对数似然、Brier，以及
    P(第二次过 | 第一次过)、P(第二次过 | 第一次挂) 的预测值与实测值。
用法：~/envs-ptacpu/bin/python repeat_irt.py <rep_from> <rep_to>
"""
from budgetcert.paths import RESULTS, DATA, REPO_LEGACY_ROOT
import sys, json, math
import numpy as np
import torch
from pathlib import Path

torch.set_num_threads(1)
ROOT = REPO_LEGACY_ROOT
import os as _os
SIGMA_MODE = _os.environ.get("SIGMA", "per_task")     # P5：shared = 每题 σ 换成均值
SIG_PRIOR = float(_os.environ.get("SIG_PRIOR", "3"))   # σ_j 的半正态先验尺度（敏感性分析用；默认 3 与论文一致）
OUT = RESULTS / ("repeat_irt" + ("_sharedsigma" if SIGMA_MODE == "shared" else "")); OUT.mkdir(parents=True, exist_ok=True)
REPEAT_TAG = _os.environ.get("REPEAT_TAG", "indep_tbench2")   # Toolathlon reuses the same code
S = np.load(DATA / f"{REPEAT_TAG}/successes.npy").astype(int)
T = np.load(DATA / f"{REPEAT_TAG}/trials.npy").astype(int)
n, N = S.shape
GH_X, GH_W = np.polynomial.hermite.hermgauss(21)
GX = torch.tensor(GH_X * math.sqrt(2.0)); LGW = torch.tensor(np.log(GH_W / math.sqrt(math.pi)))


def cell_ll(eta, sig, s, t):
    """边际对数似然 log ∫ p^s (1-p)^(t-s) N(ε;0,σ²) dε，高斯-埃尔米特求积。eta,sig,s,t 形状相同。"""
    z = eta[..., None] + sig[..., None] * GX                      # (..., 21)
    lp, lq = torch.nn.functional.logsigmoid(z), torch.nn.functional.logsigmoid(-z)
    return torch.logsumexp(LGW + s[..., None] * lp + (t - s)[..., None] * lq, -1)


def fit_items(s, t, random_effect, iters=400):
    """在已有 agent 上用全部尝试拟合 (θ, a, b, σ)。弱先验 MAP。"""
    m, N = s.shape                      # 题数取自入参，便于用在别的 benchmark 上（TB 1.0/3.0/4.0）
    s_, t_ = torch.tensor(s, dtype=torch.float64), torch.tensor(t, dtype=torch.float64)
    th = torch.zeros(m, dtype=torch.float64, requires_grad=True)
    la = torch.zeros(N, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(-np.log((s.sum(0) + .5) / (t.sum(0) - s.sum(0) + .5)), requires_grad=True)
    ls = torch.full((N,), 0.0, dtype=torch.float64, requires_grad=random_effect)
    ps = [th, la, b] + ([ls] if random_effect else [])
    opt = torch.optim.LBFGS(ps, max_iter=iters, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        a = torch.exp(la); sig = torch.nn.functional.softplus(ls) if random_effect else torch.zeros(N, dtype=torch.float64)
        eta = a[None] * (th[:, None] - b[None])
        ll = cell_ll(eta, sig[None].expand_as(eta), s_, t_).sum()
        pri = -.5 * (th ** 2).sum() - .5 * ((la / .7) ** 2).sum() - .5 * ((b / 3) ** 2).sum()
        if random_effect:
            pri = pri - .5 * ((sig / SIG_PRIOR) ** 2).sum()
        L = -(ll + pri); L.backward(); return L
    opt.step(loss)
    with torch.no_grad():
        a = torch.exp(la); sig = torch.nn.functional.softplus(ls) if random_effect else torch.zeros(N, dtype=torch.float64)
    return a.detach(), b.detach(), sig.detach()


def fit_theta(y1, a, b, sig):
    """新 agent：只用每格第一次运行估能力（边际似然，θ ~ N(0,1)），网格上取后验均值。"""
    G = torch.linspace(-5, 5, 201, dtype=torch.float64)
    y = torch.tensor(y1, dtype=torch.float64)                        # (m, N)
    eta = a[None, None] * (G[None, :, None] - b[None, None])         # (1, 201, N)
    ll = cell_ll(eta.expand(y.shape[0], -1, -1), sig[None, None].expand(y.shape[0], 201, N),
                 y[:, None].expand(-1, 201, -1), torch.ones_like(y)[:, None].expand(-1, 201, -1)).sum(-1)
    lp = ll - .5 * G[None] ** 2
    w = torch.softmax(lp, -1)
    return (w * G[None]).sum(-1)


def predict_rest(th, y1, a, b, sig, d, m):
    """给定第一次结果 y1，预测剩下 m 条记录里过 d 条这一具体序列的对数概率，以及下一次通过的概率。"""
    eta = a[None] * (th[:, None] - b[None])
    z = eta[..., None] + sig[None, :, None] * GX                    # (m_ag, N, 21)
    lp, lq = torch.nn.functional.logsigmoid(z), torch.nn.functional.logsigmoid(-z)
    y1t = torch.tensor(y1, dtype=torch.float64)[..., None]
    post = LGW + y1t * lp + (1 - y1t) * lq                            # 第一次结果之后 ε 的后验（未归一）
    post = post - torch.logsumexp(post, -1, keepdim=True)
    dt, mt = torch.tensor(d, dtype=torch.float64)[..., None], torch.tensor(m, dtype=torch.float64)[..., None]
    seq = torch.logsumexp(post + dt * lp + (mt - dt) * lq, -1)       # 剩余序列的对数概率
    pnext = (torch.exp(post) * torch.sigmoid(z)).sum(-1)
    return seq.numpy(), pnext.numpy()


def run(rep):
    rng = np.random.default_rng(70000 + rep)
    pm = np.random.default_rng(20000 + rep).permutation(n)
    trn, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
    # 新 agent 每格不放回抽第一次运行
    y1 = (rng.random((len(tst), N)) < S[tst] / T[tst]).astype(int)
    d = S[tst] - y1; m = T[tst] - 1                                   # 该格剩余记录：m 条里过 d 条
    res = {"rep": rep}
    for name, re in (("2PL-indep", False), ("repeat-IRT", True)):
        a, b, sig = fit_items(S[trn], T[trn], re)
        if re and SIGMA_MODE == "shared":
            sig = torch.full_like(sig, float(sig.mean()))
        th = fit_theta(y1, a, b, sig)
        seq, pn = predict_rest(th, y1, a, b, sig, d, m)
        # 剩余记录的实测第二次通过率 = d/m（不放回的下一条恰为过的概率）
        emp = np.where(m > 0, d / np.maximum(m, 1), np.nan)
        res[name] = dict(ll_per_run=float(seq.sum() / m.sum()),
                         brier_next=float(np.nanmean((pn - emp) ** 2)),
                         p2_given_pass=float(pn[y1 == 1].mean()), p2_given_fail=float(pn[y1 == 0].mean()),
                         sigma_median=float(sig.median()), a_median=float(a.median()))
    # 只看题目通过率的对照：每条记录独立，概率 = 已有 agent 在该题上的通过率
    pj = (S[trn].sum(0) + .5) / (T[trn].sum(0) + 1)
    ll = (d * np.log(pj)[None] + (m - d) * np.log(1 - pj)[None]).sum()
    res["task-rate"] = dict(ll_per_run=float(ll / m.sum()))
    emp = np.where(m > 0, d / np.maximum(m, 1), np.nan)
    res["empirical"] = dict(p2_given_pass=float(np.nanmean(emp[y1 == 1])), p2_given_fail=float(np.nanmean(emp[y1 == 0])))
    return res


if __name__ == "__main__":
    r0, r1 = int(sys.argv[1]), int(sys.argv[2])
    rows = []
    for rep in range(r0, r1):
        rows.append(run(rep)); print(json.dumps(rows[-1]), flush=True)
        (OUT / f"r{r0:02d}-{r1:02d}.json").write_text(json.dumps(rows))
