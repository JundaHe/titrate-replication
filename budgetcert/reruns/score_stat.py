"""Q2（IMPROVE_PLAN 预注册）：同一批运行，换打分统计量，榜单会不会更稳。
四个统计量：mean（官方平均通过率）、major（每题多数票）、wmean（按区分度加权）、theta（固定题目参数下的 EAP）。
协议：75% agent 全量尝试拟合题目参数；25% 留出 agent 的尝试切成互不相交两半，每个统计量只看同一半。
用法：~/envs-ptacpu/bin/python score_stat.py；输出 results/score_stat.json
"""
from budgetcert.paths import RESULTS, DATA, REPO_LEGACY_ROOT
import json, math
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau
from budgetcert.core import repeat_irt

ROOT = REPO_LEGACY_ROOT
VER = [("indep_tbench2", "TB 2.0"), ("indep_tbench2_1", "TB 2.1"), ("indep_tbench3", "TB 3.0"), ("indep_tbench4", "TB 4.0")]
REPS = 30
G = np.linspace(-4, 4, 161)
HX, HW = np.polynomial.hermite.hermgauss(21)
HX = HX * math.sqrt(2.0); LHW = np.log(HW / math.sqrt(math.pi))
STATS = ("mean", "major", "wmean", "theta")


def tau_tb(x, y, rng, J=8):
    return float(np.mean([kendalltau(x + rng.normal(0, 1e-9, len(x)), y + rng.normal(0, 1e-9, len(y)))[0] for _ in range(J)]))


def cell_ll(eta, sig, s, t):
    """log ∫ p^s (1-p)^(t-s) N(ε;0,σ²) dε，高斯-埃尔米特求积；eta 形状 (...,N)。"""
    z = eta[..., None] + sig[..., None] * HX
    lp = -np.logaddexp(0, -z); lq = -np.logaddexp(0, z)
    return np.log(np.exp(LHW + s[..., None] * lp + (t - s)[..., None] * lq).sum(-1) + 1e-300)


def theta_eap(s, t, a, b, sig, mu, sd):
    """固定题目参数下的能力后验均值；s/t 为该 agent 这一半的成功数与尝试数。"""
    eta = a[None, :] * (G[:, None] - b[None, :])                     # (161, N)
    m = t > 0
    ll = cell_ll(eta[:, m], np.broadcast_to(sig[m], (len(G), m.sum())), np.broadcast_to(s[m], (len(G), m.sum())),
                 np.broadcast_to(t[m], (len(G), m.sum()))).sum(1)
    lp = ll - .5 * ((G - mu) / sd) ** 2
    w = np.exp(lp - lp.max()); w /= w.sum()
    return float((w * G).sum())


def main():
    out = {}
    for d, label in VER:
        S = np.load(DATA / f"{d}/successes.npy").astype(int); T = np.load(DATA / f"{d}/trials.npy").astype(int)
        n, N = S.shape
        rows = []
        for rep in range(REPS):
            rng = np.random.default_rng(555 + rep)
            pm = np.random.default_rng(20000 + rep).permutation(n); trn, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
            a, b, sig = (np.asarray(x) for x in repeat_irt.fit_items(S[trn], T[trn], True))
            mu, sd = 0.0, 1.0                                    # 题目参数拟合时 θ 的先验，就是新 agent 的先验
            # 切成互不相交的两半（每格 floor(t/2) 次）
            SA = np.zeros((len(tst), N)); SB = np.zeros((len(tst), N)); TA = np.zeros((len(tst), N), int)
            for r, i in enumerate(tst):
                for j in range(N):
                    t = T[i, j]; v = np.r_[np.ones(S[i, j]), np.zeros(t - S[i, j])]; rng.shuffle(v)
                    h = max(t // 2, 1)
                    SA[r, j] = v[:h].sum(); SB[r, j] = v[h:2 * h].sum() if t > 1 else v[:h].sum(); TA[r, j] = h
            full = (S[tst] / np.maximum(T[tst], 1)).mean(1)
            vals = {}
            for half, Sh in (("A", SA), ("B", SB)):
                pr = Sh / np.maximum(TA, 1)
                vals[("mean", half)] = pr.mean(1)
                vals[("major", half)] = (pr > .5).mean(1)
                vals[("wmean", half)] = (pr * a[None, :]).sum(1) / a.sum()
                vals[("theta", half)] = np.array([theta_eap(Sh[r], TA[r], a, b, sig, mu, sd) for r in range(len(tst))])
            rec = {"rep": rep, "rel": {}, "vs_full": {}}
            for st in STATS:
                rec["rel"][st] = tau_tb(vals[(st, "A")], vals[(st, "B")], rng)
                rec["vs_full"][st] = tau_tb(vals[(st, "A")], full, rng)
            rows.append(rec)
            if rep < 2 or rep == REPS - 1:
                print(f"{label} rep {rep}: 可复现 " + " ".join(f"{st} {rec['rel'][st]:.3f}" for st in STATS), flush=True)
        agg = {k: {st: float(np.mean([r[k][st] for r in rows])) for st in STATS} for k in ("rel", "vs_full")}
        # 配对自助（对 rep 重抽）：theta/wmean 相对 mean 的差
        bs = {}
        for k in ("rel", "vs_full"):
            for st in ("wmean", "theta", "major"):
                dif = np.array([r[k][st] - r[k]["mean"] for r in rows])
                bo = np.array([dif[np.random.default_rng(900 + q).integers(0, len(dif), len(dif))].mean() for q in range(2000)])
                bs[f"{k}:{st}-mean"] = [float(dif.mean()), float(np.quantile(bo, .025)), float(np.quantile(bo, .975))]
        out[label] = {"n_agents": int(n), "n_tasks": int(N), "agg": agg, "boot": bs, "rows": rows}
        print(f"{label}: 可复现 τ " + " ".join(f"{st} {agg['rel'][st]:.3f}" for st in STATS)
              + " | 对全量排名 " + " ".join(f"{st} {agg['vs_full'][st]:.3f}" for st in STATS), flush=True)
        for k, v in bs.items():
            print(f"   {k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" + ("  显著" if v[1] > 0 or v[2] < 0 else ""), flush=True)
        (RESULTS / "score_stat.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
