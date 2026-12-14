"""J1（IMPROVE_PLAN 预注册）：预算以美元计，选题时把信息与成本一起考虑。
数据：TB 2.1 / 3.0 / 4.0 的 trials_long.csv（每次运行有 cost_usd）。版本内 75/25 划分，30 个种子。
预期成本 c_j：校准 agent 在该题上每次运行的平均花费（事前可得）；实际花费用新 agent 自己的记录。

三个臂（同一模型、同一划分）：
  info      选 Fisher 信息最大的题（现方法），预算按美元累计
  info_c    选 Fisher 信息 / c_j 最大的题（分离"除以成本"这一步）
  voi_c     选"全题库通过率后验方差的期望下降 / c_j"最大的题：
            Δ_j ≈ p_j(1−p_j) + S'²·Var(θ)·I_j/(1/Var(θ)+I_j)，其中 S' = Σ_{未做} dp/dθ
指标：分数 MAE、τ、实际题数。用法：python cost_eval.py <indep_tbench2_1|indep_tbench3|indep_tbench4>
"""
from budgetcert.paths import RESULTS, DATA
import sys, json
import numpy as np
import pandas as pd
from pathlib import Path
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.method_v1 import P2
from budgetcert.certificate.cert_eval import tau_tb, ROOT
from budgetcert.certificate.v9_eval import G

ARMS = ("info", "info_c", "voi_c", "band10", "band25")   # band: 同等信息量下选便宜的（δ=0.10 / 0.25）
FR = (0.10, 0.15, 0.20, 0.30, 0.40, 0.50)


def load_ver(name):
    D = DATA / f"{name}"
    S = np.load(D / "successes.npy").astype(float); T = np.load(D / "trials.npy").astype(float)
    ids = json.loads((D / "metadata.json").read_text())["instance_ids"]
    ags = [a.get("folder") or a.get("name") for a in json.loads((D / "metadata.json").read_text())["agents"]]
    tl = pd.read_csv(D / "trials_long.csv")
    cost = tl.groupby(["agent", "task"]).cost_usd.mean().unstack()
    C = np.full(S.shape, np.nan)
    ai = {a: i for i, a in enumerate(ags)}; ti = {t: j for j, t in enumerate(ids)}
    for a, row in cost.iterrows():
        if a not in ai:
            continue
        for t, v in row.items():
            if t in ti and v == v:
                C[ai[a], ti[t]] = v
    med = np.nanmedian(C)
    C = np.where(np.isnan(C), med, C)
    return (S / T > 0.5).astype(float), (S / T).mean(1), C


def run_arm(arm, yi, ci, a, b, mu, sd, budget):
    """按美元预算施测；返回 (已做题, 后验预测概率, θ, 花费, 题数)。"""
    N = len(yi); used = []; lp = -.5 * ((G - mu) / sd) ** 2; spent = 0.0
    PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
    while True:
        P = P2(a, b, th); I = a ** 2 * P * (1 - P)
        free = np.setdiff1d(np.arange(N), used)
        if not len(free):
            break
        if arm.startswith("band"):
            delta = 0.10 if arm == "band10" else 0.25
            Ifree = I[free]; keep = Ifree >= (1 - delta) * Ifree.max()
            sc = np.where(keep, -ci[free], -np.inf)          # 信息量接近最优的题里，选最便宜的
        elif arm == "info":
            sc = I[free]
        elif arm == "info_c":
            sc = I[free] / np.maximum(ci[free], 1e-3)
        else:
            var_th = float((w * (G - th) ** 2).sum())
            dp = a[free] * P[free] * (1 - P[free])                  # dp/dθ
            Sp = float(dp.sum())                                    # 未做题之和对 θ 的敏感度
            red = P[free] * (1 - P[free]) + Sp ** 2 * var_th * I[free] / (1.0 / max(var_th, 1e-6) + I[free])
            sc = red / np.maximum(ci[free], 1e-3)
        j = int(free[np.argmax(sc)])
        if spent + ci[j] > budget:
            break
        used.append(j); spent += ci[j]
        lp = lp + (np.log(PG[:, j]) if yi[j] else np.log(1 - PG[:, j]))
        w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
    pp = (w[:, None] * PG).sum(0)
    return used, pp, th, spent


def main(tag):
    Y, full, C = load_ver(tag); n, N = Y.shape
    rows = []
    for rep in range(30):
        rng = np.random.default_rng(555 + rep)
        pm = np.random.default_rng(20000 + rep).permutation(n); trn, tst = pm[: int(.75 * n)], pm[int(.75 * n):]
        a, b, th_tr = fit_2pl_lam(Y[trn], 10.0); mu, sd = float(th_tr.mean()), float(th_tr.std())
        c_hat = C[trn].mean(0)                                       # 事前可得的预期成本
        full_cost = float(np.mean([C[i].sum() for i in tst]))         # 跑满全部题一次的平均花费
        rec = {"rep": rep, "full_cost": full_cost, "B": {}}
        for fr in FR:
            B = fr * full_cost; cell = {}
            for arm in ARMS:
                est, ks, sp = [], [], []
                for i in tst:
                    used, pp, th, spent = run_arm(arm, Y[i], C[i], a, b, mu, sd, B)
                    rest = np.setdiff1d(np.arange(N), used)
                    est.append((Y[i, used].sum() + pp[rest].sum()) / N); ks.append(len(used)); sp.append(spent)
                est = np.array(est)
                cell[arm] = dict(mae=float(np.mean(np.abs(est - full[tst]))), tau=tau_tb(full[tst], est, rng),
                                 tasks=float(np.mean(ks)), spent=float(np.mean(sp)))
            rec["B"][f"{fr:.2f}"] = cell
        rows.append(rec)
        c = rec["B"]["0.20"]
        print(f"cost {tag} rep {rep}: 20% 预算 MAE info {c['info']['mae']*100:.2f} band10 {c['band10']['mae']*100:.2f} band25 {c['band25']['mae']*100:.2f} | τ {c['info']['tau']:.3f}/{c['band10']['tau']:.3f}/{c['band25']['tau']:.3f} | 题数 {c['info']['tasks']:.0f}/{c['band10']['tasks']:.0f}", flush=True)
    d = RESULTS / "cost_band"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1])
