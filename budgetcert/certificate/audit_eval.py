"""B4（IMPROVE_PLAN 预注册）：随机审计 + 模型辅助估计。
总预算 K：K_r = max(2, round(K/4)) 道审计题（自适应题之外等概率不放回抽取），其余 K − K_r 道按现方法自适应
（JML 收缩 2PL + MFI + 网格 EAP）。θ 与 p̂ 只用自适应题。"其余"= 非自适应题（含审计题），R = |其余|。
  model  ŝ = [Σ_自适应 y + Σ_其余 p̂] / N
  diff   ŝ = [Σ_自适应 y + Σ_其余 p̂ + (R/K_r)·Σ_审计 (y − p̂)] / N         （对抽样设计无偏）
         95% 区间：± 1.96 · (R/N) · sqrt((1 − K_r/R) · S²_残差 / K_r)
  ppi    PPI++：ŝ = [Σ_自适应 y + λ Σ_其余 p̂ + (R/K_r)·Σ_审计 (y − λ p̂)] / N，
         λ = Cov_审计(y, p̂) / ((1 + K_r/R)·Var_其余(p̂))，截在 [0, 1]
审计抽样 rng(12000 + 1000·rep + 新 agent 序号)。
用法：python audit_eval.py <tag>；输出 results/audit/<tag>.json（每次划分每个 K：三种估计的 MAE、diff 的覆盖与宽度）
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from pathlib import Path
from budgetcert.core.method_v1 import fit_2pl, P2
from budgetcert.certificate.cert_eval import load, load_new, ROOT
from budgetcert.core.splits import get_split, n_reps
from budgetcert.certificate.v9_eval import path, G


def main(tag):
    Y0, full = load(tag); n, N = Y0.shape; YN = load_new(tag)
    Ks = sorted({max(4, round(.1 * N)), round(.2 * N)})
    rows = []
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        Y = Y0.copy()
        if YN is not None:
            Y[tst] = YN[tst]
        a, b, th = fit_2pl(Y[trn]); mu, sd = float(th.mean()), float(th.std())
        PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
        rec = {"rep": rep, "K": {}}
        acc = {K: {"model": [], "diff": [], "ppi": [], "cover": [], "width": []} for K in Ks}
        for r, i in enumerate(tst):
            g = np.random.default_rng(12000 + 1000 * rep + r)
            p_ = path(Y[i], a, b, mu, sd, max(Ks), PG)
            for K in Ks:
                Kr = max(2, round(K / 4)); Ka = K - Kr
                used, _, pp = p_[Ka]; used = np.array(used)
                rest = np.setdiff1d(np.arange(N), used); R = len(rest)
                aud = g.choice(rest, Kr, replace=False)
                base = Y[i, used].sum()
                res = Y[i, aud] - pp[aud]
                s_model = (base + pp[rest].sum()) / N
                s_diff = (base + pp[rest].sum() + R / Kr * res.sum()) / N
                se = (R / N) * np.sqrt(max(1 - Kr / R, 0) * (res.var(ddof=1) if Kr > 1 else 0.0) / Kr)
                vr = pp[rest].var()
                lam = float(np.clip(np.cov(Y[i, aud], pp[aud])[0, 1] / ((1 + Kr / R) * vr), 0, 1)) if vr > 1e-12 and Kr > 1 else 0.0
                s_ppi = (base + lam * pp[rest].sum() + R / Kr * (Y[i, aud] - lam * pp[aud]).sum()) / N
                t = full[i]
                acc[K]["model"].append(abs(s_model - t)); acc[K]["diff"].append(abs(s_diff - t)); acc[K]["ppi"].append(abs(s_ppi - t))
                acc[K]["cover"].append(bool(abs(s_diff - t) <= 1.96 * se)); acc[K]["width"].append(float(2 * 1.96 * se))
        for K in Ks:
            rec["K"][str(K)] = {k: float(np.mean(v)) for k, v in acc[K].items()}
        rows.append(rec)
        print(f"audit {tag} rep {rep}: " + " ".join(f"K={K} " + " ".join(f"{k} {v:.4f}" for k, v in rec['K'][str(K)].items()) for K in Ks), flush=True)
    d = RESULTS / "audit"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag.replace(':', '')}.json").write_text(json.dumps({"Ks": Ks, "rows": rows}))


if __name__ == "__main__":
    main(sys.argv[1])
