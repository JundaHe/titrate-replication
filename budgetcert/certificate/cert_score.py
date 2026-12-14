"""B2（IMPROVE_PLAN）：分数证书——事前定 K，使新 agent 全题库通过率的 MAE ≤ ε。只用校准 agent。
方法与现方法相同（JML 收缩 2PL + MFI + 网格 EAP，无曝光上限）；证书对象从"队列内 τ"换成"分数误差"。
  m̂(K)   校准 agent 自身回放，每人每 K 的 √(2/π)·SD_post/N，SD_post² = E_θ[Σ_未做 p(1−p)] + Var_θ[Σ_未做 p]，取平均
  余量    校准 agent 内部随机切 10 次（75/25，rng 9000+100·rep+j）：MAE_B(K) − m̂_A(K) 的 1−α 分位
  选 K    第一个 K ≥ 4 使 m̂(K) + 余量(K) ≤ ε；否则 KMAX
评估：新 agent 在选定 K 上的实测 MAE（后验版分数），≤ ε 为命中。
B6（CS_MODE=b6，E3）：按 B2 选定 K 后，用新 agent 这 K 个结果的平均对数似然（队列均值）与校准集内部留出 agent 在同一 K 上的 5% 分位比较，
低于阈值判为失配，预算翻倍（不超过 KMAX）。
B5（CS_MODE=b5，只影响 @chrono）：新 agent 先验取最近 25% 校准 agent；余量来自校准 agent 内部按时间的 6 个截点。
用法：python cert_score.py <tag>；输出 results/cert_score/<tag>.json（b5 输出 results/cert_score_b5/）
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from pathlib import Path
from budgetcert.core.method_v1 import fit_2pl, P2
from budgetcert.core.fit_auto import pick_lambda, AUTO
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.certificate.cert_eval import load, load_new, ROOT
from budgetcert.core.splits import get_split, n_reps
from budgetcert.certificate.v9_eval import G
import os
MODE = os.environ.get("CS_MODE", "b2")

EPS = (0.04, 0.03, 0.02)
ALPHAS = (0.10, 0.05, 0.02)
K0 = 4


def curves(Y, full, agents, a, b, mu, sd, KMAX):
    """每个 agent 每个 K：(模型预测的绝对误差, 实测绝对误差, 已做题的平均对数似然)。"""
    N = Y.shape[1]; PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6); VG = PG * (1 - PG)
    pred = np.zeros((len(agents), KMAX)); real = np.zeros((len(agents), KMAX)); llk = np.zeros((len(agents), KMAX))
    for r, i in enumerate(agents):
        used = np.zeros(N, bool); lp = -.5 * ((G - mu) / sd) ** 2; th = mu; obs = 0.0; lp0 = lp.copy()
        S_all, V_all = PG.sum(1), VG.sum(1)                 # 各网格点上全部题的和，逐步减去已做题
        for k in range(KMAX):
            P = P2(a, b, th); I = a ** 2 * P * (1 - P); I[used] = -np.inf
            j = int(np.argmax(I)); used[j] = True
            y = Y[i, j]; obs += y
            lp = lp + (np.log(PG[:, j]) if y else np.log(1 - PG[:, j]))
            w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
            llk[r, k] = float(np.logaddexp.reduce(lp) - np.logaddexp.reduce(lp0)) / (k + 1)   # 作答向量的边际对数似然 / 题数
            S_all = S_all - PG[:, j]; V_all = V_all - VG[:, j]
            m1 = float(w @ S_all); var = float(w @ V_all + w @ S_all ** 2 - m1 ** 2)
            pred[r, k] = np.sqrt(2 / np.pi) * np.sqrt(max(var, 0.0)) / N
            real[r, k] = abs((obs + m1) / N - full[i])
    return pred, real, llk


def main(tag):
    Y0, full = load(tag); n, N = Y0.shape; YN = load_new(tag); KMAX = min(N, 200)
    rows = []
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        Y = Y0.copy()
        if YN is not None:
            Y[tst] = YN[tst]
        b5 = MODE == "b5" and tag.endswith("@chrono")          # @chrono 的 trn 按日期排序
        rec_prior = lambda t: (float(t[-max(3, len(t) // 4):].mean()), float(t[-max(3, len(t) // 4):].std()))
        LAM = 10.0
        if AUTO:
            from budgetcert.core.fit_auto import LAM_SRC, lam_from
            LAM = (lam_from(tag, rep) if LAM_SRC else None) or pick_lambda(Y, trn, rep)
        fitf = (lambda Z: fit_2pl_lam(Z, LAM)) if AUTO else fit_2pl
        a, b, th = fitf(Y[trn]); mu, sd = float(th.mean()), float(th.std())
        m_hat = curves(Y, full, trn, a, b, mu, sd, KMAX)[0].mean(0)
        gate = None
        if b5:
            c_ = len(trn); inner = [(trn[:int(round((.5 + .05 * k) * c_))], trn[int(round((.5 + .05 * k) * c_)):int(round((.5 + .05 * k) * c_)) + int(round(.25 * c_))]) for k in range(6)]
        else:
            inner = []
            for j in range(10):
                q = np.random.default_rng(9000 + 100 * rep + j).permutation(len(trn)); nB = max(4, len(trn) // 4)
                inner.append((trn[q[nB:]], trn[q[:nB]]))
        errs = []
        for A, B in inner:
            aA, bA, thA = fitf(Y[A]); muA, sdA = float(thA.mean()), float(thA.std())
            mA = curves(Y, full, A, aA, bA, muA, sdA, KMAX)[0].mean(0)
            pmA, psA = rec_prior(thA) if b5 else (muA, sdA)
            cB = curves(Y, full, B, aA, bA, pmA, psA, KMAX)
            errs.append(cB[1].mean(0) - mA)
            if MODE == "b6":
                gate = cB[2].mean(0) if gate is None else np.minimum(gate, cB[2].mean(0))   # 各内部划分中最低的队列均值（≈ 5% 分位的稳健版）
        errs = np.array(errs)
        pm, ps = rec_prior(th) if b5 else (mu, sd)
        cN = curves(Y, full, tst, a, b, pm, ps, KMAX)
        real_new, llk_new = cN[1].mean(0), cN[2].mean(0)
        rec = {"rep": rep, "m_hat": m_hat.tolist(), "real": real_new.tolist(), "targets": {}}
        for eps in EPS:
            rec["targets"][str(eps)] = {}
            for al in ALPHAS:
                marg = np.quantile(errs, 1 - al, axis=0)
                ok = [k for k in range(K0 - 1, KMAX) if m_hat[k] + marg[k] <= eps]
                k = ok[0] if ok else KMAX - 1
                if MODE == "b6" and gate is not None and llk_new[k] < gate[k]:      # 失配：预算翻倍
                    k = min(2 * (k + 1), KMAX) - 1
                rec["targets"][str(eps)][str(al)] = [bool(real_new[k] <= eps), k + 1]
        rows.append(rec)
        print(f"cert_score {tag} rep {rep}: " + " ".join(f"ε={e}:{rec['targets'][str(e)]['0.05']}" for e in EPS), flush=True)
    import os as _os
    suf = ("_v11" if _os.environ.get("LAM_SRC") else "_v10") if AUTO else ""   # v11 = 证书自己的内部验证选出的 λ（已采纳）
    d = RESULTS / ((f"cert_score_{MODE}" if MODE != "b2" else "cert_score") + suf); d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag.replace(':', '')}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1])
