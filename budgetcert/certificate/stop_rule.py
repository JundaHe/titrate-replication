"""H1（IMPROVE_PLAN 预注册）：不事先定题数，改为逐 agent 的停止规则。
对每个新 agent，每跑完一道题算模型预测的分数绝对误差 m̂_i(K)=√(2/π)·SD_post/N（与 cert_score 同一公式），
第一次满足 m̂_i(K) + 余量 ≤ ε 就停；余量与事前证书同源（校准 agent 内部 10 次切分的 1−α 分位）。
对照：(a) 事前定死 K 的证书；(c) 事后最优固定 K。
输出 results/stop_rule/<tag>.json：每次划分每个 ε 的实测误差、命中率、题数分布与停止偏差。
用法：python stop_rule.py <tag>
"""
from budgetcert.paths import RESULTS
import sys, json, os
import numpy as np
from pathlib import Path
from budgetcert.core.method_v1 import fit_2pl, P2
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.fit_auto import pick_lambda, AUTO
from budgetcert.certificate.cert_eval import load, load_new, ROOT
from budgetcert.core.splits import get_split, n_reps
from budgetcert.certificate.v9_eval import G

CAL = os.environ.get("CAL", "mean")     # mean = H1（整批平均余量）；cond = H2（按 agent 条件标定 + 去偏）
MIN_INNER = int(os.environ.get("MIN_INNER", "8"))
PER_AGENT = os.environ.get("PER_AGENT", "0") == "1"   # also record every test agent's stop count and error (coverage by ability)   # 内部切分的训练半需要的最少 agent 数；不足则该次切分不参与标定（SWE-bench Pro 探针用 5）
EPS = (0.04, 0.03, 0.02)
ALPHA = 0.05
K0 = 4


def curves_signed(Y, full, agents, a, b, mu, sd, KMAX):
    """每个 agent 每个 K：(模型预测误差, 有符号实测误差)。"""
    N = Y.shape[1]; PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6); VG = PG * (1 - PG)
    pred = np.zeros((len(agents), KMAX)); sgn = np.zeros((len(agents), KMAX))
    for r, i in enumerate(agents):
        used = np.zeros(N, bool); lp = -.5 * ((G - mu) / sd) ** 2; th = mu; obs = 0.0
        S_all, V_all = PG.sum(1), VG.sum(1)
        for k in range(KMAX):
            P = P2(a, b, th); I = a ** 2 * P * (1 - P); I[used] = -np.inf
            j = int(np.argmax(I)); used[j] = True
            y = Y[i, j]; obs += y
            lp = lp + (np.log(PG[:, j]) if y else np.log(1 - PG[:, j]))
            w = np.exp(lp - lp.max()); w /= w.sum(); th = float((w * G).sum())
            S_all = S_all - PG[:, j]; V_all = V_all - VG[:, j]
            m1 = float(w @ S_all); var = float(w @ V_all + w @ S_all ** 2 - m1 ** 2)
            pred[r, k] = np.sqrt(2 / np.pi) * np.sqrt(max(var, 0.0)) / N
            sgn[r, k] = (obs + m1) / N - full[i]
    return pred, sgn


def main(tag):
    Y0, full = load(tag); n, N = Y0.shape; YN = load_new(tag); KMAX = min(N, 200)
    rows = []
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        Y = Y0.copy()
        if YN is not None:
            Y[tst] = YN[tst]
        lam = pick_lambda(Y, trn, rep) if AUTO else 10.0
        a, b, th = fit_2pl_lam(Y[trn], lam); mu, sd = float(th.mean()), float(th.std())
        # 余量：校准 agent 内部 10 次切分，实测 |误差| − 预测误差 的 1−α 分位（逐 K）
        errs = []; pairs_s = []; pairs_e = []; inner_stop = []
        for j in range(10):
            q = np.random.default_rng(9500 + 100 * rep + j).permutation(len(trn)); nB = max(4, len(trn) // 4)
            A, B = trn[q[nB:]], trn[q[:nB]]
            if len(A) < MIN_INNER:
                continue
            aA, bA, thA = fit_2pl_lam(Y[A], lam); muA, sdA = float(thA.mean()), float(thA.std())
            pA, _ = curves_signed(Y, full, A, aA, bA, muA, sdA, KMAX)
            pB, sB = curves_signed(Y, full, B, aA, bA, muA, sdA, KMAX)
            errs.append(np.abs(sB).mean(0) - pA.mean(0))
            pairs_s.append(pB[:, K0 - 1:].ravel()); pairs_e.append(np.abs(sB[:, K0 - 1:]).ravel())
            inner_stop.append((pB, sB))
        marg = np.quantile(np.array(errs), 1 - ALPHA, axis=0) if errs else np.zeros(KMAX)
        ratio_edges = ratio_q = None; bias_tab = None
        if CAL == "cond" and pairs_s:
            ss = np.concatenate(pairs_s); ee = np.concatenate(pairs_e)
            ratio_edges = np.quantile(ss, np.linspace(0, 1, 11))            # 按预测误差分十箱
            ratio_edges[0] -= 1e-12; ratio_edges[-1] += 1e-12
            idx = np.clip(np.digitize(ss, ratio_edges) - 1, 0, 9)
            ratio_q = np.array([np.quantile(ee[idx == c] / np.maximum(ss[idx == c], 1e-12), 1 - ALPHA) if (idx == c).sum() >= 20 else np.nan
                                for c in range(10)])
            m_ = np.isnan(ratio_q)
            if m_.any():                                                    # 空箱用全局分位补
                ratio_q[m_] = np.quantile(ee / np.maximum(ss, 1e-12), 1 - ALPHA)
        pN, sN = curves_signed(Y, full, tst, a, b, mu, sd, KMAX)

        def stop_idx(pred_row, eps):
            """条件标定：r̂(s)·s ≤ ε 才停；均值标定：s + 余量 ≤ ε。"""
            if CAL == "cond" and ratio_q is not None:
                c = np.clip(np.digitize(pred_row, ratio_edges) - 1, 0, 9)
                adj = pred_row * ratio_q[c]
            else:
                adj = pred_row + marg
            ok = [k for k in range(K0 - 1, KMAX) if adj[k] <= eps]
            return ok[0] if ok else KMAX - 1
        rec = {"rep": rep, "lam": lam, "eps": {}}
        for eps in EPS:
            ks = np.array([stop_idx(pN[r], eps) for r in range(len(tst))])
            e_stop = np.array([sN[r, ks[r]] for r in range(len(tst))])
            if CAL == "cond" and inner_stop:                                 # 去偏：内部 agent 在同一规则下停下时的有符号误差
                bs_, bk_ = [], []
                for pB, sB in inner_stop:
                    for r2 in range(pB.shape[0]):
                        k2 = stop_idx(pB[r2], eps); bs_.append(sB[r2, k2]); bk_.append(k2)
                bs_, bk_ = np.array(bs_), np.array(bk_)
                edges = np.quantile(bk_, [0, .33, .67, 1.0]); edges[0] -= 1; edges[-1] += 1
                cb = np.clip(np.digitize(bk_, edges) - 1, 0, 2)
                bias_by = np.array([bs_[cb == c].mean() if (cb == c).sum() >= 10 else bs_.mean() for c in range(3)])
                cn = np.clip(np.digitize(ks, edges) - 1, 0, 2)
                e_stop = e_stop - bias_by[cn]
            kfix = int(round(ks.mean()))                                   # 同等平均成本的事前定死口径
            e_fix = sN[:, min(kfix, KMAX - 1)]
            rec["eps"][str(eps)] = dict(
                k_mean=float(ks.mean() + 1), k_sd=float(ks.std()), k_p10=float(np.percentile(ks + 1, 10)), k_p90=float(np.percentile(ks + 1, 90)),
                mae_stop=float(np.abs(e_stop).mean()), hit_stop=float((np.abs(e_stop) <= eps).mean()), bias_stop=float(e_stop.mean()),
                mae_fix=float(np.abs(e_fix).mean()), hit_fix=float((np.abs(e_fix) <= eps).mean()), bias_fix=float(e_fix.mean()),
                k_fix=kfix + 1)
            if PER_AGENT:
                rec["eps"][str(eps)]["agents"] = [dict(agent=int(tst[r]), truth=float(full[tst[r]]), k_stop=int(ks[r] + 1),
                                                       err=float(e_stop[r])) for r in range(len(tst))]
        rows.append(rec)
        print(f"stop {tag} rep {rep}: " + " ".join(f"ε={e}: K̄={rec['eps'][str(e)]['k_mean']:.0f} 命中 {rec['eps'][str(e)]['hit_stop']:.2f} vs 定死 {rec['eps'][str(e)]['hit_fix']:.2f}" for e in EPS), flush=True)
    d = RESULTS / (("stop_cond" if CAL == "cond" else "stop_rule") + (f"_inner{MIN_INNER}" if MIN_INNER != 8 else "") + ("_agents" if PER_AGENT else "")); d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag.replace(':', '')}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1])
