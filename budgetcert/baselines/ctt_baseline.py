"""T1（IMPROVE_PLAN 预注册）：一个不用 IRT 的经典测量学基线。
实现完全按预注册写死，跑完不许改：
  1) 面板：按校准 agent 通过率分 5 个等宽难度层，层内按点二列相关取题，层配额与层题数成比例，共 K 道，所有 agent 共用。
  2) 分数：在校准 agent 上用面板通过率对全库通过率做一元线性回归（等化）。
  3) 排名：按面板通过率。
  4) 逐题预测：p(i,j) = σ(α + β z_i + γ logit r_j)，在校准数据上拟合。
用法：python ctt_baseline.py <tag>；输出 results/ctt/<tag>.json
"""
from budgetcert.paths import RESULTS
import os, sys, json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from budgetcert.core.compare_all import load, ROOT
from budgetcert.certificate.cert_eval import tau_tb
from budgetcert.core.splits import get_split, n_reps

NB = 5


def panel(Yt, K):
    """点二列区分度 + 等宽难度分层，选出 K 道共同题。"""
    m, N = Yt.shape
    r = Yt.mean(0)
    tot = Yt.mean(1)
    sd = tot.std() + 1e-9
    pb = np.array([((Yt[:, j] - Yt[:, j].mean()) * (tot - tot.mean())).mean() / (Yt[:, j].std() + 1e-9) / sd
                   for j in range(N)])                                  # 点二列相关
    edges = np.linspace(0, 1, NB + 1)
    picks = []
    quota = []
    for k in range(NB):
        lo, hi = edges[k], edges[k + 1]
        idx = np.where((r >= lo) & (r < hi if k < NB - 1 else r <= hi))[0]
        quota.append(len(idx))
    quota = np.array(quota, float)
    share = quota / max(quota.sum(), 1)
    want = np.maximum((share * K).round().astype(int), 0)
    while want.sum() > K:
        want[int(np.argmax(want))] -= 1
    while want.sum() < K:
        want[int(np.argmax(quota - want))] += 1
    for k in range(NB):
        lo, hi = edges[k], edges[k + 1]
        idx = np.where((r >= lo) & (r < hi if k < NB - 1 else r <= hi))[0]
        if len(idx) == 0:
            continue
        o = idx[np.argsort(-pb[idx])]
        picks.extend(o[: want[k]].tolist())
    if len(picks) < K:                                                  # 层内不够时按区分度补
        rest = [j for j in np.argsort(-pb) if j not in picks]
        picks.extend(rest[: K - len(picks)])
    return np.array(sorted(picks[:K]))


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    FR = tuple(float(x) for x in os.environ["CTT_FRACS"].split(",")) if os.environ.get("CTT_FRACS") else (0.10, 0.20)
    Ks = sorted({max(2, int(round(f * N))) for f in FR})
    rows = []
    for rep in range(n_reps(tag)):
        trn, tst = get_split(tag, n, rep)
        rng = np.random.default_rng(555 + rep)
        rec = {"rep": rep, "K": {}}
        for K in Ks:
            pk = panel(Y[trn], K)
            rest = np.setdiff1d(np.arange(N), pk)
            x_tr = Y[trn][:, pk].mean(1); y_tr = full[trn]
            A = np.c_[x_tr, np.ones(len(trn))]
            w = np.linalg.lstsq(A, y_tr, rcond=None)[0]                 # 等化
            x_te = Y[tst][:, pk].mean(1)
            est = np.clip(w[0] * x_te + w[1], 0, 1)
            mu, sd = float(x_tr.mean()), float(x_tr.std() + 1e-9)
            r_tr = np.clip((Y[trn].sum(0) + .5) / (len(trn) + 1), 1e-3, 1 - 1e-3)
            lg = np.log(r_tr / (1 - r_tr))
            Xf = np.c_[np.repeat((x_tr - mu) / sd, len(rest)), np.tile(lg[rest], len(trn))]
            yf = Y[trn][:, rest].reshape(-1)
            rec["K"][str(K)] = dict(
                est=[float(v) for v in est], truth=[float(v) for v in full[tst]],   # per-split predictions (2026-09-13)
                mae=float(np.mean(np.abs(est - full[tst]))), tau=tau_tb(full[tst], x_te, rng))
            if len(rest) and len(set(Y[trn][:, rest].reshape(-1))) > 1:    # per-task model needs unrun tasks of both classes
                clf = LogisticRegression(max_iter=200).fit(Xf, yf)
                Xt = np.c_[np.repeat((x_te - mu) / sd, len(rest)), np.tile(lg[rest], len(tst))]
                p = clf.predict_proba(Xt)[:, 1]
                yt = Y[tst][:, rest].reshape(-1)
                rec["K"][str(K)].update(acc=float(np.mean((p > .5) == yt)), brier=float(np.mean((p - yt) ** 2)),
                                        auc=float(roc_auc_score(yt, p)) if 0 < yt.mean() < 1 else float("nan"))
            else:
                rec["K"][str(K)].update(acc=float("nan"), brier=float("nan"), auc=float("nan"))
        rows.append(rec)
        c = rec["K"][str(Ks[0])]
        print(f"ctt {tag} rep {rep}: K={Ks[0]} MAE {c['mae']*100:.2f} τ {c['tau']:.3f} acc {c['acc']:.3f} auc {c['auc']:.3f}", flush=True)
    d = RESULTS / ("ctt_dense" if os.environ.get("CTT_FRACS") else "ctt"); d.mkdir(parents=True, exist_ok=True)   # dense grid for stopping comparisons
    (d / f"{tag.replace(':', '')}.json").write_text(json.dumps({"Ks": Ks, "rows": rows}))
    for K in Ks:
        v = {k: float(np.nanmean([r["K"][str(K)][k] for r in rows])) for k in rows[0]["K"][str(K)]}
        print(f"{tag} K={K}: MAE {v['mae']*100:.2f} 点  τ {v['tau']:.3f}  acc {v['acc']:.3f}  auc {v['auc']:.3f}  brier {v['brier']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
