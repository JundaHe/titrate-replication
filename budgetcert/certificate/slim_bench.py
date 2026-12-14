"""N1（IMPROVE_PLAN 预注册）：瘦身题库——把不携带区分信息的题砍掉，题库变小后照常全量跑。
与自适应选题不同：这里给出的是一个固定的、更小的题库，维护者可以直接换上去。
规则只用校准 agent 决定；新 agent 在瘦身题库上全量跑，看能否复现全库的排名与分数。
用法：python slim_bench.py <tag>；输出 results/slim/<tag>.json
"""
from budgetcert.paths import RESULTS
import sys, json
import numpy as np
from pathlib import Path
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.method_v1 import P2
from budgetcert.certificate.cert_eval import load, tau_tb, ROOT
from budgetcert.core.splits import get_split, n_reps

FRACS = (0.50, 0.30, 0.20, 0.10)
RULES = ("info", "spread", "random")


def main(tag):
    Y, full = load(tag); n, N = Y.shape
    rows = []
    for rep in range(n_reps(tag)):
        rng = np.random.default_rng(555 + rep)
        trn, tst = get_split(tag, n, rep)
        a, b, th = fit_2pl_lam(Y[trn], 10.0)
        P = P2(a[None, :], b[None, :], th[:, None])
        info = (a[None, :] ** 2 * P * (1 - P)).sum(0)                 # 校准 agent 能力上的总信息
        p_tr = Y[trn].mean(0)
        spread = np.where((p_tr > .05) & (p_tr < .95), p_tr * (1 - p_tr), -1.0)
        rec = {"rep": rep, "f": {}}
        for f in FRACS:
            K = max(4, int(round(f * N))); cell = {}
            for rule in RULES:
                if rule == "info":
                    keep = np.argsort(-info)[:K]
                elif rule == "spread":
                    keep = np.argsort(-spread)[:K]
                else:
                    keep = np.random.default_rng(6100 + 10 * rep + int(f * 100)).choice(N, K, replace=False)
                # 线性等价：校准 agent 上把瘦身均值映射到全库均值
                x_tr = Y[np.ix_(trn, keep)].mean(1); A_ = np.c_[x_tr, np.ones(len(trn))]
                co = np.linalg.lstsq(A_, full[trn], rcond=None)[0]
                x_te = Y[np.ix_(tst, keep)].mean(1)
                eq = co[0] * x_te + co[1]
                cell[rule] = dict(tau=tau_tb(full[tst], x_te, rng), mae_raw=float(np.mean(np.abs(x_te - full[tst]))),
                                  mae_eq=float(np.mean(np.abs(eq - full[tst]))),
                                  dropped_saturated=int((Y[trn].mean(0)[np.setdiff1d(np.arange(N), keep)] >= 0.9).sum()),
                                  dropped_unsolved=int((Y[trn].mean(0)[np.setdiff1d(np.arange(N), keep)] == 0).sum()),
                                  n_keep=int(K))
            rec["f"][f"{f:.2f}"] = cell
        rows.append(rec)
        c = rec["f"]["0.50"]
        print(f"slim {tag} rep {rep}: 50% 题库 τ info {c['info']['tau']:.3f} spread {c['spread']['tau']:.3f} random {c['random']['tau']:.3f} | 等价后误差 {c['info']['mae_eq']*100:.2f}/{c['spread']['mae_eq']*100:.2f}/{c['random']['mae_eq']*100:.2f}", flush=True)
    d = RESULTS / "slim"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag.replace(':', '')}.json").write_text(json.dumps({"N": N, "rows": rows}))


if __name__ == "__main__":
    main(sys.argv[1])
