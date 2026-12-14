"""F1 的决定性补充：区分度 a 在**同一实现**下的稳定性。
把校准 agent 随机切成两半，各自拟合（不收缩），比较两半估出的 a 与 b 的相关。
若 a 的相关也很低，说明 a 在这个池子规模下本就估不准（支持收缩），而不是实现差异。
用法：python a_stability.py；输出 results/a_stability.json
"""
from budgetcert.paths import RESULTS
import json
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.compare_all import load, ROOT
from budgetcert.core.splits import get_split

TAGS = [("indep_verified", "Verified"), ("indep_lite", "Lite"), ("hal:corebench_hard", "CORE"),
        ("hal:taubench_airline", "tau-bench"), ("tb2", "TB 2.0")]


def main():
    out = {}
    for tag, lab in TAGS:
        Y, _ = load(tag); n, N = Y.shape
        ra, rb, rs = [], [], []
        for rep in range(10):
            trn, _ = get_split(tag, n, rep)
            q = np.random.default_rng(4400 + rep).permutation(len(trn))
            A, B = trn[q[: len(trn) // 2]], trn[q[len(trn) // 2:]]
            a1, b1, _ = fit_2pl_lam(Y[A], 0.01)
            a2, b2, _ = fit_2pl_lam(Y[B], 0.01)
            ra.append(pearsonr(a1, a2)[0]); rs.append(spearmanr(a1, a2).statistic); rb.append(pearsonr(b1, b2)[0])
        out[lab] = {"n_cal": int(len(trn)), "a_pearson": float(np.mean(ra)), "a_spearman": float(np.mean(rs)),
                    "b_pearson": float(np.mean(rb))}
        print(f"{lab}（每半 {len(trn)//2} 个 agent）: a 两半相关 {np.mean(ra):+.3f}（Spearman {np.mean(rs):+.3f}）  b 两半相关 {np.mean(rb):+.3f}", flush=True)
    (RESULTS / "a_stability.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
