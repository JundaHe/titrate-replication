"""T2（IMPROVE_PLAN 预注册）：用 SWE-bench Verified 官方人工工时标注给题目诊断做外部验证。
标注与任何 agent 的行为无关（<15 分钟 / 15 分钟–1 小时 / 1–4 小时 / >4 小时）。
输出 results/task_extval.json 并打印。
"""
from budgetcert.paths import RESULTS, DATA
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.method_v1 import P2
from budgetcert.core.compare_all import load, ROOT
from budgetcert.core.splits import date_order

LV = {"<15 min fix": 0, "15 min - 1 hour": 1, "1-4 hours": 2, ">4 hours": 3}


def boot_sp(x, y, q=2000):
    r = spearmanr(x, y).statistic
    n = len(x)
    bo = [spearmanr(x[i], y[i]).statistic for i in (np.random.default_rng(200 + k).integers(0, n, n) for k in range(q))]
    return float(r), float(np.quantile(bo, .025)), float(np.quantile(bo, .975))


def main():
    Y, full = load("indep_verified"); n, N = Y.shape
    ids = json.loads((DATA / "indep_verified/metadata.json").read_text())["instance_ids"]
    df = pd.read_parquet(DATA / "swebench_verified_meta.parquet").set_index("instance_id")
    lev = np.array([LV[df.loc[i, "difficulty"]] if i in df.index else -1 for i in ids])
    ok = lev >= 0
    a, b, th = fit_2pl_lam(Y, 10.0)
    P = P2(a[None, :], b[None, :], th[:, None])
    info = (a[None, :] ** 2 * P * (1 - P)).sum(0)
    out = {"n_tasks": int(N), "matched": int(ok.sum()),
           "bank_share_ge1h": float(np.mean(lev[ok] >= 2)), "bank_share_lt15": float(np.mean(lev[ok] == 0))}
    out["spearman_b_vs_human"] = boot_sp(b[ok], lev[ok])
    out["spearman_a_vs_human"] = boot_sp(a[ok], lev[ok])
    out["spearman_info_vs_human"] = boot_sp(info[ok], lev[ok])
    out["spearman_passrate_vs_human"] = boot_sp(Y.mean(0)[ok], lev[ok])
    dead = (Y.max(0) == 0) & ok                      # 没有任何 agent 做对
    zero = (info < 0.01 * info.max()) & ok           # 信息量接近 0（含必过与必挂）
    od = date_order("indep_verified"); recent = od[-max(3, n // 4):]
    sat = (Y[recent].min(0) == 1) & ok               # 最近四分之一的 agent 全部做对
    for nm, m in (("dead", dead), ("info_zero", zero), ("saturated", sat)):
        out[nm] = {"n": int(m.sum()), "share_ge1h": float(np.mean(lev[m] >= 2)) if m.any() else None,
                   "share_lt15": float(np.mean(lev[m] == 0)) if m.any() else None,
                   "mean_level": float(np.mean(lev[m])) if m.any() else None}
    out["level_counts"] = {k: int((lev[ok] == v).sum()) for k, v in LV.items()}
    out["mean_b_by_level"] = {k: float(b[ok][lev[ok] == v].mean()) for k, v in LV.items() if (lev[ok] == v).any()}
    out["mean_a_by_level"] = {k: float(a[ok][lev[ok] == v].mean()) for k, v in LV.items() if (lev[ok] == v).any()}
    out["mean_pass_by_level"] = {k: float(Y.mean(0)[ok][lev[ok] == v].mean()) for k, v in LV.items() if (lev[ok] == v).any()}
    (RESULTS / "task_extval.json").write_text(json.dumps(out, indent=1))
    print(f"匹配 {out['matched']}/{N} 题；全库 ≥1 小时占 {out['bank_share_ge1h']:.3f}、<15 分钟占 {out['bank_share_lt15']:.3f}")
    for k in ("spearman_b_vs_human", "spearman_a_vs_human", "spearman_info_vs_human", "spearman_passrate_vs_human"):
        r, lo, hi = out[k]; print(f"  {k}: {r:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("  区间不含 0" if lo > 0 or hi < 0 else ""))
    for nm in ("dead", "info_zero", "saturated"):
        v = out[nm]; print(f"  {nm}: {v['n']} 题，≥1 小时占 {v['share_ge1h']}, <15 分钟占 {v['share_lt15']}, 平均等级 {v['mean_level']}")
    print("  各等级平均难度 b:", {k: round(v, 2) for k, v in out["mean_b_by_level"].items()})
    print("  各等级平均区分度 a:", {k: round(v, 2) for k, v in out["mean_a_by_level"].items()})
    print("  各等级平均通过率:", {k: round(v, 3) for k, v in out["mean_pass_by_level"].items()})


if __name__ == "__main__":
    main()
