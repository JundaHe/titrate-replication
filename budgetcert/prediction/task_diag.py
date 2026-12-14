"""L1（IMPROVE_PLAN 预注册）：题目层面的诊断——我们的模型对题库本身说了什么。
在全部 agent 上拟合（刻画题库本身，不做划分）。输出 results/task_diag.json 并打印。
"""
from budgetcert.paths import RESULTS, DATA
import json, re
import numpy as np
from pathlib import Path
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.method_v1 import P2
from budgetcert.core.compare_all import load, ROOT
from budgetcert.core.splits import date_order
from budgetcert.core import meta_prior

G = np.linspace(-4, 4, 81)


def repo_of(iid):
    return iid.split("__")[0] if "__" in iid else None


def main():
    out = {}
    for tag, lab in (("indep_verified", "SWE-bench Verified"), ("indep_lite", "SWE-bench Lite"), ("tb2", "Terminal-Bench 2.0")):
        Y, full = load(tag); n, N = Y.shape
        a, b, th = fit_2pl_lam(Y, 10.0)
        const_all = int((Y.min(0) == 1).sum()); const_none = int((Y.max(0) == 0).sum())
        P = P2(a[None, :], b[None, :], th[:, None])
        info = (a[None, :] ** 2 * P * (1 - P)).sum(0)                  # 在实际 agent 能力上的总信息
        o = np.argsort(-info); tot = info.sum()
        rec = dict(n_agents=n, n_tasks=N, const_all=const_all, const_none=const_none,
                   a_q=[float(x) for x in np.quantile(a, [.1, .5, .9])],
                   b_q=[float(x) for x in np.quantile(b, [.1, .5, .9])],
                   info_top10=float(info[o[:max(1, N // 10)]].sum() / tot),
                   info_top20=float(info[o[:max(1, N // 5)]].sum() / tot),
                   info_zero=float((info < 0.01 * info.max()).mean()))
        # (c) 仓库结构
        try:
            ids = json.loads((DATA / f"{ {'tb2':'indep_tbench2'}.get(tag, tag) }/metadata.json").read_text())["instance_ids"]
        except Exception:
            ids = []
        repos = [repo_of(x) for x in ids] if ids else []
        R = (Y - P)                                                     # 残差
        if repos and any(repos):
            rp = np.array([r if r else "?" for r in repos])
            byrepo = {r: float(b[rp == r].mean()) for r in sorted(set(rp)) if (rp == r).sum() >= 10}
            Cm = np.corrcoef(R.T)
            iu = np.triu_indices(N, 1)
            same = (rp[iu[0]] == rp[iu[1]])
            rec["repo_difficulty"] = dict(sorted(byrepo.items(), key=lambda kv: kv[1]))
            rec["resid_corr_within_repo"] = float(np.nanmean(Cm[iu][same]))
            rec["resid_corr_between_repo"] = float(np.nanmean(Cm[iu][~same]))
        # (d) 脚手架 DIF
        try:
            models, scaf = meta_prior.load(tag)
            fams = [f for f in set(scaf[:n]) if f is not None and int((scaf[:n] == f).sum()) >= 5]
            dif = {}
            rng = np.random.default_rng(0)
            for f in fams:
                m = scaf[:n] == f; k = int(m.sum())
                d = R[m].mean(0); obs = int((np.abs(d) > 0.2).sum())
                null = [int((np.abs(R[rng.choice(n, k, replace=False)].mean(0)) > 0.2).sum()) for _ in range(300)]
                dif[f] = dict(n_agents=k, n_tasks_big=obs, null_mean=float(np.mean(null)), null_sd=float(np.std(null)),
                              p=float((np.sum(np.array(null) >= obs) + 1) / 301),
                              max_task=(ids[int(np.argmax(np.abs(d)))] if ids else None), max_val=float(d[np.argmax(np.abs(d))]))
            rec["scaffold_dif"] = dif
        except Exception as e:
            rec["scaffold_dif_error"] = str(e)
        # (f) 老化
        try:
            od = date_order(tag if tag != "tb2" else "tb2"); k = max(3, n // 4)
            early, late = od[:k], od[-k:]
            rec["aging"] = dict(early_rate=float(Y[early].mean()), late_rate=float(Y[late].mean()),
                                solved_by_90pct_late=int((Y[late].mean(0) >= 0.9).sum()),
                                unsolved_by_all_late=int((Y[late].mean(0) == 0).sum()))
        except Exception as e:
            rec["aging_error"] = str(e)
        out[lab] = rec
        print(f"== {lab}: {n} agents × {N} 题")
        print(f"   a 分位 {rec['a_q']}, b 分位 {rec['b_q']}；全对题 {const_all}，全错题 {const_none}")
        print(f"   信息集中度：前 10% 的题占 {rec['info_top10']*100:.0f}%，前 20% 占 {rec['info_top20']*100:.0f}%；几乎无信息的题占 {rec['info_zero']*100:.0f}%")
        if "resid_corr_within_repo" in rec:
            print(f"   残差相关：同仓库 {rec['resid_corr_within_repo']:+.3f} vs 不同仓库 {rec['resid_corr_between_repo']:+.3f}")
        if "aging" in rec:
            print(f"   老化：最早 25% agent 通过率 {rec['aging']['early_rate']:.3f} → 最近 25% {rec['aging']['late_rate']:.3f}；被近期 agent 90% 以上解决的题 {rec['aging']['solved_by_90pct_late']}，近期 agent 全挂的题 {rec['aging']['unsolved_by_all_late']}")
        if "scaffold_dif" in rec:
            for f, v in sorted(rec["scaffold_dif"].items(), key=lambda kv: -kv[1]["n_tasks_big"])[:4]:
                print(f"   脚手架 {f}（{v['n_agents']} 个 agent）：|平均残差|>0.2 的题 {v['n_tasks_big']}（随机同规模 {v['null_mean']:.0f}±{v['null_sd']:.0f}，p={v['p']:.3f}），最极端 {v['max_task']} {v['max_val']:+.2f}")
    (RESULTS / "task_diag.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
