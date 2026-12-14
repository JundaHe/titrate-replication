"""10% 对比：每个 baseline 用题库的 10%，我们的自适应方法事先定题数去达到同样的排名准确度，看少用多少题。

全部数字来自各方法官方代码的输出（compare_all.py 的读取函数），我们的方法来自 cert_eval.py（results/cert_eval_full）。
同一套 30 次划分、同一个真值（全题库通过率；TB2 为五次尝试平均）、同一个指标（Kendall τ-b，随机打破平局）。

两张表：
  表 1  固定 10% 预算下各方法的平均 τ（ATLAS 取官方出题路径的前 10% 道；另列 ATLAS 按其论文阈值自己停下的结果）
  表 2  对每个 baseline b：目标 = b 在 10% 预算下的平均 τ。我们的方法只用已有 agent 选 K（不看新 agent 的答案），
        报平均题数、实测平均 τ、30 次划分里我们 ≥ b 的次数。两个版本：
          中位校准   证书 − 内部分裂误差的中位数 ≥ 目标（瞄准"平均打平"）
          90% 校准   证书 − 内部分裂误差的 90% 分位 ≥ 目标（瞄准"九成划分不输"）
"""
import json, glob, collections
import numpy as np
from pathlib import Path
from budgetcert.core.compare_all import load, fluid, atlas_paths, pta, tau, BENCH, NR, ROOT, OURS_DIR

K0 = 4


def ours_full(tag):
    rows = {}
    for f in glob.glob(str(NR / f"{OURS_DIR}/{tag.replace(':', '')}_r*.json")):
        for r in json.loads(Path(f).read_text()):
            rows[r["rep"]] = r
    return rows if len(rows) == 30 else None


def pick_K(r, tgt, q):
    """只用已有 agent：证书曲线减去内部分裂误差的分位数，第一个达到目标的 K。"""
    cert = np.array(r["cert_pre"]); N = len(cert)
    cA = np.array([x[0] for x in r["inner"]]); tB = np.array([x[1] for x in r["inner"]])
    err = cA - tB                                                     # (JCAL, N)
    m = np.quantile(err, q, axis=0) if len(err) else np.full(N, np.inf)
    for K in range(K0, N + 1):
        if cert[K - 1] - m[K - 1] >= tgt:
            return K
    return N


def main(frac=0.1):
    out = []
    for tag, label, name in BENCH:
        Y, full = load(tag); n, N = Y.shape
        K10 = max(2, int(round(frac * N)))
        O, F, P = ours_full(tag), fluid(tag), pta(name, tag, Y, full)
        A = atlas_paths(tag, Y)
        base = {}                                                     # 名称 -> 每次划分的 τ（按 rep 排）
        if F:
            assert K10 in F["ks"], (tag, K10, F["ks"])
            for m, lab in (("random_acc", "Random（通过率）"), ("random_irt", "Random（IRT 能力）"), ("fluid", "Fluid")):
                base[lab] = np.array(F["tau"][f"{m}|{K10}"])
        if P:
            fr = [f for f in P if abs(P[f][0][1] - K10) <= 1]
            if fr:
                base["PTA-IRT"] = np.array([P[fr[0]][r][0] for r in range(30)])
        if len(A) >= 28:                                              # τ-bench 上 ATLAS 官方代码有 2 次划分拟合失败，记 NaN
            base["ATLAS"] = np.array([tau(full[A[r]["tst"]], np.array([A[r]["at"](i, K=K10)[0] for i in A[r]["tst"]])) if r in A else np.nan
                                      for r in range(30)])
        rec = dict(bench=label, N=N, K10=K10, frac=frac, fixed={}, match={}, atlas_stop={})
        if O:
            rec["fixed"]["我们（自适应）"] = float(np.nanmean([O[r]["obs_tau"][K10 - 1] for r in range(30)]))
        for b, v in base.items():
            rec["fixed"][b] = float(np.nanmean(v))
        if len(A) == 30:
            for e in (0.3, 0.2, 0.1):
                v = [[A[r]["at"](i, eps=e) for i in A[r]["tst"]] for r in range(30)]
                rec["atlas_stop"][e] = dict(tau=float(np.nanmean([tau(full[A[r]["tst"]], np.array([x[0] for x in v[r]])) for r in range(30)])),
                                            items=float(np.mean([np.mean([x[1] for x in v[r]]) for r in range(30)])))
        if O:
            for b, v in base.items():
                tgt = float(np.nanmean(v)); d = {"target": tgt, "n_splits": int(np.isfinite(v).sum())}
                for q, lab in ((0.5, "中位校准"), (0.9, "90% 校准")):
                    Ks = np.array([pick_K(O[r], tgt, q) for r in range(30)])
                    tt = np.array([O[r]["obs_tau"][Ks[i] - 1] for i, r in enumerate(range(30))])
                    ok = np.isfinite(v)
                    dd = tt[ok] - v[ok]; g = np.random.default_rng(0)
                    bs = [g.choice(dd, len(dd)).mean() for _ in range(4000)]
                    d[lab] = dict(items=float(Ks.mean()), tau=float(np.nanmean(tt)), not_worse=int(np.sum(dd >= 0)),
                                  diff=float(dd.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
                rec["match"][b] = d
        out.append(rec)
    return out


def fmt(out):
    L = ["## 表 1　固定 10% 预算：平均 Kendall τ（30 次划分）\n",
         "| 方法 | " + " | ".join(f"{r['bench']}（{r['K10']} 题）" for r in out) + " |",
         "|---|" + "---|" * len(out)]
    meths = list(dict.fromkeys(m for r in out for m in r["fixed"]))
    for m in meths:
        L.append(f"| {m} | " + " | ".join(f"{r['fixed'][m]:.3f}" if m in r["fixed"] else "跑中" for r in out) + " |")
    L.append("\nATLAS 按其论文阈值自己停下（至少 30 题）：平均 τ / 平均题数\n")
    L.append("| ε | " + " | ".join(r["bench"] for r in out) + " |\n|---|" + "---|" * len(out))
    for e in (0.3, 0.2, 0.1):
        L.append(f"| {e} | " + " | ".join(f"{r['atlas_stop'][e]['tau']:.3f} / {r['atlas_stop'][e]['items']:.1f}"
                                          if e in r["atlas_stop"] else "跑中" for r in out) + " |")
    L.append("\n## 表 2　达到 baseline 在 10% 时的平均 τ，我们事先定题数要多少题\n")
    L.append("每格：我们的平均题数（占 10% 题数的比例）/ 我们的实测平均 τ / 30 次里不输于该 baseline 的次数\n")
    for lab in ("中位校准", "90% 校准"):
        L.append(f"\n**{lab}**\n\n| 对手（10% 题数） | " + " | ".join(f"{r['bench']}" for r in out) + " |\n|---|" + "---|" * len(out))
        bs = list(dict.fromkeys(b for r in out for b in r["match"]))
        for b in bs:
            cells = []
            for r in out:
                if b not in r["match"]:
                    cells.append("跑中"); continue
                d = r["match"][b]; x = d[lab]
                cells.append(f"{x['items']:.1f}（{x['items']/r['K10']:.0%}）/ 差 {x['diff']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}] / {x['not_worse']}/{d['n_splits']}")
            L.append(f"| {b} | " + " | ".join(cells) + " |")
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    for fr, name in ((0.1, "match10"), (0.2, "match20")):
        o = main(fr)
        (NR / f"{name}.json").write_text(json.dumps(o, indent=1, default=str))
        s = fmt(o); (NR / f"{name}.md").write_text(s); print(f"==== 追平对手 {fr:.0%} ====\n" + s)
