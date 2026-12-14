"""X5：论文声明的主检验族的 Holm 校正，从既有逐划分结果重算。

族的定义照抄论文（sec:baselines）：分数误差 vs ATLAS 的估计器、vs 随机子集，
四个单次尝试榜单，每档 ≥4 题的预算。每格一个配对自助 p 值，然后对整族做 Holm。
不跑任何新实验；只读 results/。
"""
from budgetcert.paths import RESULTS, WORK
import json
import numpy as np
from pathlib import Path

NR = RESULTS
ORDER_A = ["SWE-bench Verified", "SWE-bench Lite", "CORE-bench Hard", "τ-bench airline"]
TGA = {"SWE-bench Verified": "indep_verified", "SWE-bench Lite": "indep_lite",
       "CORE-bench Hard": "halcorebench_hard", "τ-bench airline": "haltaubench_airline"}
B = 10000


def ours_split(o, K):
    d = json.loads((NR / f"score_pred_v12/{TGA[o]}.json").read_text())
    return np.array([np.mean(np.abs(np.array(r["K"][str(K)]["mix"]) - np.array(r["truth"]))) for r in d["rows"]])


def atlas_split(o, K):
    v = []
    for rep in range(30):
        f = WORK / f"atlas_work/{TGA[o]}_r{rep:02d}/pirt.json"
        if not f.exists():
            v.append(np.nan); continue
        d = json.loads(f.read_text())["K"].get(str(K))
        v.append(np.mean(np.abs(np.array(d["pred"]) - np.array(d["truth"]))) if d else np.nan)
    v = np.array(v)
    return v if np.isfinite(v).sum() >= 28 else None


_SB = None
TAG_FULL = {"SWE-bench Verified": "indep_verified", "SWE-bench Lite": "indep_lite",
            "CORE-bench Hard": "hal:corebench_hard", "τ-bench airline": "hal:taubench_airline"}


def rand_split(o, K):
    """随机子集基线的逐划分误差，来自 Fluid 官方 random_accuracy（score_baselines.json）。"""
    global _SB
    if _SB is None:
        _SB = json.loads((NR / "score_baselines.json").read_text())
    rows = _SB.get(TAG_FULL[o], {}).get("random", {}).get(str(K))
    if rows is None:
        return None
    v = np.array([np.mean(np.abs(np.array(r["pred"]) - np.array(r["truth"]))) if r else np.nan for r in rows])
    return v if np.isfinite(v).sum() >= 28 else None


def boot_p(diff, seed=0):
    """配对自助的双侧 p：diff = ours − baseline，负值表示我们更好。"""
    d = diff[np.isfinite(diff)]
    g = np.random.default_rng(seed)
    bs = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(B)])
    p = 2 * min((bs >= 0).mean(), (bs <= 0).mean())
    return float(min(1.0, (p * B + 1) / (B + 1))), float(d.mean())


def holm(ps, alpha=0.05):
    idx = np.argsort(ps)
    m = len(ps)
    rej = np.zeros(m, bool)
    for rank, i in enumerate(idx):
        if ps[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


def main():
    SC = json.loads((NR / "score_compare.json").read_text())
    cells = []
    for o in ORDER_A:
        if o not in SC:
            continue
        for K in sorted(SC[o]["cells"], key=int):
            if int(K) < 4:
                continue
            ours = ours_split(o, int(K))
            for bl, fn in (("ATLAS", atlas_split), ("Random", rand_split)):
                v = fn(o, int(K))
                if v is None:
                    continue
                p, d = boot_p(ours - v)
                cells.append({"bench": o, "K": int(K), "baseline": bl, "p": p, "diff": d * 100})
    if not cells:
        print("找不到可用的格子，检查 score_compare.json 的结构"); return
    ps = np.array([c["p"] for c in cells])
    rej = holm(ps)
    print(f"族的实际大小：{len(cells)} 格（论文声明 36）")
    for grp in ("ATLAS", "Random"):
        sub = [(c, r) for c, r in zip(cells, rej) if c["baseline"] == grp]
        n = len(sub)
        un_better = sum(1 for c, _ in sub if c["p"] <= 0.05 and c["diff"] < 0)
        un_worse = sum(1 for c, _ in sub if c["p"] <= 0.05 and c["diff"] > 0)
        h_better = sum(1 for c, r in sub if r and c["diff"] < 0)
        h_worse = sum(1 for c, r in sub if r and c["diff"] > 0)
        print(f"\nvs {grp}：{n} 格　未校正 我们更好 {un_better}、更差 {un_worse}"
              f"　Holm 后 我们更好 {h_better}、更差 {h_worse}")
        for c, r in sorted(sub, key=lambda x: x[0]["p"]):
            mark = "Holm 显著" if r else ("未校正显著" if c["p"] <= 0.05 else "打平")
            print(f"   {c['bench'][:18]:18s} K={c['K']:4d}  差 {c['diff']:+.3f} 点  p={c['p']:.4f}  {mark}")
    flip = [c for c, r in zip(cells, rej) if c["p"] <= 0.05 and not r]
    print(f"\n校正后由显著变打平的格子：{len(flip)} 个"
          + ("".join(f"\n   {c['bench']} K={c['K']} vs {c['baseline']} (p={c['p']:.4f})" for c in flip) if flip else ""))


if __name__ == "__main__":
    main()
