"""Q3 判定：等预算下的配对比较（ours vs uniform / rand1 / tasks_only），以及与"完整跑一遍单次评测"的比较。"""
from budgetcert.paths import RESULTS
import json
import numpy as np
from pathlib import Path

R = (RESULTS / "runs_joint")


def boot(dif, q=2000):
    bo = np.array([dif[np.random.default_rng(31 + k).integers(0, len(dif), len(dif))].mean() for k in range(q)])
    return float(dif.mean()), float(np.quantile(bo, .025)), float(np.quantile(bo, .975))


out = {}
for f in sorted(R.glob("tb*.json")):
    d = json.loads(f.read_text()); N = d["N"]; CH = d["CHECK"]; rows = d["rows"]
    lab = f.stem.replace("tb", "TB ").replace("2_1", "2.1") + (".0" if f.stem in ("tb2", "tb3", "tb4") else "")
    print(f"\n{lab}（{d['n_agents']} agents × {N} 题，一次完整单跑 = {N} 次运行，{len(rows)} 次划分）")
    tab = {}
    for C in CH:
        line = []
        for arm in ("rand1", "uniform", "tasks_only", "ours"):
            line.append(np.array([r["arms"][arm][str(C)]["mae"] for r in rows]) * 100)
        m, u, t, o = line
        res = {"mae": {a: float(x.mean()) for a, x in zip(("rand1", "uniform", "tasks_only", "ours"), line)}}
        for nm, other in (("vs_uniform", u), ("vs_rand1", m), ("vs_tasks_only", t)):
            res[nm] = boot(o - other)
        tab[C] = res
        sig = lambda v: ("↓" if v[2] < 0 else ("↑" if v[1] > 0 else "="))
        print(f"  {C:4d} ({C/N:.2f}N)  rand1 {m.mean():5.2f}  uniform {u.mean():5.2f}  tasks_only {t.mean():5.2f}  "
              f"ours {o.mean():5.2f} | ours−uniform {res['vs_uniform'][0]:+.2f}{sig(res['vs_uniform'])} "
              f"ours−rand1 {res['vs_rand1'][0]:+.2f}{sig(res['vs_rand1'])}")
    # 与完整单跑（uniform @ B=N）比较
    Cn = min(CH, key=lambda c: abs(c - N))
    base = np.array([r["arms"]["uniform"][str(Cn)]["mae"] for r in rows]) * 100
    print(f"  完整跑一遍单次评测（{Cn} 次运行）MAE = {base.mean():.2f} 点；哪些更省的预算能打平：")
    best = None
    for C in [c for c in CH if c < Cn]:
        o = np.array([r["arms"]["ours"][str(C)]["mae"] for r in rows]) * 100
        v = boot(o - base)
        print(f"    ours @ {C} 次（{C/N:.2f}N）: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" + ("  显著更准" if v[2] < 0 else ("  显著更差" if v[1] > 0 else "  打平")))
        if v[1] <= 0 and best is None:
            best = C
    out[lab] = {"N": N, "n_agents": d["n_agents"], "full1pass_mae": float(base.mean()),
                "tab": {str(k): v for k, v in tab.items()}, "first_budget_matching_full1pass": best}
(R / "summary.json").write_text(json.dumps(out, indent=1))
