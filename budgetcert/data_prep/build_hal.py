"""把 HAL 的逐题成败拼成 agent×题矩阵，供 §89 的端到端对比用。

一份提交给出 successful_tasks 与 failed_tasks 两个列表，并集就是它跑过的题。不同提交跑的题不完全相同
（有的只跑子集、有的中途失败），所以要先定一个公共题集：取被至少 COVER 比例的提交覆盖的题，
再只留在这些题上覆盖率足够的提交。两个阈值都写在下面，避免"先看结果再定阈值"。

判据：一个 benchmark 要进 §89，需要 >=20 个 agent、>=30 道公共题、且矩阵有足够的通过率方差
（全 0 或全 1 的行列没有信息）。达不到的如实剔除并写明原因。
"""
from budgetcert.paths import DATA
import json, collections
import numpy as np
from pathlib import Path

SRC = (DATA / "hal")
OUT = (DATA / "hal_matrices"); OUT.mkdir(exist_ok=True)
COVER_TASK, COVER_AGENT = 0.80, 0.90     # 题要被 80% 的提交跑过；提交要覆盖 90% 的公共题
MIN_AGENTS, MIN_TASKS = 20, 30

subs = collections.defaultdict(list)
for p in sorted(SRC.glob("*.json")):
    d = json.loads(p.read_text())
    b = d["config"].get("benchmark_name") or p.name.split("_")[0]
    ok, bad = set(d["successful_tasks"]), set(d["failed_tasks"])
    if not (ok | bad):
        continue
    subs[b].append((p.stem, d["config"], ok, bad))

print(f"{'benchmark':24}{'提交':>6}{'并集题数':>10}{'公共题':>8}{'留下的提交':>11}{'通过率':>9}  判定")
for b, rows in sorted(subs.items(), key=lambda x: -len(x[1])):
    allt = collections.Counter()
    for _, _, ok, bad in rows:
        allt.update(ok | bad)
    n0 = len(rows)
    tasks = sorted(t for t, c in allt.items() if c >= COVER_TASK * n0)
    if not tasks:
        print(f"{b:24}{n0:>6}{len(allt):>10}{0:>8}{0:>11}{'—':>9}  无公共题")
        continue
    ts = set(tasks)
    keep = [(nm, cfg, ok, bad) for nm, cfg, ok, bad in rows
            if len((ok | bad) & ts) >= COVER_AGENT * len(tasks)]
    if len(keep) < MIN_AGENTS or len(tasks) < MIN_TASKS:
        print(f"{b:24}{n0:>6}{len(allt):>10}{len(tasks):>8}{len(keep):>11}{'—':>9}  "
              f"不足（需 ≥{MIN_AGENTS} agent、≥{MIN_TASKS} 题）")
        continue
    ti = {t: j for j, t in enumerate(tasks)}
    Y = np.full((len(keep), len(tasks)), np.nan)
    for i, (nm, cfg, ok, bad) in enumerate(keep):
        for t in ok & ts:
            Y[i, ti[t]] = 1.0
        for t in bad & ts:
            Y[i, ti[t]] = 0.0
    # 少量缺格用该题的均值填，缺格比例要报出来
    miss = float(np.isnan(Y).mean())
    col = np.nanmean(Y, 0)
    idx = np.where(np.isnan(Y))
    Y[idx] = np.nan_to_num(col[idx[1]])
    pr = Y.mean()
    var_ok = Y.mean(1).std() > 0.02
    print(f"{b:24}{n0:>6}{len(allt):>10}{len(tasks):>8}{len(keep):>11}{pr:>9.3f}  "
          f"{'收' if var_ok else '弃（能力方差过小）'}  缺格 {miss:.1%}")
    if var_ok:
        np.save(OUT / f"{b}_Y.npy", Y)
        meta = {"benchmark": b, "n_agents": len(keep), "n_tasks": len(tasks),
                "tasks": tasks, "missing_frac": miss,
                "agents": [{"run": nm, "agent": cfg.get("agent_name"),
                            "model": cfg.get("agent_args", {}).get("model_name"),
                            "date": cfg.get("date")} for nm, cfg, _, _ in keep]}
        (OUT / f"{b}_meta.json").write_text(json.dumps(meta, indent=1))

print(f"\n存到 {OUT}")
for f in sorted(OUT.glob("*_Y.npy")):
    Y = np.load(f)
    print(f"  {f.stem:34} {Y.shape[0]:>4} agents x {Y.shape[1]:>4} tasks  "
          f"通过率 {Y.mean():.3f}  能力全距 {Y.mean(1).min():.3f}–{Y.mean(1).max():.3f}")
