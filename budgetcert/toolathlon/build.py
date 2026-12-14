"""Build the Toolathlon response data from hkust-nlp/Toolathlon-Trajectories (CC-BY-4.0).

Each raw file `{model}_{run}.jsonl` holds one line per task; `task_status` is a JSON string whose `evaluation` field
is the verdict (true = pass).  A missing line or a null verdict is a failed run (the agent produced no verifiable
result), which is how the leaderboard counts it.  Output, like indep_tbench2:
  DATA/indep_toolathlon/successes.npy, trials.npy   (models x tasks; trials = recorded runs)
  DATA/indep_toolathlon/matrix.csv                   (per-cell pass rate)
  DATA/indep_toolathlon/task_cost.npy                (mean agent cost in USD per cell, NaN if absent)
  DATA/indep_toolathlon/metadata.json
Usage: python -m budgetcert.toolathlon.build
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from budgetcert.certificate.cert_eval import DATA

RAW = DATA / "raw_toolathlon"
OUT = DATA / "indep_toolathlon"


def main():
    runs = defaultdict(dict); tasks = set(); cost = defaultdict(list); status = defaultdict(int)
    for f in sorted(RAW.glob("*.jsonl")):
        model, run = f.stem.rsplit("_", 1)
        for line in open(f):
            d = json.loads(line)
            t = d["task_name"]; tasks.add(t)
            st = json.loads(d["task_status"]) if isinstance(d["task_status"], str) else d["task_status"]
            ev = st.get("evaluation"); status[repr(ev)] += 1
            runs[(model, int(run))][t] = bool(ev is True)
            try:
                c = json.loads(d["agent_cost"])["total_cost"] if isinstance(d["agent_cost"], str) else d["agent_cost"]["total_cost"]
                cost[(model, t)].append(float(c))
            except Exception:
                pass
    models = sorted({m for m, _ in runs}); tasks = sorted(tasks)
    S = np.zeros((len(models), len(tasks)), int); T = np.zeros_like(S); C = np.full(S.shape, np.nan)
    for (m, r), res in runs.items():
        i = models.index(m)
        for j, t in enumerate(tasks):
            T[i, j] += 1; S[i, j] += int(res.get(t, False))
    for (m, t), v in cost.items():
        C[models.index(m), tasks.index(t)] = float(np.mean(v))
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "successes.npy", S); np.save(OUT / "trials.npy", T); np.save(OUT / "task_cost.npy", C)
    np.savetxt(OUT / "matrix.csv", S / T, delimiter=",", fmt="%.6f")
    meta = dict(benchmark="Toolathlon (hkust-nlp/Toolathlon-Trajectories, CC-BY-4.0)", n_agents=len(models), n_items=len(tasks),
                agents=models, instance_ids=tasks, runs_per_model={m: int(sum(1 for (mm, _) in runs if mm == m)) for m in models},
                verdict_counts=dict(status),
                note="missing task line or non-true verdict counted as a failed run; cost = mean agent_cost.total_cost over runs")
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=1))
    rate = (S / T).mean(1)
    print("models", len(models), "tasks", len(tasks), "trials", np.unique(T, return_counts=True), "verdicts", dict(status))
    for m, p1, p3 in sorted(zip(models, rate, (S > 0).mean(1)), key=lambda x: -x[1]):
        print(f"{m:26s} pass@1 {100 * p1:5.1f}  pass@3 {100 * p3:5.1f}")


if __name__ == "__main__":
    main()
