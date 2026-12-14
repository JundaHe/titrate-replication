# Data

Every directory under `data/` holds one benchmark's outcomes, rebuilt from its public leaderboard records.
`matrix.csv` has one row per agent and one column per task. `metadata.json` lists the task ids (`instance_ids`) and
the agents, with their submission date (used by the time split) and scaffold family.

| Directory | Benchmark | Agents x tasks | Notes |
|---|---|---|---|
| `indep_verified` | SWE-bench Verified | 174 x 500 | `cost_usd.npy`: per-task dollar cost for the submissions that release it |
| `indep_lite` | SWE-bench Lite | 84 x 300 | |
| `indep_full` | SWE-bench Full | 24 x 2294 | |
| `hal_matrices` | HAL leaderboard: CORE-bench Hard, tau-bench airline | 66 x 45, 47 x 50 | `<bench>_Y.npy` and `<bench>_meta.json`; `ours_corebench_hard`, `ours_taubench_airline` hold the same outcomes as `matrix.csv` |
| `indep_tbench` | Terminal-Bench 1.0 | 20 x 80 | cell value is the share of successful attempts; `indep_tbench_bin` is its majority label |
| `indep_tbench2` | Terminal-Bench 2.0 | 127 x 89 | `successes.npy` and `trials.npy` per agent--task pair; `matrix_bin.csv` majority label; `matrix_single.csv` first attempt |
| `indep_tbench2_1`, `indep_tbench3`, `indep_tbench4` | Terminal-Bench 2.1, 3.0, 4.0 | 22 x 89, 12 x 74, 18 x 66 | as Terminal-Bench 2.0, plus `attempts.npy` |
| `indep_toolathlon` | Toolathlon | 22 x 108 | three attempts per pair; `task_cost.npy`: mean reported dollar cost per agent--task pair |
| `ours_tb2`, `ours_tb2mean`, `ours_tb2x1` | Terminal-Bench 2.0 in the input format of the PTA-IRT baseline | | |
| `folds/` | fixed agent splits | | `ours_<bench>_r30_c<c>/fold_<rep>.json`: the 30 historical/test splits used by every method |

`quality_weight.npy` and `summary_mask.npy` are all-zero placeholders that the PTA-IRT package expects when no
trajectory summaries are used. Its `summary_embeddings.pt` placeholder (zeros of shape agents x tasks x 384) is not
included; create it with

```python
import json, numpy as np, torch
d = "data/indep_lite"
n_agents, n_tasks = np.loadtxt(f"{d}/matrix.csv", delimiter=",").shape
torch.save(torch.zeros(n_agents, n_tasks, 384), f"{d}/summary_embeddings.pt")
```

The raw trajectories and leaderboard downloads are not included. `budgetcert/data_prep/` rebuilds the matrices from
the leaderboards.
