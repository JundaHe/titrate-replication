# Toolathlon: official baseline comparison

Same task-selection protocol as the paper's Terminal-Bench comparison: three executions per selected task, majority labels for fitting/CAT, reference score averages all three executions. Not rerun allocation.

MAE in percentage points (lower is better); Kendall τ (higher is better); mean over 30 splits.

| Method | MAE, 10% (11 tasks) | τ, 10% | MAE, 20% (22 tasks) | τ, 20% |
|---|---:|---:|---:|---:|
| Fluid | 5.18 | 0.616 | 3.50 | 0.719 |
| ATLAS | 5.08 | 0.692 | 4.01 | 0.723 |
| TITRATE | 3.95 | 0.675 | 2.89 | 0.839 |

Paired 95% intervals for TITRATE minus each baseline:

| Tasks | Baseline | ΔMAE [95% CI] | Δτ [95% CI] |
|---:|---|---|---|
| 11 | Fluid | -1.232 [-1.872, -0.607] | +0.058 [-0.003, +0.117] |
| 11 | ATLAS | -1.135 [-1.757, -0.502] | -0.017 [-0.099, +0.057] |
| 22 | Fluid | -0.612 [-1.175, -0.128] | +0.119 [+0.042, +0.204] |
| 22 | ATLAS | -1.126 [-1.536, -0.712] | +0.116 [+0.045, +0.191] |
