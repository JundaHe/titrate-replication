# Toolathlon rows for the main-text tables

22 models, 108 tasks, three attempts per task; 30 random 75/25 agent splits; [6] test agents per split.
A task run = all three attempts (as on Terminal-Bench 2.0). Shares are the mean over splits of the share of test agents within the tolerance.

## Table 3 (operating) row, four-point tolerance

| Benchmark (tasks) | fifth: tasks | random | TITRATE | ATLAS se<=0.1: tasks | met | TITRATE rule: tasks | met |
|---|---|---|---|---|---|---|---|
| Toolathlon (108) | 22 | 0.42 | 0.75 | 55 | 0.80 | 49 | 0.94 |

- random = majority-label pass rate of one uniform random subset per split (seed 90000+rep), the arm the paper's Terminal-Bench row uses. Mean over 100 further random subsets per split: 0.40. Scored on the attempt-level pass rate of the same tasks instead: 0.53 (expected over 100 subsets 0.48).
- TITRATE fixed minus random at 22 tasks, share within four points: +0.33 [+0.24, +0.41] (paired bootstrap over splits). MAE: random 6.08, random attempt-level 4.95, TITRATE 2.89 points.
- ATLAS: official 03 path cut at the first item >= 30 with SE <= threshold, official 04 p-IRT; 30 splits; items 10-90%: [30, 75]; share of agents whose path ended without reaching SE <= 0.1: 0.47; skipped agents 0.00; cleaned bank 73 tasks on average.

| ATLAS threshold | tasks [10-90%] | MAE | <=4 | <=3 | <=2 |
|---|---|---|---|---|---|
| 0.3 | 34.6 [30, 54] | 3.47 | 0.64 | 0.54 | 0.40 |
| 0.2 | 46.0 [30, 74] | 3.08 | 0.69 | 0.61 | 0.42 |
| 0.1 | 55.3 [30, 75] | 2.54 | 0.80 | 0.71 | 0.51 |

Fixed budgets, share within 4 / 3 / 2 points:

| tasks | random | random (attempt-level) | TITRATE fixed |
|---|---|---|---|
| 11 | 0.31 / 0.17 / 0.16 | 0.39 / 0.27 / 0.18 | 0.65 / 0.51 / 0.33 |
| 22 | 0.42 / 0.28 / 0.24 | 0.53 / 0.39 / 0.24 | 0.75 / 0.63 / 0.46 |
| 49 | 0.66 / 0.52 / 0.36 | 0.79 / 0.64 / 0.44 | 0.92 / 0.73 / 0.57 |
| 67 | 0.78 / 0.62 / 0.39 | 0.88 / 0.76 / 0.59 | 0.96 / 0.85 / 0.63 |
| 98 | 0.93 / 0.83 / 0.69 | 0.99 / 0.99 / 0.94 | 0.96 / 0.92 / 0.81 |

## Table 2 (stop) row

| eps | tasks | runs | met | fixed (per-split count, as in Table 2) | fixed (overall mean count) | met - fixed [95%] | splits that ran every task |
|---|---|---|---|---|---|---|---|
| 4 | 48.7 | 146 | 0.94 | 0.92 | 0.92 (K=49) | +0.02 [+0.00, +0.04] | 0/30 |
| 3 | 67.1 | 201 | 0.92 | 0.88 | 0.85 (K=67) | +0.04 [+0.01, +0.08] | 0/30 |
| 2 | 97.6 | 293 | 0.78 | 0.79 | 0.81 (K=98) | -0.01 [-0.05, +0.02] | 13/30 |

## Table ttt (ranking): tasks per test agent to reach a target Kendall tau with the official pass-rate order

Every method ranked by its own predicted full-benchmark pass rate; point [95% split-bootstrap interval]; n.r. = the mean curve never reaches the target.

| Target | Fluid (score) | ATLAS (score) | TITRATE |
|---|---|---|---|
| 0.8 | 42 [17, 59] | 39 [19, 45] | 20 [15, 23] |
| 0.85 | 55 [30, 63] | 46 [32, 61] | 22 [17, 33] |
| 0.9 | 62 [52, 75] | 61 [45, n.r.] | 35 [22, 84] |
| 0.95 | n.r. | n.r. | n.r. |

Mean Kendall tau over splits at selected budgets, the maximum of the mean curve, and tau with every task run (mean [95% CI], sd over splits):

| Method | 11 | 22 | 32 | 54 | 81 | 108 | max (at K) | all tasks: mean [CI], sd |
|---|---|---|---|---|---|---|---|---|
| Fluid (score) | 0.619 | 0.717 | 0.778 | 0.830 | 0.923 | 0.928 | 0.937 (86) | 0.928 [0.893, 0.959], sd 0.093 |
| ATLAS (score) | 0.692 | 0.723 | 0.776 | 0.888 | 0.918 | 0.920 | 0.932 (66) | 0.920 [0.871, 0.964], sd 0.126 |
| Ours | 0.676 | 0.839 | 0.874 | 0.896 | 0.928 | 0.925 | 0.932 (80) | 0.925 [0.889, 0.957], sd 0.094 |

Paired bootstrap, baseline minus TITRATE tasks [2.5%, 97.5%], share of resamples where TITRATE needs fewer:

- Fluid (score): tau 0.8: [1, 38], 0.99; tau 0.85: [11, 39], 1.00; tau 0.9: [-20, 40], 0.93; tau 0.95: [-inf, inf], 0.15
- ATLAS (score): tau 0.8: [4, 25], 0.99; tau 0.85: [10, 36], 1.00; tau 0.9: [-17, 60], 0.93; tau 0.95: [-inf, inf], 0.16
