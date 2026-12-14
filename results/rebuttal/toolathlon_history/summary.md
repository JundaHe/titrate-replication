# Toolathlon: historical pool size (current TITRATE score-prediction pipeline)

rebuttal/history_current.run_one, unchanged, through rebuttal/toolathlon_history.py. 22 models, 108 tasks, 3 attempts
per task: binary response = majority outcome of each agent-task pair, reference score = mean pass rate over
attempts (certificate/cert_eval.load). 30 random 75/25 splits: 16 historical agents, 6 test agents per split.
Historical pools are nested (the first m of the split's 16 training agents); the test agents are fixed.
MAE in percentage points. Pool sizes 20 and 30 do not exist for Toolathlon (the full pool is 16 agents).

## 11 tasks (10% of 108)

| | 5 agents | 10 agents | 15 agents | Full pool (16 agents) |
|---|---:|---:|---:|---:|
| MAE | 5.08 | 4.40 | 4.31 | 3.95 |
| Extra error vs full pool | +1.13 | +0.45 | +0.36 | 0 |
| Paired 95% interval | [+0.19, +2.11] | [-0.09, +0.99] | [-0.02, +0.77] | -- |
| Splits worse than full pool (of 30) | 21 | 17 | 19 | -- |

Full-pool predictions equal results/score_pred_v12/indep_toolathlon.json in all 30 of 30 splits (max abs difference 1.1e-16).

## 22 tasks (20% of 108)

| | 5 agents | 10 agents | 15 agents | Full pool (16 agents) |
|---|---:|---:|---:|---:|
| MAE | 4.24 | 3.08 | 3.03 | 2.89 |
| Extra error vs full pool | +1.35 | +0.19 | +0.14 | 0 |
| Paired 95% interval | [+0.58, +2.26] | [-0.27, +0.66] | [-0.09, +0.37] | -- |
| Splits worse than full pool (of 30) | 23 | 12 | 16 | -- |

Full-pool predictions equal results/score_pred_v12/indep_toolathlon.json in all 30 of 30 splits (max abs difference 1.1e-16).

The interval is the paired bootstrap of history_current.summarize (3000 resamples of the 30 per-split differences,
seed 0, 2.5/97.5 percentiles).

## Check: Terminal-Bench 2.0 row through the same wrapper (9 tasks)

| Pool | stored MAE (history_current) | re-run MAE | splits re-run | max abs diff of per-split MAE | max abs diff of a prediction |
|---|---:|---:|---:|---:|---:|
| 5 | 7.90 | 7.90 | 30 | 0.0e+00 | 0.0e+00 |
| 15 | 4.48 | 4.48 | 30 | 0.0e+00 | 0.0e+00 |
| 20 | 4.38 | 4.38 | 30 | 0.0e+00 | 0.0e+00 |
| 30 | 4.21 | 4.21 | 30 | 0.0e+00 | 0.0e+00 |
| 95 (full) | 4.43 | 4.43 | 30 | 0.0e+00 | 0.0e+00 |

