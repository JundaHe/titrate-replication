# Toolathlon: fixed-budget table (22 agents, 108 tasks, 3 attempts per task)

Every method sees the majority outcome of each agent-task pair; the reference score is the mean pass rate over
the three attempts (same rule as Terminal-Bench 2.0). 30 random 75/25 agent splits (16 calibration agents,
6 test agents). MAE in percentage points; tau: Kendall correlation among a split's 6 test agents (15 pairs),
ties in the prediction broken at random as in paper_tables/main_table.py. Bold: best in the column among
methods with at least 15 splits. † / *: significantly worse / better than TITRATE (paired bootstrap
over splits, 95%, `main_table.sig`). `splits`: number of splits the method produced (splits with a defined tau).

## K = 22 tasks (20% of 108)

| Method | MAE | tau | splits | tau range over tie-breaking seeds | splits with tied predictions |
|---|---:|---:|---:|---:|---:|
| tinyBenchmarks | 6.83† | 0.660† | 30 (30) | 0.660-0.660 | 0 |
| CTT subset | 3.91† | 0.747† | 30 (30) | 0.748-0.761 | 22 |
| Mid-range static subset | 3.33† | 0.802 | 30 (30) | 0.799-0.806 | 10 |
| PTA-IRT | 6.80† | 0.745† | 30 (30) | 0.745-0.745 | 0 |
| Fluid | 3.50† | 0.719† | 30 (30) | 0.717-0.720 | 2 |
| ATLAS | 4.01† | 0.723† | 30 (30) | 0.723-0.723 | 0 |
| TITRATE | **2.89** | **0.839** | 30 (30) | 0.839-0.839 | 0 |

## K = 11 tasks (10% of 108)

| Method | MAE | tau | splits | tau range over tie-breaking seeds | splits with tied predictions |
|---|---:|---:|---:|---:|---:|
| tinyBenchmarks | 8.26† | 0.626 | 30 (30) | 0.621-0.629 | 4 |
| CTT subset | 4.56† | 0.690 | 30 (30) | 0.678-0.696 | 22 |
| Mid-range static subset | 5.28† | 0.610 | 30 (30) | 0.602-0.622 | 26 |
| PTA-IRT | 10.46† | 0.543 | 30 (30) | 0.541-0.544 | 3 |
| Fluid | 5.18† | 0.618 | 30 (30) | 0.612-0.621 | 9 |
| ATLAS | 5.08† | **0.692** | 30 (30) | 0.692-0.692 | 0 |
| TITRATE | **3.95** | 0.674 | 30 (30) | 0.674-0.678 | 3 |

## Check: Terminal-Bench 2.0 at K = 18

`stored`: results/ as the paper table reads them. `re-run`: the wrappers used for Toolathlon, run on `tb2`
(results/rebuttal/toolathlon_table4/tb2_check/). Fluid, ATLAS and TITRATE were not re-run (their Toolathlon
outputs already existed); for them only the stored value is recomputed.

| Method | paper MAE | stored MAE | stored tau | re-run MAE | re-run tau | re-run splits | max abs diff of per-split MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| tinyBenchmarks | 5.33 | 5.33 | 0.834 | 5.33 | 0.834 | 30 | 0.000 |
| CTT subset | 4.58 | 4.58 | 0.845 | 4.58 | 0.845 | 30 | 0.000 |
| Mid-range static subset | 5.50 | 5.50 | 0.818 | 5.50 | 0.818 | 30 | 0.000 |
| PTA-IRT | 4.55 | 4.55 | 0.868 | 4.55 | 0.867 | 30 | 0.010 |
| Fluid | 3.05 | 3.05 | 0.896 | not re-run | | | |
| ATLAS | 3.04 | 3.04 | 0.902 | not re-run | | | |
| TITRATE | 3.01 | 3.01 | 0.908 | not re-run | | | |

## Notes

- Each split has 6 test agents, so a split's tau is computed on 15 pairs; with tied predictions the generator breaks
  ties at random from one stream seeded once per table, so the third decimal of tau depends on the position of the
  column in the table (range over 20 other seeds shown above). Differences in tau smaller than about 0.02 between
  rows are inside this noise or not significant; only the marked cells are significant.
- PTA-IRT's official code is not bit-deterministic on CPU: on Terminal-Bench 2.0 the re-run reproduces the stored
  mean MAE to two decimals but individual predictions move by up to 0.5 points.
- tinyBenchmarks (epochs = 300, the setting the table uses) trained on all 30 Toolathlon splits; its dimension
  selection uses 4 validation agents out of the 16 calibration agents.

