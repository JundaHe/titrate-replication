# Oracle lower bound on the task count

`m_pop`: smallest m at which the mean over test agents of P_i(m) >= 0.95 (Table 2's criterion), mean over the 30 splits. `m_agent`: mean over agents of the smallest m with P_i(m) >= 0.95. `TITRATE`: the paper's mean stopping count (Table 2) and its realised share. `oracle @ TITRATE count`: expected share within eps when the oracle runs exactly that many tasks.

## Verified (500 tasks)

| eps | oracle m_pop | oracle m_agent | TITRATE tasks (met) | oracle @ TITRATE count: expected / realised | oracle @ 10% | oracle @ 50% |
|---|---|---|---|---|---|---|
| 4 | 0.0 ± 0.0 | 0.0 | 112 (0.94) | 1.00 / 1.00 | 1.00 | 1.00 |
| 3 | 0.0 ± 0.0 | 3.8 | 170 (0.93) | 1.00 / 0.98 | 0.98 | 1.00 |
| 2 | 108.4 ± 7.5 | 98.8 | 191 (0.81) | 0.99 / 0.95 | 0.90 | 1.00 |

## Lite (300 tasks)

| eps | oracle m_pop | oracle m_agent | TITRATE tasks (met) | oracle @ TITRATE count: expected / realised | oracle @ 10% | oracle @ 50% |
|---|---|---|---|---|---|---|
| 4 | 0.0 ± 0.0 | 0.0 | 62 (0.94) | 1.00 / 1.00 | 0.99 | 1.00 |
| 3 | 41.3 ± 5.1 | 41.1 | 105 (0.94) | 0.99 / 0.99 | 0.94 | 1.00 |
| 2 | 103.4 ± 5.3 | 97.8 | 148 (0.94) | 0.99 / 0.97 | 0.79 | 1.00 |

## CORE (45 tasks)

| eps | oracle m_pop | oracle m_agent | TITRATE tasks (met) | oracle @ TITRATE count: expected / realised | oracle @ 10% | oracle @ 50% |
|---|---|---|---|---|---|---|
| 4 | 25.4 ± 1.6 | 20.1 | 30 (0.95) | 0.97 / 0.95 | 0.63 | 0.92 |
| 3 | 30.2 ± 1.8 | 23.7 | 33 (0.95) | 0.97 / 0.94 | 0.51 | 0.83 |
| 2 | 34.1 ± 1.6 | 28.8 | 38 (0.97) | 0.97 / 0.94 | 0.34 | 0.68 |

## $\tau$-bench (50 tasks)

| eps | oracle m_pop | oracle m_agent | TITRATE tasks (met) | oracle @ TITRATE count: expected / realised | oracle @ 10% | oracle @ 50% |
|---|---|---|---|---|---|---|
| 4 | 35.8 ± 1.0 | 34.7 | 41 (0.97) | 0.99 / 0.99 | 0.55 | 0.79 |
| 3 | 40.1 ± 1.0 | 38.7 | 44 (0.97) | 0.99 / 0.98 | 0.42 | 0.65 |
| 2 | 43.6 ± 0.7 | 42.7 | 46 (0.98) | 0.99 / 0.99 | 0.29 | 0.46 |
