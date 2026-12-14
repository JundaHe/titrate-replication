# Table 4 (tasks to a target ranking) with every method ranked by its own predicted full-bank pass rate

Tasks per test agent at which the mean Kendall τ over 30 splits first reaches the target (linear interpolation between budgets). ± = half width of the 95% split-bootstrap interval (2000 resamples); [lo, n.r.] = upper end not reached; n.r. = mean curve never reaches the target up to the whole bank; ≤ = reached at the method's smallest grid budget; bold = fewest; † = TITRATE needs significantly fewer (paired bootstrap, lower bound of baseline − TITRATE > 0); ‡ = the baseline needs significantly fewer. (orig) = ranking output of the released scripts (paper's tab:ttt); (score) = ranked by the method's own predicted full-bank pass rate (observed outcomes on run tasks + own IRT probabilities on the rest; Fluid: its 2PL at its MAP ability; ATLAS: its official p-IRT, 3PL at its EAP ability). (score) curves are evaluated at every K = 1..N.

| Benchmark | Target | Fluid (orig) | Fluid (score) | ATLAS (orig) | ATLAS (score) | Ours |
|---|---|---|---|---|---|---|
| SWE-bench Verified | τ ≥ 0.8 | 8 ± 1 | 8 ± 1 | 9 ± 1 | 9 ± 2† | **8 ± 1** |
|  | τ ≥ 0.85 | 15 ± 2 | **15 ± 2** | 20 ± 5† | 18 ± 4† | 15 ± 2 |
|  | τ ≥ 0.9 | 60 ± 17 | 57 ± 14 | 84 ± 16† | 63 ± 14† | **45 ± 13** |
|  | τ ≥ 0.95 | 300 ± 44† | 208 ± 24† | n.r.† | 198 ± 20† | **188 ± 22** |
| SWE-bench Lite | τ ≥ 0.8 | 15 ± 4 | 14 ± 4 | 18 ± 4† | 17 ± 4 | **13 ± 4** |
|  | τ ≥ 0.85 | 29 ± 9 | 28 ± 5 | 39 ± 11† | 32 ± 8† | **25 ± 6** |
|  | τ ≥ 0.9 | 84 ± 24† | 79 ± 17† | 107 ± 47† | 76 ± 15† | **48 ± 6** |
|  | τ ≥ 0.95 | 250 [188, n.r.]† | 156 ± 23† | n.r.† | 162 ± 22† | **107 ± 26** |
| CORE-bench Hard | τ ≥ 0.8 | 13 ± 2 | 12 ± 2 | 15 ± 2† | 13 ± 2 | **11 ± 1** |
|  | τ ≥ 0.85 | 19 ± 2 | 19 ± 2 | 23 ± 6† | 18 ± 2 | **18 ± 2** |
|  | τ ≥ 0.9 | 28 ± 2† | 25 ± 3 | n.r.† | 26 ± 3 | **23 ± 1** |
|  | τ ≥ 0.95 | n.r.† | 34 ± 1† | n.r.† | 35 ± 2† | **32 ± 1** |
| τ-bench airline | τ ≥ 0.8 | n.r.† | 33 ± 3† | n.r.† | 30 ± 3† | **22 ± 2** |
|  | τ ≥ 0.85 | n.r.† | 38 ± 3† | n.r.† | 35 ± 3† | **26 ± 3** |
|  | τ ≥ 0.9 | n.r.† | 44 ± 2† | n.r.† | 40 ± 2† | **34 ± 3** |
|  | τ ≥ 0.95 | n.r.† | 47 ± 1† | n.r.† | 45 ± 1† | **43 ± 1** |
| Terminal-Bench 2.0 | τ ≥ 0.8 | 5 ± 0 | 5 ± 0 | 6 ± 0† | 5 ± 0 | **5 ± 0** |
|  | τ ≥ 0.85 | 8 ± 1 | 8 ± 1 | 9 ± 1 | 8 ± 1 | **8 ± 1** |
|  | τ ≥ 0.9 | 20 ± 3† | 19 ± 3† | 18 ± 4 | 17 ± 3 | **16 ± 2** |
|  | τ ≥ 0.95 | n.r. | **51 [46, n.r.]** | n.r. | n.r. | 67 [48, n.r.] |

## Sensitivity: same ranking outputs on the dense grid / on the same CAT realization

| Benchmark | Target | Fluid (orig) | Fluid (orig, dense) | ATLAS (orig) | ATLAS (orig, same run) | Ours |
|---|---|---|---|---|---|---|
| SWE-bench Verified | τ ≥ 0.8 | 8 ± 1 | 8 ± 1 | 9 ± 1 | 9 ± 2† | **8 ± 1** |
|  | τ ≥ 0.85 | 15 ± 2 | 15 ± 2 | 20 ± 5† | 20 ± 4† | **15 ± 2** |
|  | τ ≥ 0.9 | 60 ± 17 | 60 ± 17 | 84 ± 16† | 79 ± 18† | **45 ± 13** |
|  | τ ≥ 0.95 | 300 ± 44† | 299 ± 47† | n.r.† | n.r.† | **188 ± 22** |
| SWE-bench Lite | τ ≥ 0.8 | 15 ± 4 | 15 ± 4 | 18 ± 4† | 17 ± 4 | **13 ± 4** |
|  | τ ≥ 0.85 | 29 ± 9 | 29 ± 6 | 39 ± 11† | 39 ± 12† | **25 ± 6** |
|  | τ ≥ 0.9 | 84 ± 24† | 84 ± 24† | 107 ± 47† | 105 ± 30† | **48 ± 6** |
|  | τ ≥ 0.95 | 250 [188, n.r.]† | 245 [183, n.r.]† | n.r.† | n.r.† | **107 ± 26** |
| CORE-bench Hard | τ ≥ 0.8 | 13 ± 2 | 13 ± 2 | 15 ± 2† | 15 ± 3† | **11 ± 1** |
|  | τ ≥ 0.85 | 19 ± 2 | 20 ± 2† | 23 ± 6† | 23 ± 9† | **18 ± 2** |
|  | τ ≥ 0.9 | 28 ± 2† | 29 ± 3† | n.r.† | n.r.† | **23 ± 1** |
|  | τ ≥ 0.95 | n.r.† | n.r.† | n.r.† | n.r.† | **32 ± 1** |
| τ-bench airline | τ ≥ 0.8 | n.r.† | n.r.† | n.r.† | n.r.† | **22 ± 2** |
|  | τ ≥ 0.85 | n.r.† | n.r.† | n.r.† | n.r.† | **26 ± 3** |
|  | τ ≥ 0.9 | n.r.† | n.r.† | n.r.† | n.r.† | **34 ± 3** |
|  | τ ≥ 0.95 | n.r.† | n.r.† | n.r.† | n.r.† | **43 ± 1** |
| Terminal-Bench 2.0 | τ ≥ 0.8 | 5 ± 0 | 5 ± 0 | 6 ± 0† | 5 ± 0 | **5 ± 0** |
|  | τ ≥ 0.85 | 8 ± 1 | 8 ± 1 | 9 ± 1 | 8 ± 1 | **8 ± 1** |
|  | τ ≥ 0.9 | 20 ± 3† | 20 ± 3† | 18 ± 4 | 18 ± 3 | **16 ± 2** |
|  | τ ≥ 0.95 | n.r. | n.r. | n.r. | n.r. | **67 [48, n.r.]** |

## Mean Kendall τ at the whole bank (K = N), mean over splits [95% split-bootstrap CI]

| Benchmark | N | Fluid (orig) | Fluid (score) | ATLAS (orig) | ATLAS (orig, same run) | ATLAS (score) | Ours |
|---|---|---|---|---|---|---|---|
| SWE-bench Verified | 500 | 0.962 [0.959, 0.965] | 0.998 [0.998, 0.998] | 0.944 [0.939, 0.948] | 0.944 [0.939, 0.948] | 0.997 [0.996, 0.998] | 0.998 [0.998, 0.998] |
| SWE-bench Lite | 300 | 0.936 [0.926, 0.946] | 0.997 [0.996, 0.998] | 0.907 [0.890, 0.923] | 0.907 [0.890, 0.923] | 0.991 [0.988, 0.994] | 0.997 [0.996, 0.998] |
| CORE-bench Hard | 45 | 0.938 [0.926, 0.949] | 0.981 [0.977, 0.984] | 0.859 [0.841, 0.876] | 0.859 [0.841, 0.876] | 0.977 [0.973, 0.980] | 0.981 [0.977, 0.984] |
| τ-bench airline | 50 | 0.639 [0.594, 0.682] | 0.974 [0.967, 0.980] | 0.556 [0.499, 0.609] | 0.556 [0.499, 0.609] | 0.973 [0.966, 0.979] | 0.974 [0.967, 0.980] |
| Terminal-Bench 2.0 | 89 | 0.945 [0.940, 0.950] | 0.949 [0.944, 0.953] | 0.929 [0.922, 0.937] | 0.929 [0.922, 0.937] | 0.950 [0.945, 0.955] | 0.949 [0.944, 0.953] |

Paired differences at the whole bank (mean over splits [95% CI], n splits):

- SWE-bench Verified: Fluid: score - orig = +0.036 [+0.033, +0.039] (n=30); ATLAS: score - orig = +0.054 [+0.050, +0.058] (n=30); ATLAS: orig(paper run) - orig(same run) = +0.000 [+0.000, +0.000] (n=30)
- SWE-bench Lite: Fluid: score - orig = +0.061 [+0.051, +0.072] (n=30); ATLAS: score - orig = +0.084 [+0.069, +0.100] (n=30); ATLAS: orig(paper run) - orig(same run) = +0.000 [+0.000, +0.000] (n=30)
- CORE-bench Hard: Fluid: score - orig = +0.043 [+0.032, +0.054] (n=30); ATLAS: score - orig = +0.118 [+0.102, +0.136] (n=30); ATLAS: orig(paper run) - orig(same run) = +0.000 [+0.000, +0.000] (n=30)
- τ-bench airline: Fluid: score - orig = +0.335 [+0.290, +0.379] (n=30); ATLAS: score - orig = +0.417 [+0.360, +0.473] (n=28); ATLAS: orig(paper run) - orig(same run) = +0.000 [+0.000, +0.000] (n=28)
- Terminal-Bench 2.0: Fluid: score - orig = +0.004 [-0.001, +0.008] (n=30); ATLAS: score - orig = +0.021 [+0.013, +0.028] (n=30); ATLAS: orig(paper run) - orig(same run) = +0.000 [+0.000, +0.000] (n=30)
