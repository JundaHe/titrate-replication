# Random subsets on the same footing as Table 3 (tables/operating.tex)

met = share of test agents within ε of their full-bank pass rate (mean over 30 splits); MAE in points.
Random = observed pass rate on the tasks run (score_baselines.py; single permutation per split, seed 90000+rep).
Random+IRT = the same random tasks scored with Eq. main-score (our prediction-side 2PL fit).
TITRATE fixed = adaptive selection + Eq. main-score at a budget fixed in advance (score_pred_v12_dense_full).
TITRATE stop = calibrated stopping rule (stop_cond; Table 2). matched = Table 2's mean stopping count, rounded.
Δ = TITRATE stop − Random at the matched count, paired bootstrap over splits (2000 resamples, 95% CI; * = CI excludes 0).

## ε = 4 points

| Bank | 10%: tasks | Random | Rand+IRT | TITRATE fixed | 20%: tasks | Random | Rand+IRT | TITRATE fixed | ATLAS tasks | ATLAS met | TITRATE stop tasks | TITRATE stop met | Random @matched | Rand+IRT @matched | TITRATE fixed @matched | Δ met (stop − Random@matched) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Verified (500) | 50 | 0.44 | 0.71 | 0.83 | 100 | 0.67 | 0.87 | 0.91 | 48 | 0.73 | 112 | 0.94 | 0.71 (K=112) | 0.89 | 0.92 | +0.23 [+0.17, +0.30]* |
| Lite (300) | 30 | 0.44 | 0.54 | 0.80 | 60 | 0.53 | 0.74 | 0.95 | 104 | 0.82 | 63 | 0.94 | 0.55 (K=63) | 0.73 | 0.95 | +0.40 [+0.33, +0.46]* |
| CORE (45) | 4 | 0.13 | 0.31 | 0.39 | 9 | 0.26 | 0.37 | 0.54 | 40 | 0.96 | 30 | 0.95 | 0.63 (K=30) | 0.77 | 0.94 | +0.33 [+0.27, +0.38]* |
| τ-bench (50) | 5 | 0.23 | 0.31 | 0.40 | 10 | 0.27 | 0.33 | 0.41 | 46 | 0.93 | 41 | 0.97 | 0.81 (K=41) | 0.87 | 0.97 | +0.16 [+0.11, +0.22]* |
| TB 2.0 (89) | 9 | 0.23 | 0.36 | 0.53 | 18 | 0.36 | 0.49 | 0.70 | 74 | 0.90 | 64 | 0.91 | 0.70 (K=64) | 0.82 | 0.92 | +0.20 [+0.17, +0.24]* |

MAE (points), ε = 4 rows share the budgets above:

| Bank | Random 10% | Rand+IRT 10% | TITRATE 10% | Random 20% | Rand+IRT 20% | TITRATE 20% | TITRATE stop | Random @matched | Rand+IRT @matched | TITRATE fixed @matched | ΔMAE stop − Random@matched |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Verified | 5.65 | 3.07 | 2.34 | 3.37 | 2.07 | 1.77 | 1.67 | 3.07 | 1.94 | 1.68 | -1.41 [-1.90, -1.01]* |
| Lite | 5.82 | 4.13 | 2.38 | 4.46 | 2.91 | 1.56 | 1.75 | 4.33 | 2.85 | 1.48 | -2.58 [-3.10, -2.09]* |
| CORE | 15.57 | 9.27 | 6.91 | 9.08 | 6.70 | 5.09 | 1.49 | 3.47 | 2.71 | 1.35 | -1.98 [-2.35, -1.63]* |
| τ-bench | 15.14 | 8.84 | 7.58 | 10.30 | 7.36 | 6.13 | 1.48 | 2.45 | 2.17 | 1.38 | -0.97 [-1.35, -0.62]* |
| TB 2.0 | 11.66 | 7.08 | 4.43 | 7.76 | 4.88 | 3.01 | 1.86 | 3.09 | 2.44 | 1.91 | -1.23 [-1.42, -1.05]* |

Paired differences (share within ε), bootstrap 95% CI:

| Bank | stop − Rand+IRT @matched | stop − TITRATE fixed @matched | TITRATE − Random @10% | TITRATE − Random @20% | TITRATE − Rand+IRT @20% | stop − Random @20% | stop − Random @per-split matched |
|---|---|---|---|---|---|---|---|
| Verified | +0.05 [+0.03, +0.07]* | +0.02 [+0.01, +0.04]* | +0.39 [+0.32, +0.47]* | +0.25 [+0.18, +0.33]* | +0.04 [+0.02, +0.07]* | +0.28 [+0.21, +0.36]* | +0.22 [+0.16, +0.30]* |
| Lite | +0.21 [+0.17, +0.25]* | -0.01 [-0.02, +0.01] | +0.36 [+0.28, +0.43]* | +0.41 [+0.34, +0.48]* | +0.21 [+0.18, +0.24]* | +0.41 [+0.34, +0.47]* | +0.43 [+0.36, +0.50]* |
| CORE | +0.19 [+0.15, +0.23]* | +0.02 [-0.00, +0.04] | +0.26 [+0.21, +0.30]* | +0.28 [+0.23, +0.33]* | +0.17 [+0.11, +0.22]* | +0.69 [+0.65, +0.74]* | +0.29 [+0.23, +0.35]* |
| τ-bench | +0.10 [+0.06, +0.14]* | +0.00 [-0.02, +0.03] | +0.17 [+0.10, +0.24]* | +0.14 [+0.07, +0.22]* | +0.08 [+0.00, +0.16]* | +0.70 [+0.66, +0.74]* | +0.19 [+0.14, +0.25]* |
| TB 2.0 | +0.08 [+0.05, +0.11]* | -0.01 [-0.02, +0.00] | +0.30 [+0.25, +0.35]* | +0.34 [+0.29, +0.39]* | +0.20 [+0.16, +0.24]* | +0.55 [+0.51, +0.58]* | +0.17 [+0.13, +0.21]* |

Robustness: Random and Rand+IRT met averaged over 100 extra random permutations per split (expected share under random selection), and with boundary ties counted as within ε (|err| ≤ ε + 1e-9):

| Bank | Random@matched (100 draws) | Rand+IRT@matched (100 draws) | Random@20% (100 draws) | Random@matched, ties within | Random@20%, ties within | Δ stop − Random@matched (100 draws) |
|---|---|---|---|---|---|---|
| Verified | 0.71 | 0.89 | 0.67 | 0.71 | 0.67 | +0.23 [+0.22, +0.25]* |
| Lite | 0.58 | 0.76 | 0.58 | 0.55 | 0.54 | +0.36 [+0.34, +0.38]* |
| CORE | 0.63 | 0.75 | 0.26 | 0.63 | 0.26 | +0.32 [+0.30, +0.34]* |
| τ-bench | 0.79 | 0.85 | 0.23 | 0.81 | 0.31 | +0.18 [+0.16, +0.20]* |
| TB 2.0 | 0.72 | 0.82 | 0.35 | 0.70 | 0.36 | +0.19 [+0.17, +0.20]* |

TB 2.0, random scored on attempt-level pass rate (successes/trials on the tasks run) instead of the majority label: 10% 0.26, 20% 0.42, matched (K=64) 0.91; MAE 9.32 / 6.12 / 1.89; Δ stop − this arm @matched +0.00 [-0.04, +0.04].

## ε = 3 points

| Bank | 10%: tasks | Random | Rand+IRT | TITRATE fixed | 20%: tasks | Random | Rand+IRT | TITRATE fixed | ATLAS tasks | ATLAS met | TITRATE stop tasks | TITRATE stop met | Random @matched | Rand+IRT @matched | TITRATE fixed @matched | Δ met (stop − Random@matched) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Verified (500) | 50 | 0.34 | 0.58 | 0.71 | 100 | 0.53 | 0.75 | 0.82 | 48 | 0.61 | 170 | 0.93 | 0.73 (K=170) | 0.89 | 0.91 | +0.20 [+0.16, +0.25]* |
| Lite (300) | 30 | 0.34 | 0.42 | 0.68 | 60 | 0.41 | 0.57 | 0.87 | 104 | 0.74 | 105 | 0.94 | 0.52 (K=105) | 0.74 | 0.95 | +0.42 [+0.35, +0.49]* |
| CORE (45) | 4 | 0.12 | 0.24 | 0.29 | 9 | 0.26 | 0.30 | 0.40 | 40 | 0.95 | 33 | 0.95 | 0.57 (K=33) | 0.73 | 0.94 | +0.39 [+0.33, +0.45]* |
| τ-bench (50) | 5 | 0.11 | 0.23 | 0.32 | 10 | 0.19 | 0.27 | 0.32 | 46 | 0.90 | 44 | 0.97 | 0.77 (K=44) | 0.84 | 0.98 | +0.21 [+0.13, +0.28]* |
| TB 2.0 (89) | 9 | 0.16 | 0.27 | 0.41 | 18 | 0.24 | 0.39 | 0.57 | 74 | 0.78 | 83 | 0.83 | 0.71 (K=83) | 0.79 | 0.83 | +0.12 [+0.08, +0.16]* |

MAE (points), ε = 3 rows share the budgets above:

| Bank | Random 10% | Rand+IRT 10% | TITRATE 10% | Random 20% | Rand+IRT 20% | TITRATE 20% | TITRATE stop | Random @matched | Rand+IRT @matched | TITRATE fixed @matched | ΔMAE stop − Random@matched |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Verified | 5.65 | 3.07 | 2.34 | 3.37 | 2.07 | 1.77 | 1.29 | 2.10 | 1.48 | 1.33 | -0.82 [-1.00, -0.64]* |
| Lite | 5.82 | 4.13 | 2.38 | 4.46 | 2.91 | 1.56 | 1.16 | 3.45 | 2.17 | 1.02 | -2.29 [-2.82, -1.80]* |
| CORE | 15.57 | 9.27 | 6.91 | 9.08 | 6.70 | 5.09 | 1.05 | 2.96 | 2.37 | 1.02 | -1.91 [-2.33, -1.53]* |
| τ-bench | 15.14 | 8.84 | 7.58 | 10.30 | 7.36 | 6.13 | 0.99 | 1.99 | 1.75 | 0.76 | -1.00 [-1.26, -0.74]* |
| TB 2.0 | 11.66 | 7.08 | 4.43 | 7.76 | 4.88 | 3.01 | 1.79 | 2.14 | 1.95 | 1.81 | -0.35 [-0.48, -0.23]* |

Paired differences (share within ε), bootstrap 95% CI:

| Bank | stop − Rand+IRT @matched | stop − TITRATE fixed @matched | TITRATE − Random @10% | TITRATE − Random @20% | TITRATE − Rand+IRT @20% | stop − Random @20% | stop − Random @per-split matched |
|---|---|---|---|---|---|---|---|
| Verified | +0.04 [+0.02, +0.07]* | +0.03 [+0.01, +0.04]* | +0.37 [+0.30, +0.44]* | +0.28 [+0.22, +0.35]* | +0.07 [+0.04, +0.10]* | +0.40 [+0.34, +0.48]* | +0.18 [+0.13, +0.23]* |
| Lite | +0.19 [+0.15, +0.23]* | -0.01 [-0.03, +0.00] | +0.34 [+0.28, +0.40]* | +0.46 [+0.38, +0.52]* | +0.30 [+0.26, +0.33]* | +0.53 [+0.45, +0.59]* | +0.42 [+0.34, +0.49]* |
| CORE | +0.23 [+0.18, +0.27]* | +0.01 [-0.00, +0.03] | +0.18 [+0.13, +0.22]* | +0.14 [+0.09, +0.20]* | +0.10 [+0.05, +0.16]* | +0.70 [+0.65, +0.74]* | +0.33 [+0.27, +0.39]* |
| τ-bench | +0.13 [+0.08, +0.19]* | -0.01 [-0.03, +0.01] | +0.21 [+0.16, +0.25]* | +0.13 [+0.07, +0.18]* | +0.05 [-0.02, +0.11] | +0.78 [+0.74, +0.82]* | +0.23 [+0.17, +0.28]* |
| TB 2.0 | +0.04 [+0.02, +0.06]* | +0.00 [-0.01, +0.01] | +0.24 [+0.20, +0.29]* | +0.33 [+0.28, +0.38]* | +0.18 [+0.14, +0.22]* | +0.59 [+0.56, +0.62]* | +0.10 [+0.06, +0.15]* |

Robustness: Random and Rand+IRT met averaged over 100 extra random permutations per split (expected share under random selection), and with boundary ties counted as within ε (|err| ≤ ε + 1e-9):

| Bank | Random@matched (100 draws) | Rand+IRT@matched (100 draws) | Random@20% (100 draws) | Random@matched, ties within | Random@20%, ties within | Δ stop − Random@matched (100 draws) |
|---|---|---|---|---|---|---|
| Verified | 0.71 | 0.89 | 0.54 | 0.73 | 0.55 | +0.22 [+0.21, +0.23]* |
| Lite | 0.61 | 0.78 | 0.45 | 0.52 | 0.43 | +0.32 [+0.30, +0.35]* |
| CORE | 0.57 | 0.69 | 0.26 | 0.57 | 0.26 | +0.38 [+0.36, +0.40]* |
| τ-bench | 0.75 | 0.83 | 0.16 | 0.77 | 0.19 | +0.22 [+0.20, +0.24]* |
| TB 2.0 | 0.73 | 0.79 | 0.24 | 0.71 | 0.24 | +0.10 [+0.09, +0.11]* |

TB 2.0, random scored on attempt-level pass rate (successes/trials on the tasks run) instead of the majority label: 10% 0.20, 20% 0.32, matched (K=83) 0.99; MAE 9.32 / 6.12 / 0.84; Δ stop − this arm @matched -0.16 [-0.19, -0.14]*.

## ε = 2 points

| Bank | 10%: tasks | Random | Rand+IRT | TITRATE fixed | 20%: tasks | Random | Rand+IRT | TITRATE fixed | ATLAS tasks | ATLAS met | TITRATE stop tasks | TITRATE stop met | Random @matched | Rand+IRT @matched | TITRATE fixed @matched | Δ met (stop − Random@matched) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Verified (500) | 50 | 0.23 | 0.39 | 0.54 | 100 | 0.38 | 0.56 | 0.67 | 48 | 0.46 | 191 | 0.81 | 0.59 (K=191) | 0.77 | 0.82 | +0.23 [+0.17, +0.28]* |
| Lite (300) | 30 | 0.26 | 0.30 | 0.52 | 60 | 0.30 | 0.41 | 0.71 | 104 | 0.62 | 148 | 0.94 | 0.53 (K=148) | 0.70 | 0.95 | +0.41 [+0.34, +0.48]* |
| CORE (45) | 4 | 0.07 | 0.16 | 0.19 | 9 | 0.09 | 0.19 | 0.26 | 40 | 0.91 | 38 | 0.97 | 0.57 (K=38) | 0.66 | 0.91 | +0.40 [+0.33, +0.47]* |
| τ-bench (50) | 5 | 0.08 | 0.16 | 0.23 | 10 | 0.11 | 0.17 | 0.21 | 46 | 0.85 | 45 | 0.98 | 0.63 (K=45) | 0.68 | 0.98 | +0.36 [+0.29, +0.42]* |
| TB 2.0 (89) | 9 | 0.09 | 0.18 | 0.27 | 18 | 0.14 | 0.28 | 0.42 | 74 | 0.58 | 89 | 0.62 | 0.61 (K=89) | 0.61 | 0.61 | +0.01 [-0.01, +0.03] |

MAE (points), ε = 2 rows share the budgets above:

| Bank | Random 10% | Rand+IRT 10% | TITRATE 10% | Random 20% | Rand+IRT 20% | TITRATE 20% | TITRATE stop | Random @matched | Rand+IRT @matched | TITRATE fixed @matched | ΔMAE stop − Random@matched |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Verified | 5.65 | 3.07 | 2.34 | 3.37 | 2.07 | 1.77 | 1.23 | 1.95 | 1.35 | 1.20 | -0.72 [-0.91, -0.54]* |
| Lite | 5.82 | 4.13 | 2.38 | 4.46 | 2.91 | 1.56 | 0.74 | 2.30 | 1.56 | 0.69 | -1.57 [-1.99, -1.18]* |
| CORE | 15.57 | 9.27 | 6.91 | 9.08 | 6.70 | 5.09 | 0.47 | 2.14 | 1.72 | 0.42 | -1.68 [-1.94, -1.44]* |
| τ-bench | 15.14 | 8.84 | 7.58 | 10.30 | 7.36 | 6.13 | 0.49 | 1.74 | 1.55 | 0.54 | -1.25 [-1.46, -1.05]* |
| TB 2.0 | 11.66 | 7.08 | 4.43 | 7.76 | 4.88 | 3.01 | 1.85 | 1.85 | 1.85 | 1.85 | +0.00 [-0.01, +0.01] |

Paired differences (share within ε), bootstrap 95% CI:

| Bank | stop − Rand+IRT @matched | stop − TITRATE fixed @matched | TITRATE − Random @10% | TITRATE − Random @20% | TITRATE − Rand+IRT @20% | stop − Random @20% | stop − Random @per-split matched |
|---|---|---|---|---|---|---|---|
| Verified | +0.04 [+0.02, +0.06]* | -0.01 [-0.02, +0.00] | +0.31 [+0.26, +0.35]* | +0.29 [+0.23, +0.36]* | +0.11 [+0.07, +0.15]* | +0.43 [+0.38, +0.50]* | +0.22 [+0.17, +0.28]* |
| Lite | +0.25 [+0.20, +0.29]* | -0.00 [-0.02, +0.01] | +0.26 [+0.22, +0.31]* | +0.42 [+0.36, +0.47]* | +0.30 [+0.25, +0.35]* | +0.65 [+0.59, +0.70]* | +0.39 [+0.31, +0.48]* |
| CORE | +0.31 [+0.26, +0.36]* | +0.06 [+0.03, +0.10]* | +0.12 [+0.09, +0.16]* | +0.17 [+0.12, +0.21]* | +0.07 [+0.02, +0.11]* | +0.87 [+0.84, +0.91]* | +0.38 [+0.29, +0.47]* |
| τ-bench | +0.30 [+0.24, +0.36]* | +0.01 [-0.02, +0.03] | +0.15 [+0.10, +0.20]* | +0.09 [+0.04, +0.14]* | +0.04 [-0.01, +0.09] | +0.87 [+0.84, +0.90]* | +0.32 [+0.26, +0.38]* |
| TB 2.0 | +0.01 [-0.01, +0.03] | +0.01 [-0.01, +0.03] | +0.17 [+0.14, +0.21]* | +0.28 [+0.24, +0.33]* | +0.15 [+0.11, +0.18]* | +0.48 [+0.44, +0.52]* | +0.01 [-0.01, +0.03] |

Robustness: Random and Rand+IRT met averaged over 100 extra random permutations per split (expected share under random selection), and with boundary ties counted as within ε (|err| ≤ ε + 1e-9):

| Bank | Random@matched (100 draws) | Rand+IRT@matched (100 draws) | Random@20% (100 draws) | Random@matched, ties within | Random@20%, ties within | Δ stop − Random@matched (100 draws) |
|---|---|---|---|---|---|---|
| Verified | 0.56 | 0.76 | 0.38 | 0.59 | 0.39 | +0.25 [+0.23, +0.26]* |
| Lite | 0.57 | 0.73 | 0.33 | 0.53 | 0.32 | +0.38 [+0.36, +0.40]* |
| CORE | 0.59 | 0.66 | 0.10 | 0.57 | 0.09 | +0.38 [+0.35, +0.41]* |
| τ-bench | 0.60 | 0.68 | 0.09 | 0.64 | 0.19 | +0.38 [+0.36, +0.40]* |
| TB 2.0 | 0.61 | 0.61 | 0.14 | 0.61 | 0.14 | +0.01 [-0.01, +0.03] |

TB 2.0, random scored on attempt-level pass rate (successes/trials on the tasks run) instead of the majority label: 10% 0.14, 20% 0.22, matched (K=89) 1.00; MAE 9.32 / 6.12 / 0.00; Δ stop − this arm @matched -0.38 [-0.41, -0.35]*.

## Check

- indep_verified: Table 3 'a tenth of the bank' met = 0.8341 = TITRATE fixed at K10 from score_pred_v12_dense_full = 0.8341
- indep_lite: Table 3 'a tenth of the bank' met = 0.7984 = TITRATE fixed at K10 from score_pred_v12_dense_full = 0.7984
- hal:corebench_hard: Table 3 'a tenth of the bank' met = 0.3902 = TITRATE fixed at K10 from score_pred_v12_dense_full = 0.3902
- hal:taubench_airline: Table 3 'a tenth of the bank' met = 0.4000 = TITRATE fixed at K10 from score_pred_v12_dense_full = 0.4000
- tb2: Table 3 'a tenth of the bank' met = 0.5292 = TITRATE fixed at K10 from score_pred_v12_dense_full = 0.5292
