# Design-valid stopping (stated 0.95), S=20 replays per agent

cell = mean runs / share within eps / 10th percentile over agents of the per-agent share.  paper rule: the calibrated rule's archived stop (one run per task; on TB 2.0 its labels are majority labels, so its runs and share are not comparable there).  uniform: no model, attempts drawn uniformly.

## Verified (500 tasks, 500 runs), random, n=1320, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 112 / 0.942 | 248 / 0.947 / 0.90 | 142 / 0.970 / 0.90 | 138 / 0.967 / 0.90 |
| 0.03 | 170 / 0.934 | 315 / 0.949 / 0.90 | 193 / 0.968 / 0.90 | 192 / 0.969 / 0.90 |
| 0.02 | 191 / 0.811 | 393 / 0.948 / 0.90 | 271 / 0.970 / 0.90 | 273 / 0.970 / 0.90 |

signed error at 4 pts: uniform -0.01, active +0.01, active_k0 +0.01

## Verified (500 tasks, 500 runs), chrono, n=264, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 61 / 0.848 | 250 / 0.946 / 0.85 | 133 / 0.958 / 0.90 | 129 / 0.950 / 0.90 |
| 0.03 | 103 / 0.864 | 319 / 0.947 / 0.90 | 182 / 0.952 / 0.90 | 181 / 0.949 / 0.90 |
| 0.02 | 176 / 0.814 | 399 / 0.950 / 0.90 | 259 / 0.955 / 0.90 | 261 / 0.948 / 0.90 |

signed error at 4 pts: uniform +0.09, active +0.04, active_k0 +0.03

## Verified (500 tasks, 500 runs), top, n=1320, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 61 / 0.945 | 240 / 0.945 / 0.90 | 112 / 0.966 / 0.90 | 108 / 0.965 / 0.90 |
| 0.03 | 135 / 0.984 | 311 / 0.946 / 0.90 | 156 / 0.960 / 0.90 | 155 / 0.961 / 0.90 |
| 0.02 | 189 / 0.981 | 394 / 0.952 / 0.90 | 230 / 0.958 / 0.90 | 231 / 0.959 / 0.90 |

signed error at 4 pts: uniform +0.11, active +0.04, active_k0 -0.01

## Verified (500 tasks, 500 runs), bot, n=1320, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 155 / 0.776 | 217 / 0.940 / 0.85 | 159 / 0.954 / 0.90 | 153 / 0.952 / 0.90 |
| 0.03 | 191 / 0.808 | 280 / 0.946 / 0.85 | 213 / 0.950 / 0.90 | 210 / 0.947 / 0.90 |
| 0.02 | 200 / 0.677 | 358 / 0.944 / 0.85 | 293 / 0.948 / 0.90 | 292 / 0.944 / 0.85 |

signed error at 4 pts: uniform -0.24, active +0.02, active_k0 +0.05

## Lite (300 tasks, 300 runs), random, n=630, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 63 / 0.944 | 180 / 0.952 / 0.90 | 117 / 0.974 / 0.90 | 115 / 0.970 / 0.90 |
| 0.03 | 105 / 0.938 | 215 / 0.954 / 0.90 | 150 / 0.972 / 0.90 | 150 / 0.973 / 0.90 |
| 0.02 | 148 / 0.943 | 250 / 0.948 / 0.90 | 194 / 0.974 / 0.90 | 196 / 0.976 / 0.90 |

signed error at 4 pts: uniform -0.09, active -0.06, active_k0 -0.06

## Lite (300 tasks, 300 runs), chrono, n=126, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 60 / 0.881 | 196 / 0.952 / 0.90 | 124 / 0.956 / 0.90 | 122 / 0.960 / 0.90 |
| 0.03 | 84 / 0.794 | 231 / 0.945 / 0.90 | 157 / 0.957 / 0.90 | 158 / 0.958 / 0.90 |
| 0.02 | 125 / 0.810 | 265 / 0.954 / 0.90 | 203 / 0.959 / 0.90 | 205 / 0.956 / 0.90 |

signed error at 4 pts: uniform +0.03, active -0.11, active_k0 -0.09

## Lite (300 tasks, 300 runs), top, n=630, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 60 / 0.816 | 200 / 0.954 / 0.90 | 130 / 0.951 / 0.90 | 129 / 0.951 / 0.90 |
| 0.03 | 86 / 0.737 | 234 / 0.953 / 0.90 | 165 / 0.952 / 0.85 | 165 / 0.948 / 0.90 |
| 0.02 | 157 / 0.767 | 267 / 0.953 / 0.90 | 214 / 0.950 / 0.90 | 215 / 0.950 / 0.90 |

signed error at 4 pts: uniform +0.03, active -0.27, active_k0 -0.25

## Lite (300 tasks, 300 runs), bot, n=630, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 64 / 0.698 | 134 / 0.945 / 0.85 | 99 / 0.977 / 0.95 | 96 / 0.973 / 0.90 |
| 0.03 | 92 / 0.783 | 166 / 0.950 / 0.85 | 127 / 0.973 / 0.90 | 128 / 0.970 / 0.90 |
| 0.02 | 125 / 0.835 | 207 / 0.930 / 0.80 | 170 / 0.970 / 0.90 | 172 / 0.969 / 0.90 |

signed error at 4 pts: uniform -0.32, active +0.06, active_k0 +0.07

## CORE (45 tasks, 45 runs), random, n=510, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 30 / 0.953 | 40 / 0.939 / 0.85 | 40 / 0.995 / 1.00 | 38 / 0.982 / 0.95 |
| 0.03 | 33 / 0.955 | 42 / 0.938 / 0.85 | 41 / 0.989 / 0.95 | 42 / 0.994 / 1.00 |
| 0.02 | 38 / 0.969 | 44 / 0.986 / 0.95 | 42 / 0.964 / 0.90 | 45 / 0.998 / 1.00 |

signed error at 4 pts: uniform -0.23, active -0.07, active_k0 -0.17

## CORE (45 tasks, 45 runs), top, n=510, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 43 / 0.982 | 42 / 0.953 / 0.85 | 44 / 0.969 / 0.90 | 42 / 0.906 / 0.80 |
| 0.03 | 44 / 0.986 | 44 / 0.993 / 1.00 | 44 / 0.962 / 0.85 | 44 / 0.956 / 0.85 |
| 0.02 | 45 / 0.990 | 45 / 1.000 / 1.00 | 45 / 0.964 / 0.85 | 45 / 0.996 / 1.00 |

signed error at 4 pts: uniform +0.02, active -0.28, active_k0 -0.74

## CORE (45 tasks, 45 runs), bot, n=510, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 25 / 1.000 | 35 / 0.916 / 0.80 | 40 / 1.000 / 1.00 | 32 / 0.989 / 0.95 |
| 0.03 | 31 / 1.000 | 38 / 0.898 / 0.80 | 40 / 1.000 / 1.00 | 37 / 0.992 / 0.95 |
| 0.02 | 37 / 1.000 | 41 / 0.934 / 0.85 | 40 / 0.962 / 0.85 | 45 / 0.998 / 1.00 |

signed error at 4 pts: uniform -0.50, active +0.00, active_k0 -0.07

## tau-bench (50 tasks, 50 runs), random, n=360, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 41 / 0.969 | 46 / 0.982 / 0.95 | 49 / 0.996 / 1.00 | 49 / 0.996 / 1.00 |
| 0.03 | 44 / 0.972 | 48 / 0.994 / 1.00 | 50 / 0.999 / 1.00 | 50 / 1.000 / 1.00 |
| 0.02 | 45 / 0.983 | 49 / 0.999 / 1.00 | 50 / 1.000 / 1.00 | 50 / 1.000 / 1.00 |

signed error at 4 pts: uniform -0.05, active -0.05, active_k0 -0.05

## tau-bench (50 tasks, 50 runs), top, n=360, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 44 / 0.986 | 47 / 0.994 / 0.95 | 50 / 1.000 / 1.00 | 50 / 1.000 / 1.00 |
| 0.03 | 46 / 0.997 | 48 / 1.000 / 1.00 | 50 / 1.000 / 1.00 | 50 / 1.000 / 1.00 |
| 0.02 | 48 / 0.981 | 49 / 1.000 / 1.00 | 50 / 1.000 / 1.00 | 50 / 1.000 / 1.00 |

signed error at 4 pts: uniform +0.05, active +0.00, active_k0 +0.00

## tau-bench (50 tasks, 50 runs), bot, n=360, kappa=1.0

| eps | paper rule | uniform | active | active_k0 |
|---|---|---|---|---|
| 0.04 | 38 / 0.992 | 45 / 0.947 / 0.85 | 48 / 0.988 / 0.95 | 48 / 0.988 / 0.95 |
| 0.03 | 42 / 0.969 | 47 / 0.977 / 0.90 | 50 / 0.997 / 1.00 | 50 / 0.998 / 1.00 |
| 0.02 | 44 / 0.644 | 49 / 0.995 / 1.00 | 50 / 1.000 / 1.00 | 50 / 1.000 / 1.00 |

signed error at 4 pts: uniform -0.17, active -0.13, active_k0 -0.13

## TB 2.0 (runs) (89 tasks, 441 runs), random, n=960, kappa=2.0

| eps | paper rule | uniform | active_k0 |
|---|---|---|---|
| 0.04 | 64 / 0.905 | 228 / 0.945 / 0.85 | 141 / 0.951 / 0.90 |
| 0.03 | 83 / 0.830 | 290 / 0.942 / 0.85 | 190 / 0.952 / 0.90 |
| 0.02 | 89 / 0.621 | 360 / 0.947 / 0.90 | 260 / 0.950 / 0.90 |

signed error at 4 pts: uniform -0.06, active_k0 +0.01

## TB 2.0 (runs) (89 tasks, 441 runs), chrono, n=192, kappa=4.0

| eps | paper rule | uniform | active_k0 |
|---|---|---|---|
| 0.04 | 56 / 0.875 | 237 / 0.936 / 0.85 | 148 / 0.934 / 0.85 |
| 0.03 | 83 / 0.781 | 300 / 0.938 / 0.85 | 200 / 0.941 / 0.90 |
| 0.02 | 89 / 0.547 | 372 / 0.942 / 0.85 | 273 / 0.940 / 0.85 |

signed error at 4 pts: uniform +0.00, active_k0 -0.00

## TB 2.0 (runs) (89 tasks, 441 runs), top, n=960, kappa=4.0

| eps | paper rule | uniform | active_k0 |
|---|---|---|---|
| 0.04 | 46 / 0.918 | 225 / 0.942 / 0.85 | 157 / 0.925 / 0.85 |
| 0.03 | 74 / 0.799 | 292 / 0.943 / 0.85 | 212 / 0.927 / 0.85 |
| 0.02 | 88 / 0.420 | 373 / 0.950 / 0.90 | 286 / 0.926 / 0.85 |

signed error at 4 pts: uniform +0.13, active_k0 -0.21

## TB 2.0 (runs) (89 tasks, 441 runs), bot, n=960, kappa=4.0

| eps | paper rule | uniform | active_k0 |
|---|---|---|---|
| 0.04 | 53 / 0.859 | 184 / 0.930 / 0.85 | 121 / 0.944 / 0.90 |
| 0.03 | 73 / 0.771 | 244 / 0.918 / 0.80 | 167 / 0.943 / 0.85 |
| 0.02 | 89 / 0.435 | 322 / 0.934 / 0.85 | 234 / 0.938 / 0.85 |

signed error at 4 pts: uniform -0.35, active_k0 -0.08

