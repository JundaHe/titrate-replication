# Current TITRATE: historical pool sensitivity

30 random 75/25 splits; nested history subsets; fixed 10% task budget. MAE in percentage points.

| Benchmark | Tasks | 5 agents | 15 | 20 | 30 | Full pool | Smallest tested history meeting criterion |
|---|---:|---:|---:|---:|---:|---:|---:|
| SWE-bench Verified | 50 | 4.76 | 2.54 | 2.46 | 2.34 | 2.34 (130 agents) | 15 |
| SWE-bench Lite | 30 | 4.53 | 2.79 | 2.59 | 2.43 | 2.38 (63 agents) | 20 |
| CORE-bench Hard | 4 | 10.16 | 7.97 | 7.42 | 7.58 | 6.91 (49 agents) | 49 |
| τ-bench airline | 5 | 9.24 | 8.07 | 7.35 | 7.89 | 7.58 (35 agents) | 35 |
| Terminal-Bench 2.0 | 9 | 7.90 | 4.48 | 4.38 | 4.21 | 4.43 (95 agents) | 15 |
