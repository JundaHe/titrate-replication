# Toolathlon estimated rerun costs

Original 30 rerun splits/paths; cost = count * agent-task mean reported USD. Complete task-cost vectors and positive total cost required. No costs used for selection. Primary aggregation averages within model over splits, then equally across eligible models.

Eligible models: 14; held-out model/split observations: 111.
Excluded: six models with missing task-mean costs and two with all-zero reported costs.

| Method | Total runs | MAE (percentage points) | Estimated mean cost (USD) |
|---|---:|---:|---:|
| uniform+model | 108 | 1.751 | 196.35 |
| ours | 108 | 1.751 | 196.35 |
| uniform+model | 162 | 1.378 | 294.85 |
| ours | 162 | 0.986 | 271.66 |
| uniform+model | 216 | 0.862 | 392.70 |
| ours | 216 | 0.545 | 367.04 |
| uniform+model | 259 | 0.638 | 469.89 |
| ours | 259 | 0.197 | 441.25 |
| uniform+model | 270 | 0.566 | 488.50 |
| ours | 270 | 0.123 | 464.41 |

Mean per-model relative saving, ours 216 versus uniform+model 270: 25.37%.
Mean per-model relative saving, ours 216 versus full evaluation 324: 38.05%.
Ratio-of-summed-model-costs saving: 24.86%.
The comparison is at similar observed mean errors, not a formal equivalence claim.
All original all-agent checkpoint MAEs match the archived rerun experiment within 1e-10.
