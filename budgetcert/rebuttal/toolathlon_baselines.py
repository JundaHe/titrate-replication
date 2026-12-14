"""Summarize official Toolathlon baselines in the paper's fixed-budget layout.

Consumes the existing official adapters and current TITRATE score predictions;
does not implement or modify any baseline. Requires all 30 splits.
"""
import hashlib
import json

import numpy as np
from scipy.stats import kendalltau

from budgetcert.paths import RESULTS, WORK
from budgetcert.certificate.cert_eval import load
from budgetcert.core.splits import get_split

TAG = "indep_toolathlon"
OUT = RESULTS / "rebuttal/toolathlon_baselines"


def main():
    y, full = load(TAG)
    sources = {}

    def read(path):
        raw = path.read_bytes()
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    ours = read(RESULTS / f"score_pred_v12/{TAG}.json")
    fluid = read(RESULTS / f"fluid_official_{TAG}.json")
    ours = {r["rep"]: r for r in ours["rows"]}
    assert set(ours) == set(range(30))
    atlas = {}
    atlas_paths = {}
    for rep in range(30):
        work = WORK / f"atlas_work/{TAG}_r{rep:02d}"
        atlas[rep] = read(work / "pirt.json")
        done = read(work / "done.json")
        atlas_paths[rep] = done["paths"]
        _, test = get_split(TAG, len(y), rep)
        assert test.tolist() == done["tst"] == atlas[rep]["tst"]
        assert set(done["paths"]) == set(map(str, test)), "Official ATLAS skipped a held-out agent"
    rng = np.random.default_rng(0)
    result = {"benchmark": "Toolathlon", "agents": len(y), "tasks": y.shape[1], "splits": 30,
              "protocol": "Same task-selection protocol as the paper's Terminal-Bench comparison: "
                          "three executions per selected task, majority labels for fitting/CAT, "
                          "reference score averages all three executions. Not rerun allocation.",
              "budgets": {}, "sources_sha256": sources}
    for fraction in (.1, .2):
        k = round(fraction * y.shape[1])
        per = {m: [] for m in ("Fluid", "ATLAS", "TITRATE")}
        predictions = []
        for rep in range(30):
            _, test = get_split(TAG, len(y), rep)
            truth = full[test]
            assert all(len(path[0]) >= k for path in atlas_paths[rep].values()), "ATLAS did not administer the stated task count"
            np.testing.assert_array_equal(truth, ours[rep]["truth"])
            np.testing.assert_array_equal(truth, fluid["est"]["truth"][rep])
            np.testing.assert_array_equal(truth, atlas[rep]["K"][str(k)]["truth"])
            pred = {
                "Fluid": np.asarray(fluid["est"]["score"][str(k)][rep]),
                "ATLAS": np.asarray(atlas[rep]["K"][str(k)]["pred"]),
                "TITRATE": np.asarray(ours[rep]["K"][str(k)]["mix"]),
            }
            for method, p in pred.items():
                assert p.shape == truth.shape and np.isfinite(p).all()
                tau = np.mean([kendalltau(truth, p + rng.normal(0, 1e-9, len(p))).statistic for _ in range(12)])
                per[method].append({"mae": float(100 * np.mean(np.abs(p - truth))), "tau": float(tau)})
            predictions.append({"rep": rep, "test": test.tolist(), "truth": truth.tolist(),
                                "prediction": {m: p.tolist() for m, p in pred.items()}})
        means = {m: {metric: float(np.mean([r[metric] for r in records])) for metric in ("mae", "tau")}
                 for m, records in per.items()}
        paired = {}
        for method in ("Fluid", "ATLAS"):
            paired[method] = {}
            for metric in ("mae", "tau"):
                delta = np.array([o[metric] - b[metric] for o, b in zip(per["TITRATE"], per[method])])
                boot_rng = np.random.default_rng(1)
                boot = delta[boot_rng.integers(0, 30, (2000, 30))].mean(1)
                paired[method][metric] = {"mean_difference": float(delta.mean()),
                                         "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}
        result["budgets"][str(k)] = {"fraction": fraction, "means": means, "paired_titrate_minus_baseline": paired,
                                    "per_split_metrics": per, "predictions": predictions}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Toolathlon: official baseline comparison", "", result["protocol"], "",
             "MAE in percentage points (lower is better); Kendall τ (higher is better); mean over 30 splits.", "",
             "| Method | MAE, 10% (11 tasks) | τ, 10% | MAE, 20% (22 tasks) | τ, 20% |",
             "|---|---:|---:|---:|---:|"]
    for method in ("Fluid", "ATLAS", "TITRATE"):
        cells = []
        for k in (11, 22):
            row = result["budgets"][str(k)]["means"][method]
            cells.extend([f"{row['mae']:.2f}", f"{row['tau']:.3f}"])
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines += ["", "Paired 95% intervals for TITRATE minus each baseline:", "",
              "| Tasks | Baseline | ΔMAE [95% CI] | Δτ [95% CI] |", "|---:|---|---|---|"]
    for k in (11, 22):
        for method in ("Fluid", "ATLAS"):
            cells = []
            for metric in ("mae", "tau"):
                d = result["budgets"][str(k)]["paired_titrate_minus_baseline"][method][metric]
                cells.append(f"{d['mean_difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
            lines.append(f"| {k} | {method} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
