"""History-size sensitivity using the current paper's score-prediction pipeline.

Run with CERT_CAP=99, LAM_SPLIT=1 and BUDGETCERT_DATA set. Results are
separate from the older fixed-shrinkage compression experiment.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from budgetcert.paths import RESULTS
from budgetcert.certificate.cert_eval import G, load, pick_lambda_cert
from budgetcert.core.fit_auto import pick_lambda
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.core.method_v1 import P2
from budgetcert.core.splits import get_split
from budgetcert.prediction.score_pred import replay_used, CAP, PRED, SEL_RULE

OUT = RESULTS / "rebuttal/history_current"
TAGS = ["indep_verified", "indep_lite", "hal:corebench_hard", "hal:taubench_airline", "tb2"]
LABELS = ["SWE-bench Verified", "SWE-bench Lite", "CORE-bench Hard", "τ-bench airline", "Terminal-Bench 2.0"]


def run_one(tag, rep, size):
    path = OUT / "raw" / f"{tag.replace(':', '')}_r{rep:02d}_m{size}.json"
    if path.exists():
        return str(path), "cached"
    y, full = load(tag)
    n, count = y.shape
    tr_all, test = get_split(tag, n, rep)
    train = tr_all[:size]
    assert len(train) == size and not set(train) & set(test)
    yh, fh = y[train], full[train]
    local = np.arange(size)
    cache_source = None
    lam_cert = None
    if size == len(tr_all):
        for f in sorted((RESULTS / "cert_eval_nocap_v11").glob(f"{tag.replace(':', '')}_r*.json")):
            for rec in json.loads(f.read_text()):
                if rec["rep"] == rep and "lam" in rec:
                    lam_cert = float(rec["lam"])
                    cache_source = {"path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                    break
            if lam_cert is not None:
                break
    if lam_cert is None:
        lam_cert = pick_lambda_cert(yh, fh, local, rep, count, count)
    lam_pred = pick_lambda(yh, local, rep, full=fh)
    a, b, th = fit_2pl_lam(yh, lam_cert)
    ap, bp, thp = fit_2pl_lam(yh, lam_pred)
    k = max(2, round(.1 * count))
    selected = replay_used(y, test, a, b, float(th.mean()), float(th.std()), count, {k}, 40000 + rep)[k][1]
    pg = np.clip(P2(ap[None, :], bp[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    predictions = []
    for agent, used in zip(test, selected):
        lw = -.5 * ((G - thp.mean()) / thp.std()) ** 2
        lw += sum(np.log(pg[:, j]) if y[agent, j] else np.log(1 - pg[:, j]) for j in used)
        weights = np.exp(lw - lw.max()); weights /= weights.sum()
        probs = P2(ap, bp, float(weights @ G))
        remaining = np.setdiff1d(np.arange(count), used)
        predictions.append(float((y[agent, used].sum() + probs[remaining].sum()) / count))
    predictions = np.asarray(predictions)
    assert np.all(np.isfinite(predictions))
    verification = None
    archived = RESULTS / f"score_pred_v12/{tag.replace(':', '')}.json"
    if size == len(tr_all) and archived.exists():
        rec = next(r for r in json.loads(archived.read_text())["rows"] if r["rep"] == rep)
        np.testing.assert_allclose(full[test], rec["truth"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(predictions, rec["K"][str(k)]["mix"], atol=1e-12, rtol=0)
        verification = {"path": str(archived), "max_error": float(np.max(np.abs(predictions - rec["K"][str(k)]["mix"])))}
    record = dict(tag=tag, rep=rep, history=size, full_history=len(tr_all), tasks=k,
                  train=train.tolist(), test=test.tolist(), lambda_cert=float(lam_cert), lambda_pred=float(lam_pred),
                  lambda_cert_source=cache_source, prediction=predictions.tolist(), truth=full[test].tolist(),
                  mae_points=float(100 * np.mean(np.abs(predictions - full[test]))), archive_check=verification)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")
    return str(path), "done"


def summarize():
    summaries = {}
    lines = ["# Current TITRATE: historical pool sensitivity", "",
             "30 random 75/25 splits; nested history subsets; fixed 10% task budget. MAE in percentage points.", "",
             "| Benchmark | Tasks | 5 agents | 15 | 20 | 30 | Full pool | Smallest tested history meeting criterion |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, label in zip(TAGS, LABELS):
        y, _ = load(tag); full_size = int(.75 * len(y))
        sizes = sorted({5, 15, 20, 30, full_size})
        records = {}
        for size in sizes:
            records[size] = [json.loads((OUT / "raw" / f"{tag.replace(':', '')}_r{rep:02d}_m{size}.json").read_text()) for rep in range(30)]
        base = np.array([r["mae_points"] for r in records[full_size]])
        cells = {}
        for size in sizes:
            values = np.array([r["mae_points"] for r in records[size]])
            delta = values - base
            rng = np.random.default_rng(0)
            boot = rng.choice(delta, (3000, 30)).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            cells[size] = {"mae_points": float(values.mean()), "delta_points": float(delta.mean()),
                           "delta_ci": [float(lo), float(hi)], "within_half_point": bool(hi < .5)}
        minimum = next(m for m in sizes if all(cells[x]["within_half_point"] for x in sizes if x >= m))
        summaries[tag] = dict(label=label, tasks=records[full_size][0]["tasks"], full_history=full_size,
                              smallest_tested_history=minimum, sizes=cells)
        vals = [f"{cells[m]['mae_points']:.2f}" for m in (5, 15, 20, 30, full_size)]
        vals[-1] += f" ({full_size} agents)"
        lines.append(f"| {label} | {summaries[tag]['tasks']} | " + " | ".join(vals) + f" | {minimum} |")
    (OUT / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", action="store_true", help="Verify full-pool replay against stored current results.")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    assert CAP == 99 and PRED == "point" and SEL_RULE == "info"
    assert os.environ.get("SEL", "logloss") == "logloss" and os.environ.get("SEL_INFO", "point") == "point"
    assert os.environ.get("SPLIT_BASE", "20000") == "20000"
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(); return
    if args.check:
        for tag in TAGS:
            y, _ = load(tag)
            print(run_one(tag, 0, int(.75 * len(y))), flush=True)
        return
    jobs = []
    for tag in TAGS:
        y, _ = load(tag)
        for rep in range(30):
            for size in sorted({5, 15, 20, 30, int(.75 * len(y))}):
                jobs.append((tag, rep, size))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_one, *job): job for job in jobs}
        failures = []
        for future in as_completed(pending):
            try:
                print(run_one.__name__, future.result(), flush=True)
            except Exception as e:
                failures.append({"job": pending[future], "error": repr(e)})
                print("FAILED", failures[-1], flush=True)
        (OUT / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
        if failures:
            raise RuntimeError(f"{len(failures)} jobs failed; see failures.json")
    summarize()


if __name__ == "__main__":
    main()
