"""Build a first-class Terminal-Bench 2.0 dataset in our own format.

Why this benchmark deserves its own build: it is the only agent leaderboard we have where (a) every agent-task cell was run
several times, so the true per-cell success probability is estimable and the ground-truth ranking is not a single draw;
(b) the scaffold and the model are recorded separately, so scaffold-family folds are exact rather than inferred from folder
names; (c) submission dates are recorded, so chronological folds are exact.

Outputs data/indep_tbench2/:
  successes.npy, trials.npy  - integer counts per (agent, task)
  matrix.csv                 - per-cell success fraction (successes / trials)
  matrix_bin.csv             - majority-vote binarisation, for pipelines that need 0/1
  matrix_single.csv          - one attempt drawn per cell with a fixed seed, i.e. what a single-run leaderboard would have shown
  metadata.json              - instance ids, and per agent: folder, name, date, family (scaffold), model, org, reported accuracy
and folds under data/folds/indep_tbench2_{rolling,famcv4,cv5}/.
"""
from budgetcert.paths import DATA, EXTERNAL, REPO_LEGACY_ROOT
import json, re, numpy as np
from pathlib import Path

ROOT = REPO_LEGACY_ROOT
SRC = EXTERNAL / "agent_psychometrics/data/terminalbench/responses_per_attempt.jsonl"
OUT = DATA / "indep_tbench2"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)

rows = [json.loads(l) for l in open(SRC)]
tasks = sorted({t for r in rows for t in r["responses"]})
T = {t: j for j, t in enumerate(tasks)}
N = len(tasks)

recs = []
for r in rows:
    md = r.get("metadata", {}) or {}
    s = np.full(N, np.nan)
    n = np.zeros(N)
    for t, v in r["responses"].items():
        s[T[t]] = v["successes"]
        n[T[t]] = v["trials"]
    recs.append((r["subject_id"], md, s, n))

# keep agents with essentially complete coverage and at least three attempts everywhere they were run
keep = [i for i, (_, _, s, n) in enumerate(recs)
        if (~np.isnan(s)).sum() >= N - 2 and np.nanmin(np.where(n > 0, n, np.nan)) >= 3]
print(f"{len(rows)} leaderboard records -> {len(keep)} agents with >= {N - 2} of {N} tasks and >= 3 attempts per cell")

S = np.nan_to_num(np.stack([recs[i][2] for i in keep])).astype(int)
Nn = np.stack([recs[i][3] for i in keep]).astype(int)
Nn = np.where(Nn == 0, 1, Nn)
P = S / Nn


def fam(scaffold, org):
    k = (scaffold or "").lower().strip()
    k = re.sub(r"\s+", "-", k)
    k = re.sub(r"[^a-z0-9\-]", "", k)
    return k or ((org or "other").lower())


agents = []
seen = {}
for i in keep:
    sid, md, _, _ = recs[i]
    seen[sid] = seen.get(sid, 0) + 1
    uid = sid if seen[sid] == 1 else f"{sid}__{seen[sid]}"
    agents.append({
        "folder": uid,
        "name": f"{md.get('agent')} + {md.get('model')}",
        "date": (md.get("date") or "").replace("-", ""),
        "family": fam(md.get("agent"), md.get("agent_org")),
        "agent_tag": md.get("agent"),
        "model": md.get("model"),
        "model_org": md.get("model_org"),
        "agent_org": md.get("agent_org"),
        "source": "agent_psychometrics/terminalbench",
        "reported_accuracy": md.get("accuracy"),
        "rate": float(P[len(agents)].mean()),
    })

np.save(OUT / "successes.npy", S)
np.save(OUT / "trials.npy", Nn)
np.savetxt(OUT / "matrix.csv", P, delimiter=",", fmt="%.6f")
np.savetxt(OUT / "matrix_bin.csv", (P >= 0.5).astype(int), delimiter=",", fmt="%d")
single = np.array([[rng.permutation(np.r_[np.ones(S[i, j]), np.zeros(Nn[i, j] - S[i, j])])[0]
                    for j in range(N)] for i in range(len(keep))])
np.savetxt(OUT / "matrix_single.csv", single.astype(int), delimiter=",", fmt="%d")

json.dump({"split": "indep_tbench2", "benchmark": "Terminal-Bench 2.0", "encoder": "none", "embed_dim": 384,
           "n_agents": len(keep), "n_items": N, "instance_ids": tasks, "agents": agents, "n_summary_cells": 0,
           "note": "cell value in matrix.csv = successes/trials; successes.npy and trials.npy hold the counts; "
                   "matrix_single.csv is one attempt per cell (seed 2026), i.e. a single-run leaderboard"},
          open(OUT / "metadata.json", "w"), indent=1)

fams = {}
for a in agents:
    fams.setdefault(a["family"], []).append(a["folder"])
dates = np.array([int(a["date"]) if a["date"] else 0 for a in agents])
print(f"built {len(keep)} agents x {N} tasks; {len(fams)} scaffold families; dates {dates.min()}-{dates.max()}")
print(f"attempts per cell: min {Nn.min()}, median {np.median(Nn):.0f}, max {Nn.max()}")
print(f"pass rate: mean {P.mean():.3f}, range {P.mean(1).min():.3f}-{P.mean(1).max():.3f}")
print("top families:", sorted(((len(v), k) for k, v in fams.items()), reverse=True)[:8])


def dump(name, folds, trains=None):
    d = DATA / "folds" / name
    d.mkdir(parents=True, exist_ok=True)
    for k, te in enumerate(folds):
        tr = trains[k] if trains is not None else np.setdiff1d(np.arange(len(agents)), te)
        json.dump({"split": name, "fold": k,
                   "train_models": [{"folder": agents[i]["folder"], "name": agents[i]["name"]} for i in tr],
                   "test_models": [{"folder": agents[i]["folder"], "name": agents[i]["name"]} for i in te],
                   "n_train": len(tr), "n_test": len(te)}, open(d / f"fold_{k}.json", "w"))
    print(f"  {name}: {len(folds)} folds, test sizes {[len(t) for t in folds]}")


# chronological rolling: quarterly cuts over the observed date range
cuts = [20251201, 20260101, 20260201, 20260301, 20260401]
roll, roll_tr = [], []
for k, c in enumerate(cuts):
    hi = cuts[k + 1] if k + 1 < len(cuts) else 99999999
    te = np.where((dates >= c) & (dates < hi))[0]
    tr = np.where(dates < c)[0]
    if len(te) >= 8 and len(tr) >= 15:
        roll.append(te); roll_tr.append(tr)
dump("indep_tbench2_rolling", roll, roll_tr)

# scaffold-family grouped 4-fold, balanced greedily by agent count
order = sorted(fams, key=lambda f: -len(fams[f]))
groups = [[] for _ in range(4)]
load = [0] * 4
for f in order:
    g = int(np.argmin(load))
    groups[g].append(f)
    load[g] += len(fams[f])
idx = {a["folder"]: i for i, a in enumerate(agents)}
dump("indep_tbench2_famcv4", [np.array([idx[x] for f in g for x in fams[f]]) for g in groups])

# random 5-fold
dump("indep_tbench2_cv5", np.array_split(np.random.default_rng(7).permutation(len(agents)), 5))
