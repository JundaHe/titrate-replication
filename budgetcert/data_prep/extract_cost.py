"""Extract a per-(agent, task) COST matrix in dollars from the raw trajectories. Long-horizon agent tasks differ from
multiple-choice items in that each administration has a large and highly variable price; a cost matrix lets us ask what
adaptive testing should optimise when items are not interchangeable in price."""
from budgetcert.paths import DATA, REPO_LEGACY_ROOT, TRAJS
import json, glob, os, numpy as np
from pathlib import Path
ROOT = REPO_LEGACY_ROOT
meta = json.load(open(DATA / "indep_verified/metadata.json"))
ids = meta["instance_ids"]; T = {t: j for j, t in enumerate(ids)}
folders = {a["folder"]: i for i, a in enumerate(meta["agents"])}
dirs = sorted(glob.glob(str(TRAJS / "*/")))
print(f"{len(dirs)} trajectory directories; {sum(f.rstrip('/').split('/')[-1] in folders for f in dirs)} match a Verified agent")
C = np.full((len(meta["agents"]), len(ids)), np.nan)
K = np.full_like(C, np.nan)
rows = []
for dpath in dirs:
    name = os.path.basename(dpath.rstrip("/"))
    if name not in folders: continue
    i = folders[name]; got = 0
    for f in glob.glob(os.path.join(dpath, "*.traj.json")):
        inst = os.path.basename(f).replace(".traj.json", "")
        if inst not in T: continue
        try:
            st = json.load(open(f)).get("info", {}).get("model_stats", {})
        except Exception: continue
        c = st.get("instance_cost"); k = st.get("api_calls")
        if c is not None: C[i, T[inst]] = float(c); got += 1
        if k is not None: K[i, T[inst]] = float(k)
    rows.append((name, got))
    print(f"  {name:<50} {got} tasks", flush=True)
np.save(DATA / "indep_verified/cost_usd.npy", C)
np.save(DATA / "indep_verified/api_calls.npy", K)
ok = ~np.isnan(C)
print(f"\ncost matrix: {ok.any(1).sum()} agents x {ok.any(0).sum()} tasks covered; {ok.mean():.3f} of all cells")
if ok.any():
    Y = np.loadtxt(DATA / "indep_verified/matrix.csv", delimiter=",")
    c = C[ok]; y = Y[ok]
    print(f"cost per task: median ${np.median(c):.3f}, mean ${c.mean():.3f}, p90 ${np.percentile(c,90):.3f}, max ${c.max():.2f}")
    print(f"cost of solved tasks ${c[y==1].mean():.3f} vs unsolved ${c[y==0].mean():.3f} (ratio {c[y==0].mean()/max(c[y==1].mean(),1e-9):.2f}x)")
    pj = np.array([np.nanmean(Y[ok.any(1)][:, j]) for j in range(len(ids))])
    cj = np.nanmean(np.where(ok, C, np.nan), 0)
    m = ~np.isnan(cj)
    print(f"corr(task difficulty 1-p, task mean cost) = {np.corrcoef(1 - pj[m], cj[m])[0,1]:.3f}")
    print(f"per-agent total cost of a full 500-task run: median ${np.nanmedian(np.nansum(np.where(ok, C, np.nan), 1)):.0f}")
