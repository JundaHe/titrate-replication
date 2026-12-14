"""Build data/swe_verified_new: PTA's 86 old verified agents + unseen leaderboard agents (outcomes only)."""
from budgetcert.paths import DATA, SCRATCH, REPO_LEGACY_ROOT
import json, shutil, yaml, numpy as np, pandas as pd, torch
from pathlib import Path
ROOT = REPO_LEGACY_ROOT
EXP = (SCRATCH / "swe_experiments/evaluation/verified")
old_dir = DATA / "swe_verified_summary"; out = DATA / "swe_verified_new"; out.mkdir(exist_ok=True)
meta = json.load(open(old_dir/"metadata.json")); items = meta["instance_ids"]; idx = {i:j for j,i in enumerate(items)}
old_folders = [a["folder"] for a in meta["agents"]]
y_old = pd.read_csv(old_dir/"matrix.csv", header=None).to_numpy(float)
mask_old = np.load(old_dir/"summary_mask.npy"); q_old = np.load(old_dir/"quality_weight.npy")
emb_old = torch.load(old_dir/"summary_embeddings.pt", map_location="cpu", weights_only=False)
print("old", y_old.shape, mask_old.shape, tuple(emb_old.shape))

def load_outcomes(folder):
    d = EXP/folder
    if (d/"results/results.json").is_file():
        r = json.load(open(d/"results/results.json", encoding="utf-8-sig"))
        res = set(r.get("resolved") or []); n_sub = len(r.get("submitted") or r.get("completed") or []) or None
        return res, n_sub, "results.json"
    if (d/"per_instance_details.json").is_file():
        r = json.load(open(d/"per_instance_details.json"))
        res = {k for k,v in r.items() if v.get("resolved")}; return res, len(r), "per_instance_details"
    return None, None, None

def name_of(folder):
    for n in ("metadata.yaml","metadata.yml"):
        p = EXP/folder/n
        if p.is_file():
            m = yaml.safe_load(open(p)) or {}; info = m.get("info") or {}; tags = m.get("tags") or {}
            nm = info.get("name") or folder
            if "mini" in folder and tags.get("agent"): nm = f"{tags.get('agent')} {folder.split('_')[1]} + {nm}"
            return nm, tags
    return folder, {}

rows, new_agents, skipped = [], [], []
for folder in sorted(p.name for p in EXP.iterdir() if p.is_dir()):
    if folder in old_folders: continue
    res, n_sub, src = load_outcomes(folder)
    if res is None: skipped.append((folder,"no results")); continue
    if len(res) == 0: skipped.append((folder,"zero resolved (empty results)")); continue
    unknown = [i for i in res if i not in idx]
    if unknown: print("WARN", folder, len(unknown), "resolved ids not in item list")
    row = np.zeros(len(items)); 
    for i in res:
        if i in idx: row[idx[i]] = 1.0
    nm, tags = name_of(folder)
    rows.append(row); new_agents.append({"folder": folder, "name": nm, "split": "test_new", "source": src, "n_reported": n_sub, "resolved_rate": float(row.mean()), "agent": tags.get("agent"), "model": tags.get("model"), "date": folder[:8]})
print("new agents:", len(rows), "skipped:", skipped)
y = np.vstack([y_old, np.array(rows)]); n_new = len(rows); N, I = y.shape
mask = np.zeros((N,I), np.float32); mask[:len(old_folders)] = mask_old
q = np.zeros((N,I), np.float32); q[:len(old_folders)] = q_old
emb = torch.zeros((N,I,emb_old.shape[-1]), dtype=torch.float32); emb[:len(old_folders)] = emb_old
pd.DataFrame(y).to_csv(out/"matrix.csv", header=False, index=False)
np.save(out/"summary_mask.npy", mask); np.save(out/"quality_weight.npy", q); torch.save(emb, out/"summary_embeddings.pt")
agents = [dict(a, split="train_old") for a in meta["agents"]] + new_agents
meta_new = {**{k:v for k,v in meta.items() if k not in ("train_agent_indices","test_agent_indices","train_has_summary","test_has_summary")},
            "split": "verified_new_out_of_time", "n_agents": N, "n_old": len(old_folders), "n_new": n_new, "agents": agents, "n_summary_cells": int(mask.sum())}
json.dump(meta_new, open(out/"metadata.json","w"), indent=2, ensure_ascii=False)
# fold manifest: train = old agents with full summaries (>=500 cells, paper protocol), test = new agents
train = [{"folder": f, "name": a["name"]} for f,a in zip(old_folders, meta["agents"]) if mask_old[old_folders.index(f)].sum() >= 500]
test = [{"folder": a["folder"], "name": a["name"]} for a in new_agents]
fold_dir = DATA / "folds/verified_new"; fold_dir.mkdir(exist_ok=True)
json.dump({"split":"verified_new_out_of_time","fold":0,"n_folds":1,"n_train":len(train),"n_test":len(test),"train_models":train,"test_models":test,
           "notes":"train = PTA-IRT packaged verified agents with >=500 summary cells; test = leaderboard agents absent from PTA-IRT data (outcomes from swe-bench/experiments, trajectories optional)"},
          open(fold_dir/"fold_0.json","w"), indent=2)
print("matrix", y.shape, "train", len(train), "test", len(test))
print("new agents' resolved rate range", round(min(a["resolved_rate"] for a in new_agents),3), round(max(a["resolved_rate"] for a in new_agents),3))
print("post-2025-11 new agents:", sum(a["date"]>="20251101" for a in new_agents))
for a in new_agents: print(f"  {a['date']} {a['resolved_rate']:.3f} {a['source']:>20} {a['name'][:60]}")
