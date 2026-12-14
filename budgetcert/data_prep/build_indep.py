"""Independent benchmark construction from swe-bench/experiments only (no PTA-IRT data).
Outputs data/indep_{lite,verified}/ (matrix, zero summary arrays, metadata) + folds: rolling chronological, family-grouped 4-fold CV, leave-one-family-out."""
from budgetcert.paths import DATA, SCRATCH, REPO_LEGACY_ROOT
import json, yaml, re, numpy as np, pandas as pd, torch
from pathlib import Path
from collections import Counter, defaultdict
EXP = (SCRATCH / "swe_experiments/evaluation")
ROOT = REPO_LEGACY_ROOT
import os
from datasets import load_dataset

FAMILY_RULES = [  # (regex on folder or agent tag, family)
    (r"mini-v|mini-swe|minisweagent", "mini-swe-agent"), (r"sweagent|swe-agent", "swe-agent"), (r"openhands|opendevin|codeact", "openhands"),
    (r"agentless", "agentless"), (r"moatless", "moatless"), (r"autocoderover|acr", "autocoderover"), (r"amazon-q|amazon_q", "amazon-q"),
    (r"^rag_|_rag_", "rag"), (r"codefuse", "codefuse"), (r"kgcompass", "kgcompass"), (r"livesweagent|live-swe", "live-swe-agent"),
    (r"nfactorial", "nfactorial"), (r"lingma", "lingma"), (r"gru", "gru"), (r"trae", "trae"), (r"refact", "refact"), (r"tools", "tools"),
    (r"composio", "composio"), (r"isoform", "isoform"), (r"experepair", "experepair"), (r"swe-fixer|swefixer", "swe-fixer"), (r"prometheus", "prometheus"),
    (r"zai_|glm", "zai"), (r"entropo", "entropo"), (r"artemis", "artemis"), (r"epam", "epam"), (r"deepswerl|deepswe", "deepswe"), (r"marscode", "marscode"),
    (r"blackbox", "blackbox"), (r"devlo", "devlo"), (r"emergent", "emergent"), (r"warp", "warp"), (r"augment", "augment"), (r"navie|appmap", "appmap"),
    (r"honeycomb", "honeycomb"), (r"codestory|aide", "codestory"), (r"patched", "patched"), (r"lingxi", "lingxi"), (r"masai", "masai"), (r"semagent", "semagent"),
]
def family(folder, tags):
    ag = str(tags.get("agent") or "").lower(); key = folder.lower() + " " + ag
    for rx, fam in FAMILY_RULES:
        if re.search(rx, key): return fam
    return re.sub(r"^\d{8}_", "", folder).split("_")[0].split("-")[0].lower() or "other"

def build(split, hf_name, out_name):
    ds = load_dataset(hf_name, split="test"); items = sorted(ds["instance_id"]); idx = {i: j for j, i in enumerate(items)}
    agents, rows = [], []
    for d in sorted(p for p in (EXP / split).iterdir() if p.is_dir()):
        f = d.name; res = None; src = None
        if (d / "results/results.json").is_file():
            r = json.load(open(d / "results/results.json", encoding="utf-8-sig")); res = set(r.get("resolved") or []); src = "results.json"
        elif (d / "per_instance_details.json").is_file():
            r = json.load(open(d / "per_instance_details.json")); res = {k for k, v in r.items() if v.get("resolved")}; src = "per_instance"
        if res is None or len(res) == 0: continue
        m = yaml.safe_load(open(d / "metadata.yaml")) if (d / "metadata.yaml").is_file() else {}; info = m.get("info") or {}; tags = m.get("tags") or {}
        row = np.zeros(len(items))
        for r in res:
            if r in idx: row[idx[r]] = 1
        agents.append({"folder": f, "name": info.get("name") or f, "date": f[:8], "family": family(f, tags), "agent_tag": tags.get("agent"), "model": tags.get("model"), "source": src, "rate": float(row.mean())})
        rows.append(row)
    y = np.array(rows); N, I = y.shape; out = DATA / out_name; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(y).to_csv(out / "matrix.csv", header=False, index=False)
    np.save(out / "summary_mask.npy", np.zeros((N, I), np.float32)); np.save(out / "quality_weight.npy", np.zeros((N, I), np.float32))
    torch.save(torch.zeros((N, I, 384)), out / "summary_embeddings.pt")
    json.dump({"split": f"indep_{split}", "encoder": "none", "embed_dim": 384, "n_agents": N, "n_items": I, "instance_ids": items, "agents": agents, "n_summary_cells": 0}, open(out / "metadata.json", "w"), indent=1)
    fams = Counter(a["family"] for a in agents)
    print(f"{out_name}: {N} agents x {I} items; families: {len(fams)}; top: {fams.most_common(8)}")
    # folds
    fdir = DATA / "folds"; rng = np.random.default_rng(42)
    def write(name, k, tr, te, extra):
        d = fdir / name; d.mkdir(parents=True, exist_ok=True)
        json.dump({"split": name, "fold": k, "train_models": [{"folder": agents[i]["folder"], "name": agents[i]["name"]} for i in tr],
                   "test_models": [{"folder": agents[i]["folder"], "name": agents[i]["name"]} for i in te], "n_train": len(tr), "n_test": len(te), **extra}, open(d / f"fold_{k}.json", "w"), indent=1)
    dates = np.array([a["date"] for a in agents])
    cuts = {"verified": ["20250101", "20250601", "20250901", "20251101", "20260101"], "lite": ["20240701", "20241001", "20250101", "20250401"], "test": ["20240801", "20241101", "20250301"]}[split]
    k = 0
    for i, t in enumerate(cuts):
        t_end = cuts[i + 1] if i + 1 < len(cuts) else "99999999"; tr = np.where(dates < t)[0]; te = np.where((dates >= t) & (dates < t_end))[0]
        if len(te) >= 5 and len(tr) >= 15: write(f"indep_{split}_rolling", k, tr, te, {"cut": t, "cut_end": t_end}); k += 1
    print(f"  rolling folds: {k}")
    famlist = sorted(fams); rng.shuffle(famlist); groups = [famlist[i::4] for i in range(4)]
    for k, g in enumerate(groups):
        te = [i for i, a in enumerate(agents) if a["family"] in g]; tr = [i for i in range(N) if i not in set(te)]; write(f"indep_{split}_famcv4", k, tr, te, {"test_families": g})
    print(f"  family-grouped 4-fold: test sizes {[sum(1 for a in agents if a['family'] in g) for g in groups]}")
    k = 0
    for fam, c in fams.most_common():
        if c < 4: break
        te = [i for i, a in enumerate(agents) if a["family"] == fam]; tr = [i for i in range(N) if i not in set(te)]; write(f"indep_{split}_lofo", k, tr, te, {"test_family": fam}); k += 1
    print(f"  leave-one-family-out folds: {k}")
import sys
if len(sys.argv) > 1 and sys.argv[1] == "full": build("test", "princeton-nlp/SWE-bench", "indep_full")
else:
    build("lite", "princeton-nlp/SWE-bench_Lite", "indep_lite"); build("verified", "princeton-nlp/SWE-bench_Verified", "indep_verified")
