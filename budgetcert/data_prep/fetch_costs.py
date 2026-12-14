"""Extend the per-cell price matrix beyond mini-SWE-agent.

Every SWE-bench Verified submission publishes its trajectories at s3://swe-bench-submissions/verified/<sub>/trajs,
and that bucket is anonymously readable. mini-SWE-agent and SWE-agent both record info.model_stats with
instance_cost, tokens_sent, tokens_received and api_calls. Other scaffolds use their own formats, so we probe each
one and record what it exposes rather than assuming.

Strategy: one submission per scaffold family first, so the cost line stops resting on a single framework.
Writes data/indep_verified/cost_multi.json  ->  {submission: {instance_id: {cost, sent, recv, calls}}}
"""
from budgetcert.paths import DATA, SCRATCH, REPO_LEGACY_ROOT
import json, os, re, sys, urllib.request, urllib.parse, collections
from pathlib import Path
import yaml

ROOT = REPO_LEGACY_ROOT
EXP = (SCRATCH / "swe_experiments/evaluation/verified")
BUCKET = "https://swe-bench-submissions.s3.amazonaws.com"
OUT = DATA / "indep_verified/cost_multi.json"
LIMIT_PER_SUB = int(sys.argv[1]) if len(sys.argv) > 1 else 500

meta = json.load(open(DATA / "indep_verified/metadata.json"))
known = {a["folder"] for a in meta["agents"]}

subs = []
for d in sorted(os.listdir(EXP)):
    p = EXP / d / "metadata.yaml"
    if not p.is_file() or d not in known:
        continue
    m = yaml.safe_load(open(p)) or {}
    tags = m.get("tags") or {}
    assets = m.get("assets") or {}
    if "trajs" in assets:
        subs.append((d, tags.get("agent") or "?"))

byfam = collections.defaultdict(list)
for d, fam in subs:
    byfam[fam].append(d)
print(f"{len(subs)} submissions with trajectory assets across {len(byfam)} scaffold families")

# one submission per family, newest first, skipping mini-SWE-agent which we already have
targets = []
for fam, ds in sorted(byfam.items(), key=lambda kv: -len(kv[1])):
    if fam == "mini-SWE-agent":
        continue
    targets.append((sorted(ds)[-1], fam))
print(f"probing {len(targets)} submissions, one per family")


def list_keys(sub, limit):
    keys, token = [], None
    while len(keys) < limit:
        q = {"list-type": "2", "prefix": f"verified/{sub}/trajs/", "max-keys": str(min(1000, limit - len(keys)))}
        if token:
            q["continuation-token"] = token
        try:
            with urllib.request.urlopen(f"{BUCKET}/?{urllib.parse.urlencode(q)}", timeout=60) as r:
                body = r.read().decode()
        except Exception as e:
            print(f"    list failed: {type(e).__name__}"); break
        keys += re.findall(r"<Key>([^<]+)</Key>", body)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", body)
        if not m:
            break
        token = m.group(1)
    return keys[:limit]


def stats_from(blob, name):
    """pull cost / tokens / calls out of whatever schema this scaffold uses"""
    try:
        d = json.loads(blob)
    except Exception:
        t = blob.decode(errors="ignore") if isinstance(blob, bytes) else blob
        m = re.search(r'"instance_cost"\s*:\s*([\d.]+)', t)
        return {"cost": float(m.group(1))} if m else None
    for path in (("info", "model_stats"), ("model_stats",), ("info", "stats"), ("stats",), ("info",)):
        node = d
        ok = True
        for k in path:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                ok = False; break
        if ok and isinstance(node, dict):
            out = {}
            for src, dst in (("instance_cost", "cost"), ("total_cost", "total_cost"), ("tokens_sent", "sent"),
                             ("tokens_received", "recv"), ("api_calls", "calls")):
                if src in node and isinstance(node[src], (int, float)):
                    out[dst] = node[src]
            if out:
                return out
    s = json.dumps(d)
    m = re.search(r'"(?:instance_)?cost"\s*:\s*([\d.]+)', s)
    return {"cost": float(m.group(1))} if m else None


res = json.load(open(OUT)) if OUT.exists() else {}
for sub, fam in targets:
    if sub in res and res[sub].get("_n", 0) > 0:
        print(f"  {fam:<28} {sub[:40]:<42} cached ({res[sub]['_n']})"); continue
    keys = list_keys(sub, LIMIT_PER_SUB)
    if not keys:
        print(f"  {fam:<28} {sub[:40]:<42} no keys"); res[sub] = {"_fam": fam, "_n": 0}; continue
    got = {}
    for k in keys:
        inst = os.path.basename(k).split(".")[0]
        try:
            with urllib.request.urlopen(f"{BUCKET}/{urllib.parse.quote(k)}", timeout=90) as r:
                blob = r.read()
        except Exception:
            continue
        st = stats_from(blob, k)
        if st:
            got[inst] = st
    res[sub] = {"_fam": fam, "_n": len(got), **{k: v for k, v in got.items()}}
    ex = next(iter(got.values())) if got else None
    print(f"  {fam:<28} {sub[:40]:<42} {len(got)}/{len(keys)} with stats | sample {ex}", flush=True)
    json.dump(res, open(OUT, "w"))

json.dump(res, open(OUT, "w"))
print(f"\nwrote {OUT}")
fam_ok = collections.Counter(v["_fam"] for v in res.values() if v.get("_n", 0) > 0)
print("families with usable cost:", dict(fam_ok))
