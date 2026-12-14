"""Download trajs for mini-swe-agent verified entries (S3 bash-only prefix) that PTA-IRT lacks."""
from budgetcert.paths import DATA, SCRATCH, TRAJS
import boto3, json, os, sys, yaml, concurrent.futures as cf
from botocore import UNSIGNED
from botocore.config import Config
from pathlib import Path
EXP = (SCRATCH / "swe_experiments/evaluation/verified")
OUT = TRAJS
old = {a["folder"] for a in json.load(open(DATA / "swe_verified_summary/metadata.json"))["agents"]}
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED)); B = "swe-bench-submissions"
targets = []
for d in sorted(EXP.iterdir()):
    if d.name in old or not (d/"per_instance_details.json").is_file(): continue
    m = yaml.safe_load(open(d/"metadata.yaml")); tr = (m.get("assets") or {}).get("trajs","")
    if tr.startswith("s3://"): targets.append((d.name, tr[len("s3://swe-bench-submissions/"):].rstrip("/")+"/"))
print(len(targets), "targets", flush=True)
def fetch(t):
    folder, prefix = t; dest = OUT/folder; dest.mkdir(parents=True, exist_ok=True)
    pg = s3.get_paginator("list_objects_v2"); keys = [o["Key"] for p in pg.paginate(Bucket=B, Prefix=prefix) for o in p.get("Contents",[])]
    n = 0
    for k in keys:
        if not (k.endswith(".traj.json") or k.endswith(".traj")): continue
        f = dest/(k.split("/")[-1] if k.endswith(".traj.json") else k.split("/")[-1][:-5] + ".traj.json")
        if f.is_file() and f.stat().st_size > 0: continue
        s3.download_file(B, k, str(f)); n += 1
    return folder, len(keys), n
with cf.ThreadPoolExecutor(6) as ex:
    for folder, tot, n in ex.map(fetch, targets): print(f"{folder}: {tot} keys, {n} downloaded", flush=True)
print("DONE", flush=True)
