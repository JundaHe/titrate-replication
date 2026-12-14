"""Download per-instance test reports (report.json, or legacy *.eval.log) for all Verified agents in data/indep_verified."""
from budgetcert.paths import DATA, SCRATCH, TESTLOGS
import boto3, json, yaml, concurrent.futures as cf, os
from botocore import UNSIGNED
from botocore.config import Config
from pathlib import Path
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, max_pool_connections=64)); B = "swe-bench-submissions"
EXP = (SCRATCH / "swe_experiments/evaluation/verified")
OUT = TESTLOGS; OUT.mkdir(exist_ok=True)
meta = json.load(open(DATA / "indep_verified/metadata.json"))
def prefix_for(f):
    m = yaml.safe_load(open(EXP / f / "metadata.yaml")) if (EXP / f / "metadata.yaml").is_file() else {}
    logs = ((m.get("assets") or {}).get("logs") or f"s3://swe-bench-submissions/verified/{f}/logs"); return logs[len("s3://swe-bench-submissions/"):].rstrip("/") + "/"
def fetch_agent(f):
    dest = OUT / f; dest.mkdir(exist_ok=True); prefix = prefix_for(f)
    try:
        pg = s3.get_paginator("list_objects_v2"); keys = [o["Key"] for p in pg.paginate(Bucket=B, Prefix=prefix) for o in p.get("Contents", [])]
    except Exception as e: return f, "list-failed", 0
    rep = [k for k in keys if k.endswith("/report.json")]; ev = [k for k in keys if k.endswith(".eval.log")]
    todo = [(k, dest / (k.split("/")[-2] + ".report.json")) for k in rep] if len(rep) >= 400 else [(k, dest / (k.split("/")[-1].split(".")[0] + ".eval.log")) for k in ev]
    kind = "report" if len(rep) >= 400 else ("evallog" if len(ev) >= 400 else "none")
    n = 0
    def one(kd):
        k, d = kd
        if d.is_file() and d.stat().st_size > 0: return 0
        try: s3.download_file(B, k, str(d)); return 1
        except Exception: return 0
    with cf.ThreadPoolExecutor(16) as ex: n = sum(ex.map(one, todo))
    return f, kind, n
folders = [a["folder"] for a in meta["agents"]]
with cf.ThreadPoolExecutor(6) as ex:
    for f, kind, n in ex.map(fetch_agent, folders): print(f"{f}: {kind} {n} downloaded", flush=True)
print("DONE", flush=True)
