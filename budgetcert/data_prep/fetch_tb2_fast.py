"""Fetch Terminal-Bench 2.0 attempt trajectories with one HTTP request per file.

hf_hub_download issues a metadata request before every download and, unauthenticated, that halves an already limited
rate. The paths here are known once the attempt names are listed, so a plain GET against the resolve endpoint is
enough. Files already on disk are skipped, so the job is resumable and safe to relaunch.
"""
from budgetcert.paths import DATA
import sys, os, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import HfApi

R = "harborframework/terminal-bench-2-leaderboard"
BASE = f"https://huggingface.co/datasets/{R}/resolve/main/"
OUT = (DATA / "tb2_trajs")
api = HfApi()
WANT = ["agent/trajectory.json", "verifier/reward.txt"]


def ls(p, tries=3):
    for k in range(tries):
        try:
            return list(api.list_repo_tree(R, repo_type="dataset", path_in_repo=p))
        except Exception:
            time.sleep(1 + k)
    return []


def grab(rel):
    dst = OUT / rel
    if dst.is_file() and dst.stat().st_size > 0:
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    for k in range(3):
        try:
            req = urllib.request.Request(BASE + urllib.parse.quote(rel), headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dst.write_bytes(r.read())
            return 1
        except Exception:
            time.sleep(0.5 * (k + 1))
    return 0


for t in sys.argv[1:]:
    t0 = time.time()
    atts = []
    for r in [e.path for e in ls(f"submissions/terminal-bench/2.0/{t}") if type(e).__name__ == "RepoFolder"]:
        atts += [e.path for e in ls(r) if type(e).__name__ == "RepoFolder"]
    paths = [a + "/" + w for a in atts for w in WANT]
    n = sum(ThreadPoolExecutor(32).map(grab, paths))
    print(f"{t:<44}{len(atts):>6} attempts{n:>7}/{len(paths)} files  {time.time()-t0:>6.0f}s", flush=True)
