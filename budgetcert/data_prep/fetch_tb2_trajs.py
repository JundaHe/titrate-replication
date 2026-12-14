"""Pull Terminal-Bench 2.0 agent trajectories from the Harbor leaderboard.

Many submissions store one agent/trajectory.json per attempt, holding every step: timestamp, the agent's own message,
the keystrokes it sent, the observation it got back, and per-step token counts. verifier/reward.txt is the outcome.
That is two small files per attempt, 445 attempts per submission (89 tasks x 5 repeats), against a benchmark whose
127-agent response matrix we already hold.

Listing the repository as a whole never returns, and a deep recursive listing of one submission stalls on the API's
global cursor, so the only listing done here is one call per run directory to learn the attempt names; every file
after that is fetched by constructed path.
"""
from budgetcert.paths import DATA
import sys, os, json, time, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

R = "harborframework/terminal-bench-2-leaderboard"
OUT = (DATA / "tb2_trajs")
OUT.mkdir(parents=True, exist_ok=True)
api = HfApi()
WANT = ["agent/trajectory.json", "verifier/reward.txt"]


def ls(p, tries=3):
    for k in range(tries):
        try:
            return list(api.list_repo_tree(R, repo_type="dataset", path_in_repo=p))
        except Exception:
            time.sleep(1 + k)
    return []


def grab(p):
    try:
        hf_hub_download(R, p, repo_type="dataset", local_dir=str(OUT)); return 1
    except Exception:
        return 0


for t in sys.argv[1:]:
    t0 = time.time()
    base = f"submissions/terminal-bench/2.0/{t}"
    atts = []
    for r in [e.path for e in ls(base) if type(e).__name__ == "RepoFolder"]:
        atts += [e.path for e in ls(r) if type(e).__name__ == "RepoFolder"]
    paths = [a + "/" + w for a in atts for w in WANT]
    n = sum(ThreadPoolExecutor(24).map(grab, paths))
    print(f"{t:<44}{len(atts):>6} attempts{n:>7}/{len(paths)} files  {time.time()-t0:>6.0f}s", flush=True)
