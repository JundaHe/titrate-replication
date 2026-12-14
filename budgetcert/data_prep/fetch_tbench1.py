"""Fetch the Terminal-Bench leaderboard's per-trial records.

Factory-AI/terminal-bench-leaderboard keeps every run directory in git, publicly readable, with one results.json per
(agent config, trial, task) holding is_resolved, failure_mode, total_input_tokens, total_output_tokens and four pairs
of timestamps. That gives us, for the first time, repeated runs WITH per-run token counts and wall-clock time across
six different scaffolds - not one framework.

Writes data/indep_tbench1x/trials.json:
    {config: {"scaffold":..., "model":..., "trials": {trial: {task: {resolved, in_tok, out_tok, agent_sec, test_sec,
                                                                     failure_mode}}}}}
"""
from budgetcert.paths import REPO, DATA, REPO_LEGACY_ROOT
import json, os, sys, time, urllib.request, urllib.parse
from pathlib import Path
from datetime import datetime

ROOT = REPO_LEGACY_ROOT
OUT = DATA / "indep_tbench1x"
OUT.mkdir(parents=True, exist_ok=True)
REPO = "Factory-AI/terminal-bench-leaderboard"
API = f"https://api.github.com/repos/{REPO}/contents"
RAW = f"https://raw.githubusercontent.com/{REPO}/main"
SUITE = "results/terminal-bench-core@0.1.1"
TOK = os.environ.get("GITHUB_TOKEN")


def get(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                       "User-Agent": "research-script"})
            if TOK:
                req.add_header("Authorization", f"Bearer {TOK}")
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:
            if k == tries - 1:
                return None
            time.sleep(3 * (k + 1))


def ls(path):
    d = get(f"{API}/{urllib.parse.quote(path)}")
    return d if isinstance(d, list) else []


def secs(a, b):
    try:
        f = "%Y-%m-%dT%H:%M:%S.%f" if "." in a else "%Y-%m-%dT%H:%M:%S"
        return (datetime.strptime(b.replace("Z", ""), f) - datetime.strptime(a.replace("Z", ""), f)).total_seconds()
    except Exception:
        return None


store_path = OUT / "trials.json"
store = json.load(open(store_path)) if store_path.exists() else {}
configs = ls(SUITE)
print(f"{len(configs)} agent configurations on the Terminal-Bench 1.0 leaderboard")

for cfg in configs:
    name = cfg["name"]
    if name in store and store[name].get("_done"):
        print(f"  {name:<46} cached ({store[name]['_cells']} cells)"); continue
    trials = [t for t in ls(f"{SUITE}/{name}") if t["type"] == "dir"]
    rec = {"_trials": len(trials), "trials": {}}
    cells = 0
    for tr in trials:
        tasks = [x for x in ls(f"{SUITE}/{name}/{tr['name']}") if x["type"] == "dir"]
        got = {}
        for tk in tasks:
            leaf = ls(f"{SUITE}/{name}/{tr['name']}/{tk['name']}")
            sub = [x for x in leaf if x["type"] == "dir"]
            target = sub[0]["path"] if sub else None
            if target is None:
                continue
            j = get(f"{RAW}/{urllib.parse.quote(target)}/results.json")
            if not isinstance(j, dict):
                continue
            got[tk["name"]] = {
                "resolved": bool(j.get("is_resolved")),
                "in_tok": j.get("total_input_tokens"),
                "out_tok": j.get("total_output_tokens"),
                "agent_sec": secs(j.get("agent_started_at", ""), j.get("agent_ended_at", "")),
                "test_sec": secs(j.get("test_started_at", ""), j.get("test_ended_at", "")),
                "failure_mode": j.get("failure_mode"),
            }
        rec["trials"][tr["name"]] = got
        cells += len(got)
        print(f"    {name} / {tr['name']}: {len(got)} tasks", flush=True)
    rec["_cells"] = cells
    rec["_done"] = True
    store[name] = rec
    json.dump(store, open(store_path, "w"))
    print(f"  {name:<46} {len(trials)} trials, {cells} cells", flush=True)

json.dump(store, open(store_path, "w"))
tot = sum(v.get("_cells", 0) for v in store.values())
print(f"\nwrote {store_path}: {len(store)} configurations, {tot} agent-trial-task cells")
