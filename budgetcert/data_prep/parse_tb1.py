"""Parse the Terminal-Bench 1.0 leaderboard clone into a per-cell table.

Factory-AI/terminal-bench-leaderboard keeps every trial directory in git. Each leaf holds results.json with
is_resolved, failure_mode, token counts and four timestamp pairs, and two of the eighteen configurations also kept the
asciinema recording of the agent's terminal session. Those two are the only public source we have of REPEATED runs of
the same agent on the same task WITH the trajectory of each run, which is what separates "this run is going badly"
from "this task is hard".

Writes data/indep_tbench1x/cells.jsonl, one row per (config, trial, task).
"""
from budgetcert.paths import DATA, SCRATCH
import json, os, sys, csv
from pathlib import Path
from datetime import datetime

TB = (SCRATCH / "tb1/results")
OUT = (DATA / "indep_tbench1x")
OUT.mkdir(parents=True, exist_ok=True)


def secs(a, b):
    try:
        f = "%Y-%m-%dT%H:%M:%S.%f" if "." in a else "%Y-%m-%dT%H:%M:%S"
        return (datetime.strptime(b.replace("Z", ""), f) - datetime.strptime(a.replace("Z", ""), f)).total_seconds()
    except Exception:
        return None


rows = []
for suite in sorted(TB.iterdir()):
    for cfg in sorted(p for p in suite.iterdir() if p.is_dir()):
        parts = cfg.name.split("_", 1)
        scaffold, model = (parts[1].split("_", 1) + ["?"])[:2] if len(parts) > 1 else ("?", "?")
        for rj in sorted(cfg.rglob("results.json")):
            try:
                d = json.load(open(rj))
            except Exception:
                continue
            leaf = rj.parent
            tname = d.get("trial_name") or leaf.name
            trial = tname.rsplit(".", 1)[-1] if "-of-" in tname else "1"
            cast = leaf / "sessions/agent.cast"
            rows.append({
                "config": cfg.name, "suite": suite.name, "scaffold": scaffold, "model": model,
                "task": d.get("task_id") or leaf.parent.name, "trial": trial,
                "resolved": bool(d.get("is_resolved")), "failure_mode": d.get("failure_mode"),
                "in_tok": d.get("total_input_tokens"), "out_tok": d.get("total_output_tokens"),
                "agent_sec": secs(d.get("agent_started_at", "") or "", d.get("agent_ended_at", "") or ""),
                "test_sec": secs(d.get("test_started_at", "") or "", d.get("test_ended_at", "") or ""),
                "cast": str(cast) if cast.is_file() and cast.stat().st_size > 2000 else None,
                "commands": str(leaf / "commands.txt") if (leaf / "commands.txt").is_file() else None,
            })

with open(OUT / "cells.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

import collections
print(f"{len(rows)} agent-trial-task cells")
by = collections.defaultdict(lambda: [0, 0, 0])
for r in rows:
    b = by[r["config"]]
    b[0] += 1; b[1] += r["resolved"]; b[2] += r["cast"] is not None
print(f"{'configuration':<46}{'cells':>7}{'resolved':>10}{'with cast':>11}")
for k in sorted(by):
    n, s, c = by[k]
    print(f"{k:<46}{n:>7}{s / n:>10.3f}{c:>11}")
tasks = sorted({r["task"] for r in rows})
print(f"\n{len(tasks)} distinct tasks; cells with a usable cast: {sum(r['cast'] is not None for r in rows)}")
print(f"wrote {OUT/'cells.jsonl'}")
