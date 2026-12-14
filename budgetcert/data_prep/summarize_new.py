"""Summarize mini-swe-agent trajectories for Verified-New test agents on the calibration items, with local vLLM Qwen (paper prompt)."""
from budgetcert.paths import DATA, TRAJS, REPO_LEGACY_ROOT
import argparse, json, os, sys, time, concurrent.futures as cf, urllib.request
from pathlib import Path
ROOT = REPO_LEGACY_ROOT; sys.path.insert(0, str(ROOT)); from traj.summarize import build_user_prompt, quadruples_to_text, PROMPT_DIR, FIELD_LIMIT
from budgetcert.data_prep.parse_mini_traj import traj_to_record
p = argparse.ArgumentParser()
p.add_argument("--frozen", default=str(DATA / "frozen_calib/verified_new_strata_k7_width_prop_add.json"))
p.add_argument("--all-items", action="store_true", help="summarize all 500 items instead of the calibration union")
p.add_argument("--agents", nargs="*", default=None); p.add_argument("--limit-agents", type=int, default=None)
p.add_argument("--port", type=int, default=8112); p.add_argument("--model", default="Qwen/Qwen3.5-27B"); p.add_argument("--conc", type=int, default=48)
p.add_argument("--out-root", default=str(DATA.parent / "traj_summaries/verified_new")); p.add_argument("--dry-run", action="store_true")
a = p.parse_args()
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
from datasets import load_dataset
ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test"); task = {r["instance_id"]: (r["problem_statement"], r["patch"]) for r in ds}
meta = json.load(open(DATA / "swe_verified_new/metadata.json")); items = meta["instance_ids"]
if a.all_items: sel = list(range(len(items)))
else:
    fz = json.load(open(a.frozen)); sel = sorted({int(i) for lst in fz["folds"]["0"].values() for i in lst})
sel_ids = [items[i] for i in sel]; print(f"{len(sel_ids)} items to summarize per agent", flush=True)
system = (PROMPT_DIR/"summary_system.txt").read_text(encoding="utf-8")
traj_root = TRAJS
agents = a.agents or sorted(d.name for d in traj_root.iterdir() if d.is_dir() and any(d.iterdir()))
if a.limit_agents: agents = agents[:a.limit_agents]
jobs = []
for ag in agents:
    for iid in sel_ids:
        src = traj_root/ag/f"{iid}.traj.json"; dst = Path(a.out_root)/ag/f"{iid}_summary.json"
        if dst.is_file(): continue
        jobs.append((ag, iid, src, dst))
print(f"{len(agents)} agents, {len(jobs)} pending summaries", flush=True)
def call_llm(sys_p, user_p):
    body = json.dumps({"model": a.model, "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}], "max_tokens": 900, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    for attempt in range(4):
        try:
            r = urllib.request.Request(f"http://localhost:{a.port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(r, timeout=1800)); return d["choices"][0]["message"]["content"].strip(), d["usage"]
        except Exception as e:
            if attempt == 3: raise
            time.sleep(5 * (attempt + 1))
def work(job):
    ag, iid, src, dst = job
    if not src.is_file():
        rec = {"instance_id": iid, "n_steps": 0, "traj_quality": "no_traj", "summary": ""}
    else:
        tg, gt = task[iid]; rec_full = traj_to_record(src, tg, gt); quads = rec_full["quadruples"]
        blob = quadruples_to_text(quads, field_limit=FIELD_LIMIT)
        user = build_user_prompt(task_goal=tg, steps_blob=blob, ground_truth=gt, prediction=rec_full["prediction"], n_steps=len(quads))
        if a.dry_run: print(user[:3000]); print("...", len(user), "chars"); return None
        summ, usage = call_llm(system, user)
        rec = {"instance_id": iid, "n_steps": len(quads), "traj_quality": rec_full["traj_quality"], "exit_status": rec_full["exit_status"], "summary": summ, "model": a.model, "usage": usage}
    dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8"); return dst
if a.dry_run: work(jobs[0]); sys.exit()
t0 = time.time(); done = 0
with cf.ThreadPoolExecutor(a.conc) as ex:
    for r in ex.map(work, jobs):
        done += 1
        if done % 50 == 0 or done == len(jobs): print(f"{done}/{len(jobs)} done, {(time.time()-t0)/60:.1f} min, {done/((time.time()-t0)/60):.1f}/min", flush=True)
print("DONE", flush=True)
