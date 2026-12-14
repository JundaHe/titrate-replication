"""Fetch and build per-trial Terminal-Bench leaderboards newer than 2.0 (2.1, 3.0, 4.0, 4.1).

Source. Since mid-2026 the tbench.ai leaderboard is served from Harbor Hub (hub.harborframework.com), which is backed by a
public Supabase project. Every official leaderboard row is linked to its individual trials through the table
`leaderboard_row_trial`, and each trial row carries its reward, exception type, timestamps and storage paths. Per-trial
`result.json` (token counts and USD cost) and full trajectories are served without login by the Hub web API.
The publishable key below is the one embedded in the public tbench.ai JavaScript bundle; it grants read access to public
rows only.

  leaderboard-read (edge function)        official rows + summary metrics per version
  /rest/v1/leaderboard_row_trial?trial()  one record per trial: row_id, task, reward, exception, times, and the
                                          embedded trial_model rows (tokens and USD cost per model called)
  /rest/v1/job                            job config (agent, model, reasoning effort, retry policy)
  hub /api/trials/<id>/files/result.json  full per-trial result (optional; slow, 1-40 s per request; the same
                                          token/cost numbers are already in trial_model)
  hub /api/trials/<id>/files              per-trial file listing with sizes (used to size the trajectories)
  tbench.ai /api/waffle?version=          the site's own per-trial table (kept as a cross-check)

Terminal-Bench 2.0 is NOT covered: its Hub leaderboard (142 rows) was imported from the old tbench.ai site and has zero
linked trials. Our 2.0 matrix (data/indep_tbench2) comes from agent_psychometrics, see build_tbench2.py.

Usage
  python build_tbench_new.py fetch           # leaderboards, trials(+usage), jobs, waffle  (~30 MB)
  python build_tbench_new.py results         # optional: per-trial result.json (~20k slow requests)
  python build_tbench_new.py sizes [--n 300] # sample file listings to estimate trajectory volume
  python build_tbench_new.py traj [--versions 4.0]  # optional: download trajectory.json for every trial
  python build_tbench_new.py build           # write data/indep_tbench{2_1,3,4,4_1}/

Build outputs per version (same layout as data/indep_tbench2):
  successes.npy, trials.npy   int (agents x tasks); success = reward > 0 (the Hub accuracy rule); every trial counts,
                              including errored/timed-out ones, exactly as in the leaderboard's n_trials
  errors.npy                  int (agents x tasks) number of trials with a recorded exception (subset of trials.npy)
  attempts.npy                int8 (agents x tasks x max_attempts): 1 pass, 0 fail, -1 missing; attempts ordered by start time
  matrix.csv, matrix_bin.csv, matrix_single.csv   as for tbench2
  trials_long.csv             one line per trial: agent, task, attempt, reward, pass, exception, tokens, cost, durations
  metadata.json               instance ids, per-agent metadata, provenance
"""
from budgetcert.paths import DATA, REPO_LEGACY_ROOT
import argparse, csv, json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

ROOT = REPO_LEGACY_ROOT
RAW = DATA / "raw_tbench_new"
SB = "https://ofhuhcpkvzjlejydnvyd.supabase.co"
KEY = os.environ.get("TBENCH_SUPABASE_KEY", "")  # the public (publishable) key of the Terminal-Bench leaderboard site
HDR = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}
HUB = "https://hub.harborframework.com"

VERSIONS = {
    # version: (hub package, leaderboard name, leaderboard id, output split name)
    "4.1": ("terminal-bench/terminal-bench", "4-1-0", "947c0b13-1d0f-43e0-bd7b-7e5d8c16187a", "indep_tbench4_1"),
    "4.0": ("terminal-bench/terminal-bench", "4-0-0", "9f966760-00f1-424e-90f5-c964fb6f6091", "indep_tbench4"),
    "3.0": ("terminal-bench/terminal-bench", "3-0-0", "694bb3b0-c5d5-4899-93de-4c392b814d7e", "indep_tbench3"),
    "2.1": ("terminal-bench/terminal-bench-2-1", "main", "60330f75-0dd8-47ea-bd1d-e2ea28945731", "indep_tbench2_1"),
}
TRIAL_COLS = ("id,job_id,agent_id,trial_name,task_name,task_content_hash,rewards,exception_type,status,started_at,"
              "finished_at,agent_execution_started_at,agent_execution_finished_at,archive_path,trajectory_path,"
              "created_at,copied_from,config->agent,trial_model(model_id,n_input_tokens,n_cache_tokens,n_output_tokens,cost_usd)")

S = requests.Session()
S.headers["Accept-Encoding"] = "gzip, deflate"  # the local brotlicffi/urllib3 pair fails on br-encoded responses


def get(url, params=None, headers=None, tries=5, soft=False, **kw):
    """GET with retries. soft=True returns the last response (or None) instead of raising."""
    last = None
    for k in range(tries):
        try:
            r = S.get(url, params=params, headers=headers, timeout=60, **kw)
            last = r
            if r.status_code in (200, 404):
                return r
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    if soft:
        return last
    raise RuntimeError(f"GET failed after {tries} tries: {url}")


def vdir(v):
    d = RAW / v
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------------------------------------- fetch
def fetch(versions):
    for v in versions:
        pkg, name, lid, _ = VERSIONS[v]
        d = vdir(v)
        r = S.post(f"{SB}/functions/v1/leaderboard-read", json={"package": pkg, "name": name}, timeout=60)
        r.raise_for_status()
        lb = r.json()
        json.dump(lb, open(d / "leaderboard.json", "w"), indent=1)
        print(f"[{v}] leaderboard {lb['leaderboard']['title']}: {len(lb['rows'])} rows")

        recs, off, page = [], 0, 1000
        while True:
            q = {"select": f"row_id,trial_id,trial({TRIAL_COLS})", "leaderboard_id": f"eq.{lid}",
                 "order": "trial_id", "limit": str(page), "offset": str(off)}
            chunk = get(f"{SB}/rest/v1/leaderboard_row_trial", params=q, headers=HDR).json()
            recs += chunk
            off += page
            if len(chunk) < page:
                break
        with open(d / "trials.jsonl", "w") as f:
            for x in recs:
                f.write(json.dumps(x) + "\n")
        jobs = sorted({x["trial"]["job_id"] for x in recs})
        jrows = []
        for k in range(0, len(jobs), 50):
            ids = ",".join(jobs[k:k + 50])
            jrows += get(f"{SB}/rest/v1/job", params={"select": "*", "id": f"in.({ids})"}, headers=HDR).json()
        json.dump(jrows, open(d / "jobs.json", "w"), indent=1)
        w = get(f"https://www.tbench.ai/api/waffle", params={"version": v}).json()
        json.dump(w, open(d / "waffle.json", "w"))
        print(f"[{v}] {len(recs)} trials, {len(jrows)}/{len(jobs)} jobs, waffle {w.get('trial_count')} trials")


def load_trials(v):
    return [json.loads(l) for l in open(RAW / v / "trials.jsonl")]


# ------------------------------------------------------------------------------------------------ per-trial results
def results(versions, workers=8):
    for v in versions:
        d = vdir(v)
        out = d / "results.jsonl"
        done = set()
        if out.exists():
            for l in open(out):
                try:
                    j = json.loads(l)
                    if j.get("_status") == 200:  # failed fetches are retried on the next run
                        done.add(j["_trial_id"])
                except Exception:
                    pass
        todo = [x["trial"] for x in load_trials(v) if x["trial_id"] not in done]
        print(f"[{v}] result.json: {len(done)} cached, {len(todo)} to fetch")

        def one(t):
            r = get(f"{HUB}/api/trials/{t['id']}/files/result.json", params={"jobId": t["job_id"]}, tries=3, soft=True)
            if r is None or r.status_code != 200:
                return {"_trial_id": t["id"], "_status": None if r is None else r.status_code}
            try:
                j = r.json()
            except ValueError:
                return {"_trial_id": t["id"], "_status": "bad-json"}
            j["_trial_id"] = t["id"]
            j["_status"] = 200
            return j

        n = 0
        with open(out, "a") as f, ThreadPoolExecutor(workers) as ex:
            for j in ex.map(one, todo):
                f.write(json.dumps(j) + "\n")
                n += 1
                if n % 1000 == 0:
                    f.flush()
                    print(f"  [{v}] {n}/{len(todo)}", flush=True)


# ---------------------------------------------------------------------------------------------- trajectory volume
def sizes(versions, n=300, workers=8):
    rng = random.Random(0)
    for v in versions:
        tr = [x["trial"] for x in load_trials(v)]
        by_row = {}
        for x in load_trials(v):
            by_row.setdefault(x["row_id"], []).append(x["trial"])
        per = max(1, n // len(by_row))
        samp = [t for ts in by_row.values() for t in rng.sample(ts, min(per, len(ts)))]

        def one(t):
            r = get(f"{HUB}/api/trials/{t['id']}/files", params={"jobId": t["job_id"]})
            return r.json().get("files", []) if r.status_code == 200 else None

        with ThreadPoolExecutor(workers) as ex:
            lists = list(ex.map(one, samp))
        ok = [l for l in lists if l is not None]
        tot = np.array([sum(f["size"] for f in l if not f["is_dir"]) for l in ok])
        trj = np.array([sum(f["size"] for f in l if f["path"].endswith("trajectory.json")) for l in ok])
        res = {"version": v, "n_sampled": len(samp), "n_ok": len(ok), "n_trials": len(tr),
               "mean_all_files_bytes": float(tot.mean()), "mean_trajectory_json_bytes": float(trj.mean()),
               "est_total_all_files_GB": float(tot.mean() * len(tr) / 1e9),
               "est_total_trajectory_json_GB": float(trj.mean() * len(tr) / 1e9)}
        json.dump(res, open(vdir(v) / "trajectory_size_estimate.json", "w"), indent=1)
        print(json.dumps(res))


def traj(versions, workers=8):
    for v in versions:
        d = vdir(v) / "trajectories"
        d.mkdir(exist_ok=True)
        todo = [x["trial"] for x in load_trials(v) if x["trial"].get("trajectory_path")
                and not (d / f"{x['trial_id']}.json").exists()]
        print(f"[{v}] trajectories to fetch: {len(todo)}")

        def one(t):
            r = get(f"{HUB}/api/trials/{t['id']}/trajectory",
                    params={"jobId": t["job_id"], "trajectory_path": t["trajectory_path"]})
            if r.status_code == 200:
                (d / f"{t['id']}.json").write_bytes(r.content)
                return len(r.content)
            return 0

        with ThreadPoolExecutor(workers) as ex:
            tot = sum(ex.map(one, todo))
        print(f"[{v}] wrote {tot / 1e9:.2f} GB")


# ----------------------------------------------------------------------------------------------------------- build
def _secs(a, b):
    from datetime import datetime
    if not a or not b:
        return None
    f = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
    return (f(b) - f(a)).total_seconds()


def disqualifications(v, lb, cells):
    """{row_id: {task: n}} trials the maintainers disqualified for reward hacking.

    Only Terminal-Bench 2.1 uses this. The leaderboard counts a disqualified trial as reward 0, but the Hub trial rows
    keep the verifier reward. The submission JSONs in github.com/harbor-framework/terminal-bench-2-1
    (leaderboard/submissions/) list them by the id of an intermediate clone job that is not public, so they cannot be
    matched to a specific linked trial; they do name the task (the `judge_trial` field is the task URL), so the
    correction is exact at the cell level. A row is matched to its submission by the reward-hack PR-comment URL.
    """
    sd = RAW / v / "submissions"
    out = {}
    if not sd.exists():
        return out
    subs = [json.load(open(f)) for f in sorted(sd.glob("*.json"))]
    for r in lb["rows"]:
        u = (r["metrics"].get("display_reward_hacks") or {}).get("url")
        pr = (r["metadata"].get("pr_url") or {}).get("url")
        ms = [s for s in subs if (u and (s["metrics"].get("display_reward_hacks") or {}).get("url") == u)
              or (pr and (s["metadata"].get("pr_url") or {}).get("url") == pr)]
        for s in ms:
            for dq in s.get("disqualified_trials") or []:
                t = dq["judge_trial"].rstrip("/").split("/")[-1]
                out.setdefault(r["id"], {}).setdefault(t, 0)
                out[r["id"]][t] += 1
    return out


def build(versions, min_frac=0.97):
    rng = np.random.default_rng(2026)
    for v in versions:
        pkg, name, lid, split = VERSIONS[v]
        d = RAW / v
        lb = json.load(open(d / "leaderboard.json"))
        recs = load_trials(v)
        jobs = {j["id"]: j for j in json.load(open(d / "jobs.json"))}
        res = {}
        if (d / "results.jsonl").exists():
            for l in open(d / "results.jsonl"):
                try:
                    j = json.loads(l)
                except ValueError:
                    continue  # a line being written by a concurrent `results` run
                if j.get("_status") == 200:
                    res[j["_trial_id"]] = j
        rows = {r["id"]: r for r in lb["rows"]}
        rows_sorted = sorted(lb["rows"], key=lambda r: r["rank"])

        strip = lambda t: t.split("/", 1)[1] if "/" in t else t
        tasks = sorted({strip(x["trial"]["task_name"]) for x in recs})
        T = {t: j for j, t in enumerate(tasks)}
        N = len(tasks)

        cells = {}
        for x in recs:
            t = x["trial"]
            cells.setdefault((x["row_id"], strip(t["task_name"])), []).append(t)
        disq = disqualifications(v, lb, cells)

        # coverage filter
        kept, dropped = [], []
        for r in rows_sorted:
            cov = sum(1 for t in tasks if cells.get((r["id"], t)))
            (kept if cov >= min_frac * N else dropped).append((r, cov))
        K = [r for r, _ in kept]
        A = len(K)
        maxrep = max((len(c) for c in cells.values()), default=0)

        Sraw = np.zeros((A, N), int)   # verifier reward > 0
        Dq = np.zeros((A, N), int)     # of which disqualified for reward hacking (TB2.1 only)
        Nx = np.zeros((A, N), int)
        Ex = np.zeros((A, N), int)
        Att = -np.ones((A, N, maxrep), np.int8)
        long_rows = []
        agents = []
        for i, r in enumerate(K):
            md = r["metadata"]
            label = f"{md['agent_display']['label']} + {md['model_display']['label']}"
            eff = md.get("reasoning_effort")
            uid = f"{md['agent_display']['label']}__{md['model_display']['label']}__{eff}".lower().replace(" ", "-")
            first_job = None
            tok_in = tok_out = cost = 0.0
            n_res = 0
            for t in tasks:
                ts = sorted(cells.get((r["id"], t), []), key=lambda z: z["started_at"] or "")
                nd = disq.get(r["id"], {}).get(t, 0)
                Dq[i, T[t]] = nd
                for a, tr in enumerate(ts):
                    rew = (tr.get("rewards") or {}).get("reward")
                    ok = int(rew is not None and rew > 0)
                    Sraw[i, T[t]] += ok
                    Nx[i, T[t]] += 1
                    Ex[i, T[t]] += int(tr.get("exception_type") is not None)
                    Att[i, T[t], a] = ok
                    first_job = first_job or tr["job_id"]
                    tm = tr.get("trial_model") or []   # per-trial usage rows (one per model the agent called)
                    if tm:
                        ar = {k: sum((z.get(k) or 0) for z in tm) for k in
                              ("n_input_tokens", "n_cache_tokens", "n_output_tokens", "cost_usd")}
                    else:                               # fall back to result.json if it was downloaded
                        ar = (res.get(tr["id"], {}).get("agent_result") or {})
                    if ar:
                        n_res += 1
                        tok_in += ar.get("n_input_tokens") or 0
                        tok_out += ar.get("n_output_tokens") or 0
                        cost += ar.get("cost_usd") or 0
                    long_rows.append({
                        "agent": uid, "task": t, "attempt": a, "reward": rew, "pass": ok,
                        "cell_n_disqualified": nd,
                        "exception_type": tr.get("exception_type"), "status": tr.get("status"),
                        "n_input_tokens": ar.get("n_input_tokens"), "n_cache_tokens": ar.get("n_cache_tokens"),
                        "n_output_tokens": ar.get("n_output_tokens"), "cost_usd": ar.get("cost_usd"),
                        "trial_sec": _secs(tr.get("started_at"), tr.get("finished_at")),
                        "agent_sec": _secs(tr.get("agent_execution_started_at"), tr.get("agent_execution_finished_at")),
                        "started_at": tr.get("started_at"), "trial_id": tr["id"], "job_id": tr["job_id"],
                        "row_id": r["id"], "task_content_hash": tr.get("task_content_hash")})
                assert nd <= Sraw[i, T[t]], (label, t, nd, Sraw[i, T[t]])
            cfg_agent = next((x["trial"].get("agent") for x in recs if x["row_id"] == r["id"]), {}) or {}
            job = jobs.get(first_job, {})
            m = r["metrics"]
            agents.append({
                "folder": uid, "name": label + (f" ({eff})" if eff else ""), "row_id": r["id"], "rank": r["rank"],
                "date": (md.get("date") or "").replace("-", ""), "family": md["agent_display"]["label"].lower().replace(" ", "-"),
                "agent_tag": md["agent_display"]["label"], "model": md["model_display"]["label"],
                "reasoning_effort": eff, "model_org": md.get("model_org", {}).get("label"),
                "agent_org": md.get("agent_org", {}).get("label"), "harbor_agent": cfg_agent.get("name"),
                "harbor_model": cfg_agent.get("model_name"), "agent_kwargs": cfg_agent.get("kwargs"),
                "job_ids": sorted({tr["job_id"] for t in tasks for tr in cells.get((r["id"], t), [])}),
                "job_name": job.get("job_name"), "source": f"harbor-hub/{pkg}/{name}",
                "reported_accuracy": m.get("accuracy"), "reported_successes": m.get("successes"),
                "reported_n_trials": m.get("n_trials"), "reported_reward_hacks_pct": m.get("reward_hacks"),
                "reported_total_cost_usd": m.get("total_cost_usd"), "reported_total_tokens": m.get("total_tokens"),
                "n_linked_trials": int(Nx[i].sum()), "n_disqualified": int(Dq[i].sum()),
                "rate": float(((Sraw[i] - Dq[i]) / np.maximum(Nx[i], 1)).mean()),
                "n_trials_with_usage": n_res, "sum_input_tokens": tok_in, "sum_output_tokens": tok_out,
                "sum_cost_usd": cost})

        Sx = Sraw - Dq
        out = DATA / split
        out.mkdir(parents=True, exist_ok=True)
        Nn = np.where(Nx == 0, 1, Nx)
        P = Sx / Nn
        np.save(out / "successes.npy", Sx)
        np.save(out / "successes_raw.npy", Sraw)
        np.save(out / "disqualified.npy", Dq)
        np.save(out / "trials.npy", Nn)
        np.save(out / "errors.npy", Ex)
        np.save(out / "attempts.npy", Att)
        np.savetxt(out / "matrix.csv", P, delimiter=",", fmt="%.6f")
        np.savetxt(out / "matrix_bin.csv", (P >= 0.5).astype(int), delimiter=",", fmt="%d")
        single = np.array([[rng.permutation(np.r_[np.ones(Sx[i, j]), np.zeros(Nn[i, j] - Sx[i, j])])[0]
                            for j in range(N)] for i in range(A)])
        np.savetxt(out / "matrix_single.csv", single.astype(int), delimiter=",", fmt="%d")
        with open(out / "trials_long.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(long_rows[0].keys()))
            w.writeheader()
            w.writerows(long_rows)

        mixed = ((Sx > 0) & (Sx < Nx)).mean()
        mixed_raw = ((Sraw > 0) & (Sraw < Nx)).mean()
        json.dump({
            "split": split, "benchmark": lb["leaderboard"]["title"], "encoder": "none", "embed_dim": 384,
            "n_agents": A, "n_items": N, "instance_ids": tasks, "agents": agents, "n_summary_cells": 0,
            "dropped_rows": [{"row_id": r["id"], "name": f"{r['metadata']['agent_display']['label']} + "
                              f"{r['metadata']['model_display']['label']}", "tasks_covered": c} for r, c in dropped],
            "provenance": {"leaderboard": f"{HUB}/datasets/{pkg}", "leaderboard_name": name,
                           "trials_table": f"{SB}/rest/v1/leaderboard_row_trial?leaderboard_id=eq.{lid}",
                           "raw_dir": "data/" + str(d.relative_to(DATA)), "built_at": time.strftime("%Y-%m-%d %H:%M"),
                           "script": "build_tbench_new.py"},
            "note": "success = reward > 0 (Harbor Hub accuracy rule), minus trials the maintainers disqualified for "
                    "reward hacking (TB2.1 only; successes_raw.npy is the verifier outcome, disqualified.npy the "
                    "per-cell count; the disqualified attempt within a cell is not identifiable, so attempts.npy and "
                    "trials_long.csv 'pass' stay raw). trials.npy counts every linked trial, errored and timed-out "
                    "ones included, as the leaderboard n_trials does; errors.npy counts trials with an exception. "
                    "attempts.npy is agents x tasks x attempts (1 pass, 0 fail, -1 missing), ordered by trial start "
                    "time. matrix_single.csv is one attempt per cell (seed 2026)."},
            open(out / "metadata.json", "w"), indent=1)

        # sanity: our counts must reproduce the leaderboard's accuracy (successes / n_trials, 2-decimal rounding)
        bad = []
        for i, a in enumerate(agents):
            den = a["reported_n_trials"] or int(Nx[i].sum())
            acc = 100 * Sx[i].sum() / den
            if abs(acc - a["reported_accuracy"]) > 0.006 or (a["reported_successes"] is not None
                                                             and int(Sx[i].sum()) != a["reported_successes"]):
                bad.append((a["name"], round(acc, 3), a["reported_accuracy"]))
        short = [(a["name"], a["n_linked_trials"], a["reported_n_trials"]) for a in agents
                 if a["reported_n_trials"] and a["reported_n_trials"] != a["n_linked_trials"]]
        print(f"[{v}] {split}: {A} agents x {N} tasks, attempts/cell min {Nx.min()} max {Nx.max()}, "
              f"mixed cells {mixed:.3f} (raw {mixed_raw:.3f}), mean pass {P.mean():.3f}, errored trials "
              f"{Ex.sum()}/{Nx.sum()}, disqualified {Dq.sum()}, dropped {len(dropped)}, "
              f"usage coverage {sum(1 for x in recs if x['trial'].get('trial_model'))}/{len(recs)}")
        print(f"[{v}] accuracy mismatches vs leaderboard: {bad if bad else 'none'}; "
              f"rows whose reported n_trials != linked trials: {short if short else 'none'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "results", "sizes", "traj", "build"])
    ap.add_argument("--versions", nargs="+", default=list(VERSIONS))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"fetch": lambda: fetch(a.versions), "results": lambda: results(a.versions, a.workers),
     "sizes": lambda: sizes(a.versions, a.n, a.workers), "traj": lambda: traj(a.versions, a.workers),
     "build": lambda: build(a.versions)}[a.cmd]()
