"""do the stopping rule's dollar savings generalise beyond 35 SWE-bench Verified submissions and one
cost structure?

Part A (real costs).  For every bank whose agents have a recorded per-run cost, the per-agent stopping rule is replayed
exactly as certificate/stop_dollars.py does it: per split, the split's own 2PL fit with the lambda the stopping rule
recorded, maximum information at the posterior mean, the first k_stop selected tasks priced at the agent's own recorded
cost, compared with that agent's cost of the whole bank.  Sources (inventory in summary.md):
  indep_verified  cost_usd.npy (info.model_stats.instance_cost), 35 mini-SWE-agent submissions         [USD]
  indep_lite      SWE-agent + Claude 3.5 Sonnet, info.model_stats.instance_cost, 289/300 tasks          [USD]
  tb2             agent/trajectory.json final_metrics, 11 in-bank submissions, 5 scaffolds              [tokens]
                  of which 3 also record total_cost_usd                                                 [USD]
  indep_tbench2_1 / 3 / 4  trials_long.csv cost_usd of every run, 22 / 12 / 18 agents, 6 scaffolds each  [USD]
                  (stopping rule run by rebuttal/stop_newtb.py, same protocol)
  indep_verified  OpenHands, 7 submissions: no cost or token field; a context-volume proxy is rebuilt from the
                  message text (characters re-sent per call, no prompt caching)                          [proxy]
Part B (stylised cost structures) on the five main banks, every test agent of every split:
  uniform, difficulty-linear, difficulty-lognormal (corr 0.52), failure premium 1.38 / 1.91, iid lognormal per run,
  lognormal per task, and a composite (difficulty-lognormal x failure premium).  Lognormal sigma is matched to the
  Verified cost distribution (median 0.224, mean 0.366 -> sigma = sqrt(2 ln(mean/median)) = 0.991).
Shares are ratio-of-sums over agent-split pairs (as stop_dollars.py); 95% percentile bootstrap CIs over agent-split pairs
and, more conservatively, over agents (clusters).
Usage: python -m budgetcert.rebuttal.cost_general   ->  results/rebuttal/cost_general/{summary.json, summary.md}
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from budgetcert.paths import RESULTS, DATA, TRAJS
from budgetcert.certificate.cert_eval import load
from budgetcert.core.splits import get_split
from budgetcert.core.method_v10 import fit_2pl_lam
from budgetcert.certificate.stop_dollars import order
from budgetcert.rebuttal.stop_newtb import load as load_newtb

OUT = RESULTS / "rebuttal" / "cost_general"
CACHE = OUT / "cache"
EPS = ("0.04", "0.03", "0.02")
MAIN = ("indep_verified", "indep_lite", "hal:corebench_hard", "hal:taubench_airline", "tb2")
NEWTB = ("indep_tbench2_1", "indep_tbench3", "indep_tbench4")
NEWTB_INNER = {"indep_tbench3": "_inner5"}
SIGMA = float(np.sqrt(2 * np.log(0.366 / 0.224)))          # 0.991
RHO_TARGET = 0.521
NSEED = 10
NBOOT = 2000
ND = TRAJS.parent                                          # newdata/
TB2_BASE = DATA / "tb2_trajs/submissions/terminal-bench/2.0"
TB2_MAP = {"vix__claude-opus-4-7": "vix_claude_opus_4_7", "JJAgent__Multiple": "jjagent_multiple",
           "Simple-Codex__GPT-5.3-Codex": "simple_codex_gpt_5_3_codex",
           "Terminus-KIRA__Gemini-3.1-Pro-Preview": "terminus_kira_gemini_3_1_pro",
           "Terminus2__GPT-5.3-Codex": "terminus_2_gpt_5_3_codex", "Terminus2__Claude-Opus-4.6": "terminus_2_claude_opus_4_6",
           "Terminus2__GLM-5": "terminus_2_glm_5", "Terminus2__Kimi-k2.5": "terminus_2_kimi_k2_5",
           "Terminus2__Minimax-m2.5": "terminus_2_minimax_m2_5", "Terminus2__DeepSeek-V3.2": "terminus_2_deepseek_v3_2",
           "Terminus2__GLM-4.7": "terminus_2_glm_4_7", "terminus-2__AfterQuery-GPT-OSS-20B": "terminus_2_afterquery_gpt_oss_20b"}
# not in the 127-agent TB 2.0 bank: Terminus-KIRA__Claude-Opus-4.6, Deep-Agents__GPT-5.2-Codex, Wecode__GPT-5.5, WozCode__Claude-Opus-4.6


def fname(tag):
    return tag.replace(":", "")


# ----------------------------------------------------------------------------------------------- replay sequences
def load_bank(tag):
    return load_newtb(tag) if tag in NEWTB else load(tag)


def stop_rows(tag):
    if tag in NEWTB:
        p = OUT / f"stop_cond{NEWTB_INNER.get(tag, '')}_agents" / f"{tag}.json"
    else:
        p = RESULTS / "stop_cond_agents" / f"{fname(tag)}.json"
    return json.loads(p.read_text())


def sequences(tag):
    """per agent-split pair: k_stop at each eps and the first max_k selected tasks (same fit as the stopping rule)."""
    cp = CACHE / f"seq_{fname(tag)}.json"
    if cp.exists():
        return json.loads(cp.read_text())
    Y, full = load_bank(tag); n, N = Y.shape
    recs = []
    for r in stop_rows(tag):
        trn, tst = get_split(tag, n, r["rep"])
        a, b, th = fit_2pl_lam(Y[trn], r["lam"]); mu, sd = float(th.mean()), float(th.std())
        ks = {e: {ag["agent"]: ag["k_stop"] for ag in r["eps"][e]["agents"]} for e in EPS}
        for i in tst:
            i = int(i); kk = {e: int(ks[e][i]) for e in EPS}
            seq = order(Y[i], a, b, mu, sd, max(kk.values()))
            recs.append(dict(rep=r["rep"], agent=i, k=kk, seq=[int(j) for j in seq]))
    out = dict(tag=tag, n=int(n), N=int(N), recs=recs)
    CACHE.mkdir(parents=True, exist_ok=True); cp.write_text(json.dumps(out))
    return out


# ----------------------------------------------------------------------------------------------- real cost matrices
def cost_verified_mini():
    C = np.load(DATA / "indep_verified/cost_usd.npy")
    fam = {i: "mini-SWE-agent" for i in np.where(np.isfinite(C).all(1))[0]}
    return C, fam, 0


def cost_lite_sweagent():
    m = json.loads((DATA / "indep_lite/metadata.json").read_text()); ids = m["instance_ids"]; ti = {t: j for j, t in enumerate(ids)}
    sub = "20240620_sweagent_claude3.5sonnet"; i = [a["folder"] for a in m["agents"]].index(sub)
    C = np.full((len(m["agents"]), len(ids)), np.nan)
    for f in glob.glob(str(ND / "trajs_other_lite" / sub / "trajs__*.traj")):
        t = os.path.basename(f)[len("trajs__"):-len(".traj")]
        if t not in ti:
            continue
        c = ((json.load(open(f)).get("info") or {}).get("model_stats") or {}).get("instance_cost")
        if c is not None:
            C[i, ti[t]] = float(c)
    miss = int(np.isnan(C[i]).sum()); C[i, np.isnan(C[i])] = np.nanmedian(C[i])   # impute the agent's median
    return C, {i: "SWE-agent"}, miss


def cost_tb2(kind):
    """kind = 'tokens' (prompt + completion) or 'usd' (total_cost_usd); mean over the trials of an (agent, task) cell."""
    m = json.loads((DATA / "indep_tbench2/metadata.json").read_text()); ids = m["instance_ids"]; ti = {t: j for j, t in enumerate(ids)}
    folders = [a["folder"] for a in m["agents"]]; fams = [a["family"] for a in m["agents"]]
    C = np.full((len(folders), len(ids)), np.nan); fam = {}; miss = 0
    for sub, fold in TB2_MAP.items():
        i = folders.index(fold); acc = {}
        for tdir in glob.glob(str(TB2_BASE / sub / "*" / "*")):
            f = os.path.join(tdir, "agent/trajectory.json")
            if not os.path.isfile(f):
                continue
            try:
                fm = json.load(open(f)).get("final_metrics") or {}
            except Exception:
                continue
            v = ((fm.get("total_prompt_tokens") or 0) + (fm.get("total_completion_tokens") or 0)) if kind == "tokens" else (fm.get("total_cost_usd") or 0)
            if v > 0:
                acc.setdefault(os.path.basename(tdir).rsplit("__", 1)[0], []).append(float(v))
        cov = sum(t in acc for t in ids)
        if cov < 0.9 * len(ids):
            continue
        for t, v in acc.items():
            if t in ti:
                C[i, ti[t]] = np.mean(v)
        miss += int(np.isnan(C[i]).sum()); C[i, np.isnan(C[i])] = np.nanmedian(C[i]); fam[i] = fams[i]
    return C, fam, miss


def cost_newtb(tag):
    m = json.loads((DATA / tag / "metadata.json").read_text()); ids = m["instance_ids"]
    ags = [a.get("folder") or a.get("name") for a in m["agents"]]; fams = [a["family"] for a in m["agents"]]
    tl = pd.read_csv(DATA / tag / "trials_long.csv")
    cost = tl.groupby(["agent", "task"]).cost_usd.mean().unstack().reindex(index=ags, columns=ids)
    C = cost.to_numpy(float); miss = int(np.isnan(C).sum())
    C = np.where(np.isnan(C), np.nanmedian(C), C)                                     # as cost_eval.load_ver
    return C, {i: fams[i] for i in range(len(ags))}, miss


def hal_family(name):
    n = name.lower().replace("-", " ").replace("_", " ")
    if "generalist" in n:
        return "HAL Generalist"
    if "claude code" in n:
        return "Claude Code"
    if "core" in n:
        return "CORE-Agent"
    if "toolcalling" in n or "tool calling" in n:
        return "TAU-bench ToolCalling"
    if "few" in n:
        return "TAU-bench FewShot"
    return name


def cost_hal_runlevel(tag):
    """HAL releases only a run-level total_cost; spread it uniformly over the run's tasks (assumption: cost share = task share)."""
    b = tag.split(":")[1]; m = json.loads((DATA / f"hal_matrices/{b}_meta.json").read_text()); N = len(m["tasks"])
    runs = {}
    for f in glob.glob(str(DATA / "hal" / "*.json")):
        d = json.load(open(f)); runs[d["config"].get("run_id")] = d; runs[os.path.basename(f)[:-5]] = d
    C = np.full((len(m["agents"]), N), np.nan); fam = {}
    for i, a in enumerate(m["agents"]):
        d = runs.get(a["run"])
        if d and d.get("total_cost"):
            C[i] = d["total_cost"] / max(len(set(d["successful_tasks"]) | set(d["failed_tasks"])), 1); fam[i] = hal_family(a["agent"])
    return C, fam, 0


def oh_proxy_one(path):
    def txt(c):
        return c if isinstance(c, str) else json.dumps(c)
    try:
        msgs = json.load(open(path))
    except Exception:
        return None
    if isinstance(msgs, dict):
        msgs = msgs.get("messages") or []
    ctx = 0; tot = 0
    for mm in msgs:
        L = len(txt(mm.get("content", "")))
        if mm.get("role") == "assistant":
            tot += ctx + L                                    # whole context re-sent as prompt + the completion
        ctx += L
    return tot / 4.0                                          # ~4 characters per token


def cost_openhands_proxy():
    cp = CACHE / "oh_proxy.json"
    m = json.loads((DATA / "indep_verified/metadata.json").read_text()); ids = m["instance_ids"]; ti = {t: j for j, t in enumerate(ids)}
    folders = [a["folder"] for a in m["agents"]]
    if cp.exists():
        raw = json.loads(cp.read_text())
    else:
        raw = {}
        for d in sorted(glob.glob(str(ND / "trajs_other" / "*"))):
            sub = os.path.basename(d)
            if sub not in folders:
                continue
            fs = sorted(glob.glob(os.path.join(d, "trajs__*.json")))
            with Pool(8) as P:
                vals = P.map(oh_proxy_one, fs)
            raw[sub] = {os.path.basename(f)[len("trajs__"):-len(".json")]: v for f, v in zip(fs, vals) if v}
        CACHE.mkdir(parents=True, exist_ok=True); cp.write_text(json.dumps(raw))
    C = np.full((len(folders), len(ids)), np.nan); fam = {}; miss = 0
    for sub, d in raw.items():
        i = folders.index(sub)
        for t, v in d.items():
            if t in ti:
                C[i, ti[t]] = v
        miss += int(np.isnan(C[i]).sum()); C[i, np.isnan(C[i])] = np.nanmedian(C[i]); fam[i] = "OpenHands"
    return C, fam, miss


# ----------------------------------------------------------------------------------------------- aggregation
def boot_ci(num, den, groups=None, seed=0):
    """95% percentile CI of sum(num)/sum(den); resample rows, or whole groups (agents) when groups is given."""
    rng = np.random.default_rng(seed); num = np.asarray(num, float); den = np.asarray(den, float)
    if groups is None:
        idx = rng.integers(0, len(num), (NBOOT, len(num)))
        v = num[idx].sum(1) / den[idx].sum(1)
    else:
        g = np.asarray(groups); ug = np.unique(g); gn = np.array([num[g == u].sum() for u in ug]); gd = np.array([den[g == u].sum() for u in ug])
        idx = rng.integers(0, len(ug), (NBOOT, len(ug)))
        v = gn[idx].sum(1) / gd[idx].sum(1)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def summarize(k, N, rule, full, agents):
    k = np.asarray(k, float); rule = np.asarray(rule, float); full = np.asarray(full, float)
    per = rule / full
    return dict(pairs=int(len(k)), agents=int(len(set(agents))), k_mean=float(k.mean()),
                task_share=float(k.sum() / (N * len(k))), task_share_ci=boot_ci(k, np.full(len(k), N)),
                cost_share=float(rule.sum() / full.sum()), cost_share_ci=boot_ci(rule, full),
                cost_share_ci_agent=boot_ci(rule, full, agents),
                cost_over_task=float((rule.sum() / full.sum()) / (k.sum() / (N * len(k)))),
                per_pair_share_mean=float(per.mean()), per_pair_share_p90=float(np.percentile(per, 90)),
                frac_pairs_full_bank=float((k >= N).mean()), frac_pairs_at_kmax=float((k >= min(N, 200)).mean()),
                rule_cost_mean=float(rule.mean()), full_cost_mean=float(full.mean()))


def by_ability(recs, N, rule, full, full_score):
    """split pairs by the tercile of the agent's true full-bank score (among the agents in recs)"""
    sc = np.array([full_score[r["agent"]] for r in recs]); ua = sorted(set(r["agent"] for r in recs))
    if len(ua) < 3:
        return None
    q = np.quantile([full_score[a] for a in ua], [1 / 3, 2 / 3]); lab = np.digitize(sc, q)
    out = {}
    for t, nm in enumerate(("low", "mid", "high")):
        sel = np.where(lab == t)[0]
        if len(sel):
            out[nm] = summarize([recs[j]["k"]["0.04"] for j in sel], N, [rule[j] for j in sel], [full[j] for j in sel],
                                [recs[j]["agent"] for j in sel])
    return out


def real_block(S, C, fam, miss, unit, full_score=None):
    N = S["N"]; recs = [r for r in S["recs"] if r["agent"] in fam]
    out = {"unit": unit, "n_agents_with_cost": len(fam), "n_scaffolds": len(set(fam.values())),
           "scaffolds": sorted(set(fam.values())), "imputed_cells": miss, "eps": {}}
    for e in EPS:
        k = [r["k"][e] for r in recs]; ag = [r["agent"] for r in recs]
        rule = [C[r["agent"], r["seq"][:r["k"][e]]].sum() for r in recs]; full = [C[r["agent"]].sum() for r in recs]
        blk = summarize(k, N, rule, full, ag) if recs else None
        if blk:
            fams = {}
            for f in sorted(set(fam.values())):
                sel = [j for j, r in enumerate(recs) if fam[r["agent"]] == f]
                if sel:
                    fams[f] = summarize([k[j] for j in sel], N, [rule[j] for j in sel], [full[j] for j in sel], [ag[j] for j in sel])
            blk["by_scaffold"] = fams
            if e == "0.04" and full_score is not None:
                blk["by_ability"] = by_ability(recs, N, rule, full, full_score)
        out["eps"][e] = blk
    return out


# ----------------------------------------------------------------------------------------------- stylised models
def normal_scores(x):
    return norm.ppf(rankdata(x) / (len(x) + 1))


def matched_lognormal(d, rng):
    """task price exp(sigma*(rho z + sqrt(1-rho^2) e)), rho chosen so Pearson corr(price, d) = RHO_TARGET."""
    z = normal_scores(d); e = rng.standard_normal(len(d))
    f = lambda rho: np.corrcoef(np.exp(SIGMA * (rho * z + np.sqrt(1 - rho ** 2) * e)), d)[0, 1]
    lo, hi = 0.0, 1.0
    if f(hi) < RHO_TARGET:
        rho = 1.0
    else:
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < RHO_TARGET else (lo, mid)
        rho = (lo + hi) / 2
    c = np.exp(SIGMA * (rho * z + np.sqrt(1 - rho ** 2) * e))
    return c, float(np.corrcoef(c, d)[0, 1])


def full_fit_P(tag, Y):
    """agent-specific pass probability from a 2PL fit on every agent of the bank (median lambda the stopping rule used)"""
    from budgetcert.core.method_v1 import P2
    lam = float(np.median([r["lam"] for r in stop_rows(tag)]))
    a, b, th = fit_2pl_lam(Y, lam)
    P = np.clip(P2(a[None, :], b[None, :], th[:, None]), 1e-6, 1 - 1e-6)
    return P, a[None, :] ** 2 * P * (1 - P)


def info_cost_link(tag, Y, C, agents):
    """mean cost of each agent's most informative quartile of tasks, relative to that agent's mean run cost"""
    _, I = full_fit_P(tag, Y); ag = np.array(sorted(agents))
    Cr = C[ag] / C[ag].mean(1, keepdims=True); Ia = I[ag]; q = np.quantile(Ia, 0.75, axis=1, keepdims=True)
    return dict(top_info_quartile_relcost=float(Cr[Ia >= q].mean()), rest_relcost=float(Cr[Ia < q].mean()),
                mean_within_agent_corr_cost_info=float(np.nanmean([np.corrcoef(Cr[k], Ia[k])[0, 1] for k in range(len(ag))])))


def premium(tag):
    return 1.91 if tag in ("tb2",) + NEWTB else 1.38


def stylised(tag, S, Y, agent_subset=None, full_score=None):
    N = S["N"]; d = 1 - Y.mean(0)                    # task difficulty: 1 - pass rate over all agents of the bank
    recs = [r for r in S["recs"] if agent_subset is None or r["agent"] in agent_subset]
    A = np.array([r["agent"] for r in recs])
    models = {}
    # deterministic prices: (agents x tasks) function
    det = {"uniform": lambda: np.ones_like(Y),
           "difficulty_linear": lambda: np.tile(d + 0.05, (Y.shape[0], 1)),
           "fail_x1.38": lambda: 1 + 0.38 * (1 - Y),
           "fail_x1.91": lambda: 1 + 0.91 * (1 - Y),
           "struggle_x2": lambda: 1 + 4 * full_fit_P(tag, Y)[0] * (1 - full_fit_P(tag, Y)[0])}
    for name, fn in det.items():
        C = fn(); models[name] = {e: ([C[r["agent"], r["seq"][:r["k"][e]]].sum() for r in recs], [C[r["agent"]].sum() for r in recs]) for e in EPS}
    # random prices: average the rule's and the bank's cost over NSEED draws per pair
    corr_got = []
    for name in ("difficulty_lognormal_r0.52", "lognormal_per_task", "lognormal_per_run", "composite"):
        acc = {e: [np.zeros(len(recs)), np.zeros(len(recs))] for e in EPS}
        for s in range(NSEED):
            rng = np.random.default_rng(1000 * s + 17)
            if name in ("difficulty_lognormal_r0.52", "composite"):
                c, got = matched_lognormal(d, rng); corr_got.append(got)
                C = np.tile(c, (Y.shape[0], 1))
                if name == "composite":
                    C = C * (1 + (premium(tag) - 1) * (1 - Y))
            elif name == "lognormal_per_task":
                C = np.tile(np.exp(SIGMA * rng.standard_normal(N)), (Y.shape[0], 1))
            else:
                C = np.exp(SIGMA * rng.standard_normal(Y.shape))
            for e in EPS:
                acc[e][0] += [C[r["agent"], r["seq"][:r["k"][e]]].sum() for r in recs]
                acc[e][1] += [C[r["agent"]].sum() for r in recs]
        models[name] = {e: (acc[e][0], acc[e][1]) for e in EPS}
    res = {"premium": premium(tag), "difficulty_price_corr_achieved": float(np.mean(corr_got)) if corr_got else None,
           "models": {}}
    for name, v in models.items():
        res["models"][name] = {e: summarize([r["k"][e] for r in recs], N, v[e][0], v[e][1], A) for e in EPS}
        if full_score is not None:
            res["models"][name]["by_ability_0.04"] = by_ability(recs, N, v["0.04"][0], v["0.04"][1], full_score)
    return res


def selection_profile(S, Y, agent_subset=None):
    """how hard are the tasks the rule runs, relative to the bank (explains cost share vs task share)"""
    d = 1 - Y.mean(0); recs = [r for r in S["recs"] if agent_subset is None or r["agent"] in agent_subset]
    sel = np.array([d[r["seq"][:r["k"]["0.04"]]].mean() for r in recs])
    return dict(bank_mean_difficulty=float(d.mean()), rule_tasks_mean_difficulty=float(sel.mean()))


# ----------------------------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tags = list(MAIN) + list(NEWTB)
    with Pool(min(8, len(tags))) as P:
        seqs = dict(zip(tags, P.map(sequences, tags)))
    summ = {"protocol": __doc__, "sigma_lognormal": SIGMA, "nseed": NSEED, "nboot": NBOOT, "real": {}, "stylised": {}, "profile": {}}

    # reproduce the paper's number first (stop_dollars.json)
    C, fam, miss = cost_verified_mini()
    Yv, fv = load("indep_verified")
    summ["real"]["indep_verified|mini-SWE-agent|USD"] = real_block(seqs["indep_verified"], C, fam, miss, "USD", fv)
    ref = json.loads((RESULTS / "stop_dollars.json").read_text())["eps"]["0.04"]
    got = summ["real"]["indep_verified|mini-SWE-agent|USD"]["eps"]["0.04"]
    summ["reproduces_stop_dollars"] = bool(abs(got["cost_share"] - ref["usd_share"]) < 1e-9 and got["pairs"] == ref["n_agent_splits"])
    print("reproduces stop_dollars.json:", summ["reproduces_stop_dollars"], got["cost_share"], ref["usd_share"], flush=True)

    blocks = [("indep_lite", "SWE-agent", "USD", cost_lite_sweagent),
              ("tb2", "in-bank submissions", "tokens", lambda: cost_tb2("tokens")),
              ("tb2", "in-bank submissions", "USD", lambda: cost_tb2("usd")),
              ("indep_verified", "OpenHands", "proxy_tokens", cost_openhands_proxy)]
    blocks += [(t, "all agents", "USD", (lambda t=t: cost_newtb(t))) for t in NEWTB]
    blocks += [(t, "run-level total, uniform within run", "USD", (lambda t=t: cost_hal_runlevel(t))) for t in ("hal:corebench_hard", "hal:taubench_airline")]
    real_C = {"indep_verified": (C, fam)}
    for tag, who, unit, fn in blocks:
        Cx, famx, missx = fn()
        key = f"{tag}|{who}|{unit}"
        Yb, fb = load_bank(tag)
        summ["real"][key] = real_block(seqs[tag], Cx, famx, missx, unit, fb)
        summ["profile"][key] = selection_profile(seqs[tag], Yb, set(famx))
        # empirical cost structure of the source: failure premium and corr(difficulty, task cost)
        ag = np.array(sorted(famx)); Cs = Cx[ag]; Ys = Yb[ag]
        cj = Cs.mean(0); dj = 1 - Ys.mean(0)                  # difficulty among the priced agents, as in the paper's 0.521
        summ["real"][key]["cost_structure"] = None if "run-level" in who else dict(
            fail_over_success=float(Cs[Ys == 0].mean() / Cs[Ys == 1].mean()) if (Ys == 1).any() and (Ys == 0).any() else None,
            corr_task_cost_vs_difficulty=float(np.corrcoef(cj, dj)[0, 1]),
            task_cost_max_over_min=float(cj.max() / max(cj.min(), 1e-12)), **info_cost_link(tag, Yb, Cx, famx))
        print(key, {e: (round(summ["real"][key]["eps"][e]["task_share"], 3), round(summ["real"][key]["eps"][e]["cost_share"], 3)) for e in EPS if summ["real"][key]["eps"][e]}, flush=True)
    cj = C[sorted(fam)].mean(0); summ["real"]["indep_verified|mini-SWE-agent|USD"]["cost_structure"] = dict(
        fail_over_success=float(C[sorted(fam)][Yv[sorted(fam)] == 0].mean() / C[sorted(fam)][Yv[sorted(fam)] == 1].mean()),
        corr_task_cost_vs_difficulty=float(np.corrcoef(cj, 1 - Yv[sorted(fam)].mean(0))[0, 1]), task_cost_max_over_min=float(cj.max() / cj.min()), **info_cost_link("indep_verified", Yv, C, fam))
    summ["profile"]["indep_verified|mini-SWE-agent|USD"] = selection_profile(seqs["indep_verified"], Yv, set(fam))

    # stylised models on the five main banks (all test agents), and on the 35 priced Verified agents as a check
    for tag in MAIN:
        Yb, fb = load_bank(tag)
        summ["stylised"][tag] = stylised(tag, seqs[tag], Yb, full_score=fb)
        summ["profile"][tag + "|all"] = selection_profile(seqs[tag], Yb)
        print("stylised", tag, {m: round(v["0.04"]["cost_share"], 3) for m, v in summ["stylised"][tag]["models"].items()}, flush=True)
    summ["stylised"]["indep_verified|35 priced mini-SWE-agent (check)"] = stylised("indep_verified", seqs["indep_verified"], Yv, set(fam), fv)
    for tag in NEWTB:
        Yb, fb = load_bank(tag)
        summ["stylised"][tag] = stylised(tag, seqs[tag], Yb, full_score=fb)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    write_md(summ)


INVENTORY = [
    "| bank | source | agents usable | scaffolds | field | notes |", "|---|---|---|---|---|---|",
    "| SWE-bench Verified | mini-SWE-agent trajs (TRAJS) | 35 | 1 | info.model_stats.instance_cost, api_calls | data/indep_verified/cost_usd.npy; 4 more mini dirs are empty, 1 not in bank |",
    "| SWE-bench Verified | OpenHands trajs (newdata/trajs_other, trajs_oh) | 7 | 1 | none (messages only) | context-volume proxy: chars re-sent per call /4, no caching |",
    "| SWE-bench Verified | Agentless logs (trajs_agentless) | 0 | - | none | 2 submissions, no cost/usage lines |",
    "| SWE-bench Verified | cost_multi.json (S3 probe of 23 other-scaffold submissions) | 0 | - | cost on 6 / 40 tasks for 2 subs, nothing for 21 | unusable |",
    "| SWE-bench Lite | SWE-agent + Claude 3.5 Sonnet (trajs_other_lite) | 1 | 1 | info.model_stats.instance_cost | 289/300 tasks (11 imputed at agent median) |",
    "| SWE-bench Lite | OpenHands CodeAct 2.1 (trajs_lite) | 0 | - | none | |",
    "| SWE-bench Pro | trajs_pro, 8 subs | 0 | - | none | not one of the five banks |",
    "| CORE-bench Hard (HAL) | data/hal/*.json | 61 of 66 | 2 (CORE-Agent, HAL Generalist) | run-level total_cost only | per-task traces were not kept (download would be needed) |",
    "| tau-bench airline (HAL) | data/hal/*.json | 47 of 47 | 3 (FewShot, ToolCalling, HAL Generalist) | run-level total_cost only | idem |",
    "| Terminal-Bench 2.0 | data/tb2_trajs (16 subs; 12 in bank) | 10 tokens / 3 USD | 4 / 2 | final_metrics total_prompt+completion_tokens; total_cost_usd | GLM-5 tokens all 0; Simple-Codex 79/89 tasks (<90%, dropped); KIRA-Opus-4.6, Deep-Agents, Wecode, WozCode-Opus-4.6 not in bank |",
    "| Terminal-Bench 2.1 / 3.0 / 4.0 | trials_long.csv | 22 / 12 / 18 (all) | 6 / 6 / 4 | cost_usd (+ token counts) of every run | stopping rule newly run here (rebuttal/stop_newtb.py) |",
]


def pct(x):
    return f"{100 * x:.1f}"


def ci(c):
    return f"[{pct(c[0])}, {pct(c[1])}]"


def write_md(s):
    L = ["# Cost generalisation of the per-agent stopping rule", "",
         "Generated by `python -m budgetcert.rebuttal.cost_general`. Shares are ratio-of-sums over agent-split pairs "
         "(as `stop_dollars.py`); CIs are 95% percentile bootstraps over pairs, and over agents (cluster) in the last column.", "",
         f"Reproduces `results/stop_dollars.json` (Verified, 35 mini-SWE-agent, eps=0.04): **{s['reproduces_stop_dollars']}**", "",
         "## Inventory of local cost data", "", *INVENTORY, "",
         "## A. Real recorded costs", "",
         "| source | unit | agents | scaffolds | eps | pairs | k mean | task share % [CI] | cost share % [CI pairs] | CI agents | cost/task ratio | pairs at full bank | pairs at K cap 200 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, b in s["real"].items():
        for e in EPS:
            x = b["eps"][e]
            if not x:
                continue
            L.append(f"| {key.split('|')[0]} {key.split('|')[1]} | {b['unit']} | {b['n_agents_with_cost']} | {b['n_scaffolds']} | {e} | {x['pairs']} | "
                     f"{x['k_mean']:.1f} | {pct(x['task_share'])} {ci(x['task_share_ci'])} | {pct(x['cost_share'])} {ci(x['cost_share_ci'])} | "
                     f"{ci(x['cost_share_ci_agent'])} | {x['cost_over_task']:.2f} | {pct(x['frac_pairs_full_bank'])}% | {pct(x['frac_pairs_at_kmax'])}% |")
    L += ["", "### Per scaffold family (eps = 0.04)", "", "| source | scaffold | agents | pairs | task share % | cost share % [CI pairs] |", "|---|---|---|---|---|---|"]
    for key, b in s["real"].items():
        x = b["eps"]["0.04"]
        if not x:
            continue
        for f, y in x["by_scaffold"].items():
            L.append(f"| {key} | {f} | {y['agents']} | {y['pairs']} | {pct(y['task_share'])} | {pct(y['cost_share'])} {ci(y['cost_share_ci'])} |")
    L += ["", "### Cost structure of each real source", "", "| source | failed/successful run cost | corr(task cost, difficulty) | max/min task cost | difficulty of rule's tasks vs bank (eps .04) | cost of agent's top-information quartile / its mean run (rest) |", "|---|---|---|---|---|---|"]
    for key, b in s["real"].items():
        if not b.get("cost_structure"):
            continue
        cs = b["cost_structure"]; pr = s["profile"].get(key, {})
        fo = cs.get("fail_over_success")
        L.append(f"| {key} | {fo:.2f} | {cs.get('corr_task_cost_vs_difficulty', float('nan')):.2f} | {cs.get('task_cost_max_over_min', float('nan')):.1f} | "
                 f"{pr.get('rule_tasks_mean_difficulty', float('nan')):.2f} vs {pr.get('bank_mean_difficulty', float('nan')):.2f} | "
                 f"{cs['top_info_quartile_relcost']:.2f} ({cs['rest_relcost']:.2f}) |" if fo is not None else f"| {key} | n/a | | | |")
    L += ["", "Run-level HAL rows: each agent's per-task cost is its run total / tasks run, so for every single agent the cost share "
          "equals its task share; the pooled share differs only because agents with larger bills need more tasks.", ""]
    L += ["", "## B. Stylised cost structures (all test agents; cost share % of the full-bank bill [CI pairs])", ""]
    models = list(next(iter(s["stylised"].values()))["models"].keys())
    for e in EPS:
        L += [f"### eps = {e}", "", "| bank | task share % | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
        for tag, b in s["stylised"].items():
            x = b["models"]["uniform"][e]
            L.append(f"| {tag} | {pct(x['task_share'])} | " + " | ".join(f"{pct(b['models'][m][e]['cost_share'])} {ci(b['models'][m][e]['cost_share_ci'])}" for m in models) + " |")
        L.append("")
    L += ["### By ability tercile of the test agent (eps = 0.04): task share % / cost share %", "",
          "| bank / source | model | low | mid | high |", "|---|---|---|---|---|"]
    def terc(d):
        return " | ".join(f"{pct(d[t]['task_share'])} / {pct(d[t]['cost_share'])}" if d and t in d else "" for t in ("low", "mid", "high"))
    for key, b in s["real"].items():
        x = b["eps"]["0.04"]
        if x and x.get("by_ability"):
            L.append(f"| {key} | real | {terc(x['by_ability'])} |")
    for tag, b in s["stylised"].items():
        for m in ("difficulty_linear", "difficulty_lognormal_r0.52", "fail_x1.38", "struggle_x2", "composite"):
            if b["models"][m].get("by_ability_0.04"):
                L.append(f"| {tag} | {m} | {terc(b['models'][m]['by_ability_0.04'])} |")
    L.append("")
    L += ["Max per-pair cost share (p90 over pairs, eps = 0.04, composite model): " +
          ", ".join(f"{t} {pct(b['models']['composite']['0.04']['per_pair_share_p90'])}%" for t, b in s["stylised"].items()), "",
          "Models: uniform = 1 per run; difficulty_linear = 0.05 + (1 - bank pass rate of the task); difficulty_lognormal_r0.52 = task price "
          f"lognormal (sigma {s['sigma_lognormal']:.3f}) Gaussian-copula-coupled to difficulty so Pearson corr = 0.521 (Verified's observed value); "
          "fail_x1.38 / fail_x1.91 = a failed run costs 1.38x / 1.91x a successful one (the agent's own outcome); lognormal_per_task = "
          "task price lognormal independent of difficulty; struggle_x2 = 1 + 4 p(1-p) with p the agent's own 2PL pass probability "
          "(a task the agent solves half the time costs 2x one it surely passes or fails: cost tied to the very information the rule seeks); lognormal_per_run = iid lognormal per (agent, task); composite = "
          "difficulty_lognormal_r0.52 x failure premium (1.38 SWE-bench/HAL, 1.91 Terminal-Bench). Random models average "
          f"{s['nseed']} seeds per pair.", ""]
    R = s["real"]; e = "0.04"
    def tc(k):
        x = R[k]["eps"][e]; return f"{pct(x['task_share'])}% of tasks -> {pct(x['cost_share'])}% of the bill (x{x['cost_over_task']:.2f})"
    rel = {k: v["cost_structure"]["top_info_quartile_relcost"] for k, v in R.items() if v.get("cost_structure")}
    st = s["stylised"]
    ratios = [st[t]["models"][m][e]["cost_over_task"] for t in MAIN for m in st[t]["models"] if m != "struggle_x2"]
    sx2 = [st[t]["models"]["struggle_x2"][e]["cost_over_task"] for t in MAIN]
    L += ["## Interpretation (eps = 0.04, the four-point rule)", "",
          f"- Real prices: Verified mini-SWE-agent {tc('indep_verified|mini-SWE-agent|USD')}; Verified OpenHands proxy {tc('indep_verified|OpenHands|proxy_tokens')}; "
          f"Lite SWE-agent (1 agent) {tc('indep_lite|SWE-agent|USD')}; TB 2.0 tokens {tc('tb2|in-bank submissions|tokens')}; TB 2.0 USD {tc('tb2|in-bank submissions|USD')}; "
          f"TB 4.0 {tc('indep_tbench4|all agents|USD')}; TB 2.1 {tc('indep_tbench2_1|all agents|USD')}; TB 3.0 {tc('indep_tbench3|all agents|USD')}.",
          f"- Mechanism: an agent's most informative quartile of tasks costs {min(rel.values()):.2f}-{max(rel.values()):.2f}x its mean run "
          "(per source in the cost-structure table), so an information-maximising rule pays a modest premium per task.",
          f"- Stylised structures that tie price to the task (difficulty, failure, heavy tails) give cost/task ratios {min(ratios):.2f}-{max(ratios):.2f} on the five banks; "
          f"only tying price to the agent's own uncertainty (struggle_x2) raises it, to {min(sx2):.2f}-{max(sx2):.2f}.",
          "- The saving is set by how early the rule stops, which is bank-dependent; with too few calibration agents (TB 2.1: 16, TB 3.0: 9) it runs almost the whole bank.", "",
          "## Commands", "",
          "```", "source ~/envs-ptacpu/bin/activate; export PYTHONPATH=$PWD",
          "CAL=cond PER_AGENT=1 python -m budgetcert.rebuttal.stop_newtb indep_tbench2_1",
          "CAL=cond PER_AGENT=1 MIN_INNER=5 python -m budgetcert.rebuttal.stop_newtb indep_tbench3",
          "CAL=cond PER_AGENT=1 python -m budgetcert.rebuttal.stop_newtb indep_tbench4",
          "python -m budgetcert.rebuttal.cost_general", "```", ""]
    (OUT / "summary.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
