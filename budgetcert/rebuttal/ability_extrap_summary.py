"""Summary of the ability-extrapolation experiment (budgetcert/rebuttal/ability_extrap.py).

Reads   results/rebuttal/ability_extrap/raw/<tag>_{top,bot}.json   (this experiment)
        results/rebuttal/ability_extrap/raw/<tag>_random.json      (optional: flag base rates under random splits)
        results/stop_cond_agents/<tag>.json                         (archived per-agent stop records, random splits)
        results/score_pred_v12/<tag>.json                           (archived fixed-budget predictions, random splits)
Writes  results/rebuttal/ability_extrap/summary.json and summary.md

Uncertainty: the extrapolated test set is the same 25% of agents in all 30 replicates (only the training subsample
changes), so intervals are a bootstrap over test agents (2000 resamples, each agent's value averaged over its
replicates), not over splits.  The random-split comparison is restricted to the same agents and averaged the same way;
paired differences resample agents jointly.
Usage: python -m budgetcert.rebuttal.ability_extrap_summary
"""
import json
from pathlib import Path

import numpy as np

from budgetcert.certificate.cert_eval import load
from budgetcert.core.splits import get_split
from budgetcert.core.method_v10 import fit_2pl_lam

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
OUT = RES / "rebuttal" / "ability_extrap"
BANKS = [("indep_verified", "Verified"), ("indep_lite", "Lite"), ("hal:corebench_hard", "CORE"),
         ("hal:taubench_airline", "tau-bench"), ("tb2", "TB 2.0")]
EPS = ("0.04", "0.03", "0.02")
B = 2000


def agent_means(recs, key):
    """recs: list of (agent, value) -> dict agent -> mean value."""
    d = {}
    for a, v in recs:
        d.setdefault(a, []).append(v)
    return {a: float(np.mean(v)) for a, v in d.items()}


def boot(vals, rng):
    v = np.asarray(list(vals), float)
    if len(v) == 0:
        return None
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_paired(d1, d2, rng):
    ags = sorted(set(d1) & set(d2))
    if not ags:
        return None, 0
    diff = np.array([d1[a] - d2[a] for a in ags])
    return boot(diff, rng), len(ags)


def stats_block(recs, eps, rng):
    """recs: list of dicts with agent, k, err.  Pooled mean + agent-bootstrap CI."""
    e = float(eps)
    out = {"n_records": len(recs), "n_agents": len({r["agent"] for r in recs})}
    for name, f in (("hit", lambda r: float(abs(r["err"]) <= e + 1e-12)), ("k", lambda r: float(r["k"])),
                    ("bias_pts", lambda r: 100 * r["err"]), ("mae_pts", lambda r: 100 * abs(r["err"]))):
        am = agent_means([(r["agent"], f(r)) for r in recs], name)
        ci = boot(am.values(), rng)
        out[name] = dict(pooled=float(np.mean([f(r) for r in recs])), agent_mean=ci[0], lo=ci[1], hi=ci[2])
        out["_agent_" + name] = am
    return out


def main():
    rng = np.random.default_rng(0)
    summary = {"protocol": {
        "split": "agents ranked by full-bank pass rate; mode top: test = top 25% (n - int(0.75n) agents), train = random "
                 "90% of the bottom 75% (rng 81000+rep); mode bot: mirror (rng 82000+rep); 30 replicates",
        "rule": "per-agent stopping rule, CAL=cond, alpha=0.05, KMAX=min(N,200), copy of certificate/stop_rule.py "
                "(checked bit-identical to results/stop_cond_agents on random splits)",
        "fixed": "score at round(0.1N), round(0.2N): copy of score_pred.py with LAM_SRC=cert_eval_nocap_v11 LAM_SPLIT=1 "
                 "CERT_CAP=99 (checked bit-identical to results/score_pred_v12 on random splits)",
        "random_subset": "observed pass rate on the first K tasks of rng(90000+rep).permutation(N); for the stop "
                         "comparison K = round(mean stopping count of that replicate)",
        "ci": "bootstrap over test agents, 2000 resamples (agent value = mean over replicates)",
        "flags": "theta: posterior-mean ability at stop outside the training abilities in the direction of the shift (top: > max, bot: < min; random-split base rate: either end); misfit: mean log marginal likelihood "
                 "of the administered responses at stop < 5th percentile of inner held-out training agents at their "
                 "own stop"}, "banks": {}}
    md = ["# Ability extrapolation: test agents outside the calibration range", ""]
    for tag, lab in BANKS:
        t = tag.replace(":", "")
        Y, full = load(tag); n, N = Y.shape
        arch = json.loads((RES / "stop_cond_agents" / f"{t}.json").read_text())
        sp = json.loads((RES / "score_pred_v12" / f"{t}.json").read_text())
        rnd_f = OUT / "raw" / f"{t}_random.json"
        rnd_runs = json.loads(rnd_f.read_text()) if rnd_f.exists() else None
        bank = {}
        for mode in ("top", "bot"):
            f = OUT / "raw" / f"{t}_{mode}.json"
            if not f.exists():
                print("missing", f); continue
            rows = json.loads(f.read_text())
            tst = set(rows[0]["tst"]); trn_max = max(float(full[np.array(r["trn"])].max()) for r in rows)
            trn_min = min(float(full[np.array(r["trn"])].min()) for r in rows)
            blk = {"n_agents": n, "N": N, "n_test": len(tst), "n_train": len(rows[0]["trn"]),
                   "test_passrate_range": [float(full[list(tst)].min()), float(full[list(tst)].max())],
                   "train_passrate_range": [trn_min, trn_max], "eps": {}, "fixed": {},
                   "lam": [r["lam"] for r in rows], "lam_cert": [r["lam_cert"] for r in rows]}
            # theta flag: posterior-mean ability at stop outside the training range in the direction of the shift
            # (top: above the largest training ability; bot: below the smallest), training abilities from the 2PL fit
            # refitted here with the recorded lambda (deterministic).  Under random splits: outside either end.
            th_rng = {}; own = {id(rr) for rr in rows}
            for rr in rows + (rnd_runs or []):
                thr = fit_2pl_lam(Y[np.array(rr["trn"])], rr["lam"])[2]
                assert abs(thr.max() - rr["theta_trn_max"]) < 1e-9          # same fit as in the run
                th_rng[id(rr)] = (float(thr.min()), float(thr.max()))

            def outside(theta, rr, _m=mode):
                lo, hi = th_rng[id(rr)]
                if id(rr) in own:
                    return theta > hi if _m == "top" else theta < lo
                return theta > hi or theta < lo
            for e in EPS:
                ex = [dict(agent=a["agent"], k=a["k_stop"], err=a["err"]) for r in rows for a in r["eps"][e]["agents"]]
                rs = [dict(agent=a["agent"], k=r["eps"][e]["k_rand"], err=a["err_rand"]) for r in rows for a in r["eps"][e]["agents"]]
                ar = [dict(agent=a["agent"], k=a["k_stop"], err=a["err"]) for r in arch for a in r["eps"][e]["agents"] if a["agent"] in tst]
                S_ex, S_rs, S_ar = stats_block(ex, e, rng), stats_block(rs, e, rng), stats_block(ar, e, rng)
                d_hit, n_pair = boot_paired(S_ex["_agent_hit"], S_ar["_agent_hit"], rng)
                d_rs, _ = boot_paired(S_ex["_agent_hit"], S_rs["_agent_hit"], rng)
                # diagnostics
                th_flag = [(outside(a["theta"], r), abs(a["err"]) > float(e) + 1e-12) for r in rows for a in r["eps"][e]["agents"]]
                ll_flag = [(a["ll"] < r["eps"][e]["ll_thr"], abs(a["err"]) > float(e) + 1e-12) for r in rows for a in r["eps"][e]["agents"]]

                def flag_stats(fl):
                    fl = np.array(fl, bool)
                    fz, ms = fl[:, 0], fl[:, 1]
                    return dict(share_flagged=float(fz.mean()), miss_if_flagged=float(ms[fz].mean()) if fz.any() else None,
                                miss_if_not=float(ms[~fz].mean()) if (~fz).any() else None,
                                share_of_misses_flagged=float(fz[ms].mean()) if ms.any() else None, n=int(len(fz)))
                diag = {"theta": flag_stats(th_flag), "misfit": flag_stats(ll_flag)}
                if rnd_runs is not None:                                # flag base rate when the agent is in range
                    diag["theta_random_split_rate"] = float(np.mean([outside(a["theta"], r) for r in rnd_runs for a in r["eps"][e]["agents"]]))
                    diag["misfit_random_split_rate"] = float(np.mean([a["ll"] < r["eps"][e]["ll_thr"] for r in rnd_runs for a in r["eps"][e]["agents"]]))
                    diag["random_split_reps"] = len(rnd_runs)
                strip = lambda S: {k: v for k, v in S.items() if not k.startswith("_")}
                blk["eps"][e] = {"extrap": strip(S_ex), "random_subset_matched_k": strip(S_rs),
                                 "same_agents_random_splits": strip(S_ar),
                                 "hit_diff_extrap_minus_randomsplit": d_hit, "n_paired_agents": n_pair,
                                 "hit_diff_ours_minus_randomsubset": d_rs, "diagnostics": diag}
            # fixed budget
            for K in rows[0]["fixed"]:
                ours = agent_means([(a, 100 * abs(p - y)) for r in rows for a, p, y in zip(r["tst"], r["fixed"][K]["mix"], r["fixed"][K]["truth"])], "")
                ours_s = agent_means([(a, 100 * (p - y)) for r in rows for a, p, y in zip(r["tst"], r["fixed"][K]["mix"], r["fixed"][K]["truth"])], "")
                rnd = agent_means([(a, 100 * abs(p - y)) for r in rows for a, p, y in zip(r["tst"], r["fixed"][K]["rand"], r["fixed"][K]["truth"])], "")
                rnd_s = agent_means([(a, 100 * (p - y)) for r in rows for a, p, y in zip(r["tst"], r["fixed"][K]["rand"], r["fixed"][K]["truth"])], "")
                rs_rows = []                                             # same agents, archived random splits
                for rep, row in enumerate(sp["rows"]):
                    _, tr = get_split(tag, n, rep)
                    assert np.allclose(full[tr], row["truth"])
                    rs_rows += [(int(a), 100 * abs(p - y)) for a, p, y in zip(tr, row["K"][K]["mix"], row["truth"]) if int(a) in tst]
                ours_rs = agent_means(rs_rows, "")
                blk["fixed"][K] = dict(frac=float(int(K) / N), ours_mae=boot(ours.values(), rng), ours_bias=boot(ours_s.values(), rng),
                                       random_mae=boot(rnd.values(), rng), random_bias=boot(rnd_s.values(), rng),
                                       diff_ours_minus_random=boot_paired(ours, rnd, rng)[0],
                                       ours_mae_same_agents_random_splits=boot(ours_rs.values(), rng),
                                       diff_extrap_minus_randomsplit=boot_paired(ours, ours_rs, rng)[0])
            # CRC stopping rule (pilots/crc_stop.py, variant split), extrapolation vs archived random splits
            cf = OUT / "raw" / f"crc_{t}_{mode}.json"; af = RES / "pilot_crc_stop" / f"{t}_c0.5.json"
            if cf.exists() and af.exists():
                cr, ca = json.loads(cf.read_text()), json.loads(af.read_text())
                blk["crc"] = {}
                for fam in ("scale", "cond"):
                    for e in EPS:
                        for al in ("0.05", "0.1"):
                            k = f"split/{fam}/{e}/{al}"
                            def agg(rows):
                                nt = sum(r[k]["n_test"] for r in rows)
                                return dict(hit=1 - sum(r[k]["miss"] * r[k]["n_test"] for r in rows) / nt,
                                            k_mean=float(np.mean([r[k]["k_mean"] for r in rows])),
                                            feasible=float(np.mean([r[k]["feasible"] for r in rows])),
                                            n_cal=rows[0][k]["n_cal"])
                            blk["crc"][k] = {"extrap": agg(cr), "random_splits": agg(ca)}
            bank[mode] = blk
        summary["banks"][tag] = bank
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    def ci(x, f="{:.2f}", s=1.0):
        return "n/a" if x is None else (f + " [" + f + ", " + f + "]").format(x[0] * s, x[1] * s, x[2] * s)

    def cs(S, key, f="{:.2f}"):
        v = S[key]; return (f + " [" + f + ", " + f + "]").format(v["agent_mean"], v["lo"], v["hi"])

    for mode, title in (("top", "test = strongest 25%, train = 90% of the weakest 75%"),
                        ("bot", "mirror: test = weakest 25%, train = 90% of the strongest 75%")):
        md += [f"## Mode `{mode}`: {title}", ""]
        md += ["Test/train pass-rate ranges (train range = union over the 30 subsamples):", ""]
        for tag, lab in BANKS:
            b = summary["banks"].get(tag, {}).get(mode)
            if b:
                md.append(f"- {lab}: {b['n_test']} test agents, pass rate {b['test_passrate_range'][0]:.3f}-{b['test_passrate_range'][1]:.3f}; "
                          f"{b['n_train']} train agents, {b['train_passrate_range'][0]:.3f}-{b['train_passrate_range'][1]:.3f}")
        md += ["", "### Per-agent stopping rule (stated 0.95)", "",
               "Within-eps share, agent-bootstrap 95% CI. `same agents, random splits` = these agents when they were test agents "
               "under the paper's 30 random splits (archived stop_cond_agents). Random subset uses the same mean task count.", "",
               "| Bank | eps | mean tasks | within eps (extrap) | same agents, random splits (tasks) | diff (paired) | signed err, pts | MAE, pts | random subset: within eps | random subset: signed err / MAE, pts |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for tag, lab in BANKS:
            b = summary["banks"].get(tag, {}).get(mode)
            if not b:
                continue
            for e in EPS:
                c = b["eps"][e]; X, R, A = c["extrap"], c["random_subset_matched_k"], c["same_agents_random_splits"]
                md.append(f"| {lab} | {float(e) * 100:.0f} | {X['k']['pooled']:.0f} | {cs(X, 'hit')} | "
                          f"{cs(A, 'hit')} ({A['k']['pooled']:.0f}) | {ci(c['hit_diff_extrap_minus_randomsplit'], '{:+.2f}')} | "
                          f"{cs(X, 'bias_pts', '{:+.2f}')} | {X['mae_pts']['agent_mean']:.2f} | {cs(R, 'hit')} | "
                          f"{R['bias_pts']['agent_mean']:+.2f} / {R['mae_pts']['agent_mean']:.2f} |")
        md += ["", "### Score error at a fixed budget (points)", "",
               "| Bank | budget | ours MAE (extrap) | ours signed err | random subset MAE | ours - random (paired) | ours MAE, same agents, random splits |",
               "|---|---|---|---|---|---|---|"]
        for tag, lab in BANKS:
            b = summary["banks"].get(tag, {}).get(mode)
            if not b:
                continue
            for K, v in b["fixed"].items():
                md.append(f"| {lab} | {K} tasks ({100 * v['frac']:.0f}%) | {ci(v['ours_mae'])} | {ci(v['ours_bias'], '{:+.2f}')} | "
                          f"{ci(v['random_mae'])} | {ci(v['diff_ours_minus_random'], '{:+.2f}')} | {ci(v['ours_mae_same_agents_random_splits'])} |")
        md += ["", "### Diagnostics at the stopping point", "",
               "share flagged / P(miss | flagged) / P(miss | not flagged) / share of misses flagged; in brackets the flag rate "
               "under random splits (in-range agents), where available.", "",
               "| Bank | eps | theta outside training range (top: > max; bot: < min) | misfit (ll < 5th pct of held-out training agents) |", "|---|---|---|---|"]
        fmt = lambda x: "-" if x is None else f"{x:.2f}"
        for tag, lab in BANKS:
            b = summary["banks"].get(tag, {}).get(mode)
            if not b:
                continue
            for e in EPS:
                dg = b["eps"][e]["diagnostics"]; cells = []
                for k in ("theta", "misfit"):
                    s = dg[k]
                    base = f" [{dg[k + '_random_split_rate']:.2f}]" if k + "_random_split_rate" in dg else ""
                    cells.append(f"{fmt(s['share_flagged'])} / {fmt(s['miss_if_flagged'])} / {fmt(s['miss_if_not'])} / {fmt(s['share_of_misses_flagged'])}{base}")
                md.append(f"| {lab} | {float(e) * 100:.0f} | " + " | ".join(cells) + " |")
        md += ["", "### Conformal (CRC) variant, crc_stop.py split variant, scale family (training agents only)", "",
               "within eps (mean tasks), pooled over 30 replicates; alpha = 0.05 on Verified/Lite/TB 2.0, 0.10 on CORE/tau-bench "
               "(as in the paper's CRC table). Random splits = archived results/pilot_crc_stop.", "",
               "| Bank | alpha | eps | extrap | random splits |", "|---|---|---|---|---|"]
        for tag, lab in BANKS:
            b = summary["banks"].get(tag, {}).get(mode)
            if not b or "crc" not in b:
                continue
            al = "0.1" if tag.startswith("hal:") else "0.05"
            for e in EPS:
                c = b["crc"][f"split/scale/{e}/{al}"]
                md.append(f"| {lab} | {al} | {float(e) * 100:.0f} | {c['extrap']['hit']:.2f} ({c['extrap']['k_mean']:.0f}) | "
                          f"{c['random_splits']['hit']:.2f} ({c['random_splits']['k_mean']:.0f}) |")
        md.append("")
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
