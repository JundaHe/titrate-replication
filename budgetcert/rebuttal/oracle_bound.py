"""how many tasks must ANY ability-based estimator run on a small bank?

An oracle that knows the test agent's ability exactly and the calibration fit's task parameters, i.e. every success
probability p_ij = sigmoid(a_j (theta_i - b_j)) but not the realised outcomes, runs the m most uncertain tasks
(largest p(1-p)) and predicts the rest by their probabilities.  Its error is the sum over the unrun tasks of
(y_ij - p_ij)/N, a Poisson-binomial deviation whose distribution is known exactly.  For each m we compute
    P_i(m) = P(|sum_{unrun} (y_ij - p_ij)| <= eps N)          (exact, by dynamic programming)
and report the smallest m at which the mean over test agents of P_i(m) reaches 0.95 (the population criterion of
Table 2), and the mean over agents of the smallest m at which P_i(m) itself reaches 0.95 (a per-agent certificate).
Also the realised share within eps at the paper's mean stopping count m = k_mean, with the oracle's selection.

Everything else is the paper's: the same 30 random 75/25 splits, the same test agents, the 2PL fitted on the training
agents with the lambda the stopping rule stored for that split (results/stop_cond/<tag>.json), the oracle ability =
EAP under the training prior given the agent's FULL response vector.  Single-attempt banks only (TB 2.0's truth is an
attempt-level pass rate, so the oracle would need the attempt model too).

Writes results/rebuttal/oracle_bound/summary.{json,md} and tables/oracle_bound.tex.
Usage: python -m budgetcert.rebuttal.oracle_bound
"""
import json
from pathlib import Path

import numpy as np

from budgetcert.certificate.cert_eval import load, G
from budgetcert.core.splits import get_split
from budgetcert.core.method_v1 import P2
from budgetcert.core.method_v10 import fit_2pl_lam

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
OUT = RES / "rebuttal" / "oracle_bound"
PAPER_TABLES = REPO.parent / "iclr2027-paper-latex" / "tables"
BANKS = [("indep_verified", "Verified", 500), ("indep_lite", "Lite", 300), ("hal:corebench_hard", "CORE", 45),
         ("hal:taubench_airline", r"$\tau$-bench", 50)]
EPS = ("0.04", "0.03", "0.02")
TARGET = 0.95


def pb_within(p_sorted, tol):
    """p_sorted: probabilities of the unrun tasks in the order they are added (most certain first).
    Returns P(|S_L - mu_L| <= tol) for L = 0..len(p), where S_L is the Poisson-binomial sum of the first L tasks."""
    L = len(p_sorted)
    pmf = np.zeros(L + 1); pmf[0] = 1.0
    out = np.ones(L + 1)
    mu = 0.0
    for l, q in enumerate(p_sorted, 1):
        pmf[1:l + 1] = pmf[1:l + 1] * (1 - q) + pmf[:l] * q
        pmf[0] *= (1 - q)
        mu += q
        s = np.arange(l + 1)
        out[l] = pmf[:l + 1][np.abs(s - mu) <= tol + 1e-9].sum()
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"oracle": "knows theta_i (EAP from the full response vector under the training prior) and the training "
                         "fit's (a, b); runs the m most uncertain tasks, predicts the rest by p_ij; exact Poisson-binomial "
                         "probability of landing within eps", "banks": {}}
    md = ["# Oracle lower bound on the task count", "",
          "`m_pop`: smallest m at which the mean over test agents of P_i(m) >= 0.95 (Table 2's criterion), mean over the 30 splits. "
          "`m_agent`: mean over agents of the smallest m with P_i(m) >= 0.95. `TITRATE`: the paper's mean stopping count (Table 2) "
          "and its realised share. `oracle @ TITRATE count`: expected share within eps when the oracle runs exactly that many tasks.", ""]
    for tag, lab, N in BANKS:
        t = tag.replace(":", "")
        Y, full = load(tag); n, _ = Y.shape
        R = json.loads((RES / "stop_cond" / f"{t}.json").read_text())
        assert [r["rep"] for r in R] == list(range(30))
        per_rep = {e: [] for e in EPS}
        for rep in range(30):
            trn, tst = get_split(tag, n, rep)
            lam = float(R[rep]["lam"])
            a, b, th = fit_2pl_lam(Y[trn], lam); mu, sd = float(th.mean()), float(th.std())
            PG = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
            L1, L0 = np.log(PG), np.log(1 - PG)
            prior = -.5 * ((G - mu) / sd) ** 2
            Yt = Y[tst]
            lw = prior[None, :] + Yt @ L1.T + (1 - Yt) @ L0.T                    # (m_test, grid)
            w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
            theta = w @ G
            P = P2(a[None, :], b[None, :], theta[:, None])                        # (m_test, N)
            probs = np.zeros((len(tst), N + 1))                                   # probs[i, m] = P_i(within | m run)
            real = {e: np.zeros((len(tst), N + 1), bool) for e in EPS}
            curves = {e: np.zeros((len(tst), N + 1)) for e in EPS}
            for i in range(len(tst)):
                order = np.argsort(P[i] * (1 - P[i]))                             # most certain first = unrun first
                ps = P[i][order]; ys = Yt[i][order]
                dev = np.cumsum(ys - ps)                                           # realised deviation of the first L unrun
                for e in EPS:
                    tol = float(e) * N
                    within_L = pb_within(ps, tol)                                 # index L = number of unrun tasks
                    curves[e][i] = within_L[::-1]                                 # index m = N - L tasks run
                    rl = np.concatenate([[True], np.abs(dev) <= tol + 1e-9])      # L = 0..N
                    real[e][i] = rl[::-1]
            for e in EPS:
                pop = curves[e].mean(0)                                            # expected share within eps vs m
                m_pop = int(np.argmax(pop >= TARGET))                              # first m with share >= 0.95 (m = N always qualifies)
                m_agent = float(np.mean([int(np.argmax(curves[e][i] >= TARGET)) for i in range(len(tst))]))
                k_t = int(round(R[rep]["eps"][e]["k_mean"])); k_t = min(k_t, N)
                per_rep[e].append(dict(rep=rep, m_pop=m_pop, m_agent=m_agent, k_titrate=k_t,
                                       hit_titrate=float(R[rep]["eps"][e]["hit_stop"]),
                                       oracle_share_at_titrate=float(pop[k_t]),
                                       oracle_realised_at_titrate=float(real[e][:, k_t].mean()),
                                       oracle_share_at_half=float(pop[N // 2]), oracle_share_at_tenth=float(pop[max(2, int(round(.1 * N)))])))
            print(lab, rep, {e: (per_rep[e][-1]["m_pop"], round(per_rep[e][-1]["m_agent"]), per_rep[e][-1]["k_titrate"]) for e in EPS}, flush=True)
        blk = {}
        md += [f"## {lab} ({N} tasks)", "", "| eps | oracle m_pop | oracle m_agent | TITRATE tasks (met) | oracle @ TITRATE count: expected / realised | oracle @ 10% | oracle @ 50% |", "|---|---|---|---|---|---|---|"]
        for e in EPS:
            rr = per_rep[e]
            agg = {k: float(np.mean([x[k] for x in rr])) for k in rr[0] if k != "rep"}
            agg["m_pop_sd"] = float(np.std([x["m_pop"] for x in rr]))
            blk[e] = {"per_rep": rr, "mean": agg}
            md.append(f"| {int(float(e)*100)} | {agg['m_pop']:.1f} ± {agg['m_pop_sd']:.1f} | {agg['m_agent']:.1f} | {agg['k_titrate']:.0f} ({agg['hit_titrate']:.2f}) | "
                      f"{agg['oracle_share_at_titrate']:.2f} / {agg['oracle_realised_at_titrate']:.2f} | {agg['oracle_share_at_tenth']:.2f} | {agg['oracle_share_at_half']:.2f} |")
        md.append("")
        summary["banks"][lab] = {"N": N, "eps": blk}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "summary.md").write_text("\n".join(md))
    write_tex(summary)


def write_tex(summary):
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
         r"& \multicolumn{3}{c}{$\varepsilon = 4$ points} & \multicolumn{3}{c}{$\varepsilon = 3$ points} & \multicolumn{3}{c}{$\varepsilon = 2$ points} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Benchmark (tasks) & oracle & \method & met$_{\text{o}}$ & oracle & \method & met$_{\text{o}}$ & oracle & \method & met$_{\text{o}}$ \\", r"\midrule"]
    for tag, lab, N in BANKS:
        row = [f"{lab} ({N})"]
        for e in EPS:
            m = summary["banks"][lab]["eps"][e]["mean"]
            row += [f"{m['m_pop']:.0f}", f"{m['k_titrate']:.0f}", f"{m['oracle_share_at_titrate']:.2f}"]
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{How many tasks an oracle needs.} \emph{oracle}: the smallest count at which an estimator that knows each agent's ability and predicts the unrun tasks from the calibrated parameters places an expected 0.95 of agents within $\varepsilon$; \emph{\method}: the mean stopping count of Table~\ref{tab:stop}; met$_{\text{o}}$: the oracle's expected share at \method's count.}", r"\label{tab:oracle_bound}", r"\end{table}"]
    (PAPER_TABLES / "oracle_bound.tex").write_text("\n".join(L) + "\n")
    (OUT / "oracle_bound.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
