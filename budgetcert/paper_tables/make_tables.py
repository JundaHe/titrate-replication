"""从结果文件生成论文表格。表格一律由本脚本生成，正文不手抄数字。"""
from budgetcert.paths import RESULTS, PAPER_DIR, LOGS, WORK
import json
from pathlib import Path

H = PAPER_DIR   # 论文工作副本（论文仓库只放 .tex，不放代码）
R = RESULTS
T = H / "tables"; T.mkdir(parents=True, exist_ok=True)


# Retired in the 2026-09-13 table redesign: still computed, no longer written.  budget10 is the 10% column of
# fixed_budget_full; share was never input and had a nan cell; plforms is a table of identical numbers; lamcands is three
# numbers now stated in the pre-registration appendix; runs is Figure fig:runs.  ctt, common, tri, ttt_time and tts_time
# were merged into score10, unseen, reruns and time_targets.
RETIRED = {"budget10.tex", "share.tex", "plforms.tex", "lamcands.tex", "runs.tex", "fixed_budget.tex",
           "ctt.tex", "common.tex", "tri.tex", "ttt_time.tex", "tts_time.tex",
           "score10.tex",           # superseded by the main-text table
           # 2026-09-20: appendix subsections cut as tangential to the paper's claims; still computed
           "attempts.tex", "rescore.tex", "taskdiag.tex", "extval.tex", "slim.tex", "runbudget.tex",
           "exposure.tex", "ceiling.tex", "lamsweep.tex", "astab.tex", "mirt2d_l2.tex"}    # score10 and ctt are superseded by the main-text table (main.tex: MAE / τ / ρ, all methods)


# Benchmarks removed from the paper by the authors.  Result files keep their records, and several tables are built by
# iterating over those records, so the drop is enforced here, at the single point every table is written through: a body
# row whose first cell names a dropped benchmark is removed, together with the continuation rows of its multirow block.
DROPPED = ("SWE-bench Pro", "Terminal-Bench 3.0", "TB 3.0")


def _drop_rows(s):
    out, skip = [], False
    for line in s.split("\n"):
        head = line.split("&", 1)[0].strip().lstrip("\\")
        if any(head.startswith(d) for d in DROPPED):
            skip = True; continue
        if skip:
            if line.lstrip().startswith("&"):
                continue                      # continuation row of the block just dropped
            skip = False
            if line.strip() == r"\midrule":
                continue                      # the rule that separated it
        out.append(line)
    return "\n".join(out)


def w(name, s):
    if name in RETIRED:
        print("retired", name); return
    s = _drop_rows(s)
    (T / name).write_text(s.strip() + "\n"); print("wrote", name)


# 数据集
w("benchmarks.tex", r"""
\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{8pt}
\begin{tabular}{llrrrr}
\toprule
Benchmark & Domain & Agents & Tasks & Attempts per task & Runs per evaluation \\
\midrule
SWE-bench Verified & code repair & 174 & 500 & 1 & 500 \\
SWE-bench Lite & code repair & 84 & 300 & 1 & 300 \\
CORE-bench Hard & scientific reproduction & 66 & 45 & 1 & 45 \\
$\tau$-bench airline & tool use & 47 & 50 & 1 & 50 \\
Terminal-Bench 2.0 & terminal tasks & 127 & 89 & 5 & 445 \\
\bottomrule
\end{tabular}
\caption{\textbf{The five benchmarks.} Runs per evaluation: what the official protocol spends on one agent.}
\label{tab:benchmarks}
\end{table}
""")

# 选题与估计打平
# PTA audit（干净口径，剔除 Pro）
# 本文不与 PTA-IRT 比较
# 实验 1：固定预算（由 sig_table.py 生成的 sig_table.json）
import numpy as np
NR = RESULTS
ST = json.loads((NR / "sig_table.json").read_text()) if (NR / "sig_table.json").exists() else []
METH = ["Random", "Random + IRT", "Fluid", "ATLAS", "Ours"]   # PTA-IRT 为同期工作，论文不比
DISP = {"Random": "Random", "Random + IRT": "Random + IRT", "PTA-IRT": r"\ptairt", "Fluid": r"\fluid", "ATLAS": r"\atlas", "Ours": r"\textbf{Ours}"}
SHORT = {"Terminal-Bench 2.0": "TB 2.0", "SWE-bench Verified": "Verified", "SWE-bench Lite": "Lite", "CORE-bench Hard": "CORE", "τ-bench airline": r"$\tau$-bench"}
ORDER = ["Terminal-Bench 2.0", "SWE-bench Verified", "SWE-bench Lite", "CORE-bench Hard", "τ-bench airline"]
ORDER_A = ["SWE-bench Verified", "SWE-bench Lite", "CORE-bench Hard", "τ-bench airline"]   # 每格一次的四个


def fb_table(fracs, name, label, caption):
    bs = [b for o in ORDER for b in ST if b["bench"] == o]
    cols = [(b, f) for b in bs for f in fracs]
    head = " & ".join(rf"\multicolumn{{{len(fracs)}}}{{c}}{{{SHORT[b['bench']]}}}" for b in bs)
    sub = " & ".join(f"{int(f*100)}\\%" for _ in bs for f in fracs)
    body = []
    for m in METH:
        cells = []
        for b, f in cols:
            c = b["cells"][str(f)]
            vals = {k: v["mean"] for k, v in c.items() if isinstance(v, dict)}
            if m not in vals:
                cells.append("--"); continue
            x = f"{vals[m]:.3f}"
            rank = sorted(vals.values(), reverse=True)
            if vals[m] == rank[0]:
                x = rf"\textbf{{{x}}}"
            elif len(rank) > 1 and vals[m] == rank[1]:
                x = rf"\underline{{{x}}}"
            v = c[m]
            if "diff" in v and v["lo"] > 0:
                x += r"$^{\dagger}$"                                  # 显著差于我们
            if "diff" in v and v["hi"] < 0:
                x += r"$^{\ast}$"                                     # 显著优于我们
            cells.append(x)
        body.append(DISP[m] + " & " + " & ".join(cells) + r" \\")
    w(name, rf"""
\begin{{table*}}[t]
\centering\small
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{l{'c' * len(cols)}}}
\toprule
 & {head} \\
Method & {sub} \\
\midrule
""" + "\n".join(body[:-1]) + "\n\\midrule\n" + body[-1] + rf"""
\bottomrule
\end{{tabular}}
\caption{{{caption}}}
\label{{{label}}}
\end{{table*}}
""")


if ST:
    cap = (r"Kendall $\tau$ with the official ranking at a fixed budget, as a share of the benchmark; mean over 30 agent splits. "
           r"All baselines run from their released code. Bold: best; underline: second. "
           r"$^{\dagger}$: significantly below ours, paired 95\% bootstrap interval of the difference above zero. "
           r"$^{\ast}$: significantly above ours. \atlas's released code failed to fit 2 of the 30 $\tau$-bench splits; its $\tau$-bench cells use the other 28.")
    fb_table((0.10, 0.20), "fixed_budget.tex", "tab:fixed_budget", cap)
    fb_table((0.10, 0.20, 0.30, 0.50), "fixed_budget_full.tex", "tab:fixed_budget_full", cap)

# 实验 5：预测重跑（results/repeat_irt）
import glob
RI = {}
for f_ in glob.glob(str(NR / "repeat_irt/*.json")):
    for r in json.loads(open(f_).read()):
        RI[r["rep"]] = r
RERUN = None
if len(RI) >= 30:
    R_ = [RI[k] for k in sorted(RI)][:30]
    mean = lambda m, k, R_=R_: np.mean([r[m][k] for r in R_])    # bind the list: R_ is reused by later blocks
    d = np.array([r["repeat-IRT"]["ll_per_run"] - r["2PL-indep"]["ll_per_run"] for r in R_])
    RERUN = dict(mean=mean, d=d)    # written as tab:reruns together with the three-outcome classification (tri_pred)

# 证书校准（cert_eval_nocap：α = 0.05 / 0.02 即声明可靠度 0.95 / 0.98 的实测命中率与题数）
CE = {}
for o in ORDER:
    tag = {"Terminal-Bench 2.0": "tb2", "SWE-bench Verified": "indep_verified", "SWE-bench Lite": "indep_lite",
           "CORE-bench Hard": "halcorebench_hard", "τ-bench airline": "haltaubench_airline"}[o]
    rows = {}
    for f_ in glob.glob(str(NR / f"cert_eval_nocap_v11/{tag}_r*.json")):
        for r in json.loads(open(f_).read()):
            rows[r["rep"]] = r
    if len(rows) == 30:
        CE[o] = rows
if CE:
    body = []
    for o, rows in CE.items():
        nn = rows[0]["n_new"]
        cells = []
        for t in ("0.75", "0.8", "0.85", "0.9"):
            h = [np.mean([rows[r]["targets"][t]["ours"][al][0] for r in rows]) for al in ("0.05", "0.02")]
            k = [np.mean([rows[r]["targets"][t]["ours"][al][1] for r in rows]) for al in ("0.05", "0.02")]
            cells.append(f"{h[0]:.2f} / {h[1]:.2f} ({k[0]:.0f} / {k[1]:.0f})")
        body.append(f"{SHORT[o]} ({nn}) & " + " & ".join(cells) + r" \\")
    w("calibration.tex", r"""
\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
Benchmark (test agents) & $\tau^*=0.75$ & $0.80$ & $0.85$ & $0.90$ \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{The budget certificate with its calibrated margin.} Each cell: realized reliability over 30 held-out splits at a stated 0.95 and 0.98, and in parentheses the mean number of tasks fixed in advance.}
\label{tab:calibration}
\end{table}
""")


for stub in ():
    if not (T / stub).exists():
        w(stub, r"\begin{table}[t]\centering\todo{table pending: " + stub + r"}\caption{Pending.}\end{table}")

# 分析：曝光上限的影响（diag_cap.py 的日志，10% 预算）
import re
DG = {}
for o in ORDER:
    tag = {"Terminal-Bench 2.0": "tb2", "SWE-bench Verified": "indep_verified", "SWE-bench Lite": "indep_lite",
           "CORE-bench Hard": "halcorebench_hard", "τ-bench airline": "haltaubench_airline"}[o]
    f_ = LOGS / f"diag_cap_{tag}.log"
    if f_.exists():
        t = f_.read_text()
        m = re.search(r"ours\(cap\) ([\d.]+)\s+ours\(no cap\) ([\d.]+)\s+Fluid ([\d.]+) \| cap−Fluid ([+-][\d.]+) \[\s*([-\d.]+)\s+([-\d.]+)\]\s+nocap−Fluid ([+-][\d.]+) \[\s*([-\d.]+)\s+([-\d.]+)\]", t)
        if m:
            DG[o] = [float(x) for x in m.groups()]
if DG:
    body = []
    for o, g in DG.items():
        body.append(f"{SHORT[o]} & {g[0]:.3f} & {g[1]:.3f} & {g[2]:.3f} & ${g[3]:+.3f}$ $[{g[4]:+.3f}, {g[5]:+.3f}]$ & ${g[6]:+.3f}$ $[{g[7]:+.3f}, {g[8]:+.3f}]$ \\\\")
    w("exposure.tex", r"""
\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccc}
\toprule
 & \multicolumn{2}{c}{Ours} & & \multicolumn{2}{c}{Ours $-$ \fluid, paired} \\
Benchmark & 30\% limit & no limit & \fluid & 30\% limit & no limit \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{Effect of an exposure limit at a budget of 10\% of the bank. Kendall $\tau$, mean over 30 splits, with paired
95\% bootstrap intervals. The limit lowers $\tau$ on Terminal-Bench 2.0, Lite and CORE-bench and raises it on Verified and $\tau$-bench. Only without it is our method never significantly below \fluid.}
\label{tab:exposure}
\end{table}
""")

# 分析：逐个换零件（attrib.py）
import pandas as pd
AT = {}
TAGS = {"Terminal-Bench 2.0": "tb2", "SWE-bench Verified": "indep_verified", "SWE-bench Lite": "indep_lite",
        "CORE-bench Hard": "halcorebench_hard", "τ-bench airline": "haltaubench_airline"}
for o in ORDER:
    f_ = NR / f"attrib_{TAGS[o]}.json"
    if f_.exists():
        AT[o] = json.loads(f_.read_text())
if AT:
    def cell(base, x, o=None):
        x = list(x)
        if len(x) != 30:
            # attrib.py appends a split only when the baseline's fitted parameters exist for it, in split order; pair
            # the splits that have them (ATLAS's code failed on 2 of the 30 τ-bench splits).
            have = [rep for rep in range(30) if (WORK / f"atlas_work/{TAGS[o]}_r{rep:02d}/ours/irt_item_parameters_combined.csv").exists()]
            if len(have) != len(x): return "--"
            base = [base[rep] for rep in have]
        d = np.array(base) - np.array(x); g = np.random.default_rng(0)
        bs = [g.choice(d, 30).mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
        mark = r"$^{\dagger}$" if lo > 0 else (r"$^{\ast}$" if hi < 0 else "")
        return f"${-d.mean():+.3f}${mark}"
    rows_ = [("fluid_items", r"\fluid's item parameters"), ("atlas_items", r"\atlas's 3PL parameters"),
             ("map", r"\fluid's MAP estimator"), ("randomesque", r"\atlas's randomesque selection"),
             ("fluid_items_map", r"\fluid's parameters and estimator")]
    hdr = []; cols = []
    for o, d in AT.items():
        for K in d["ours"]:
            hdr.append(f"{SHORT[o]} {K}"); cols.append((o, K))
    body = [r"Ours ($\tau$) & " + " & ".join(f"{np.mean(AT[o]['ours'][K]):.3f}" for o, K in cols) + r" \\ \midrule"]
    for v, lab in rows_:
        body.append(lab + " & " + " & ".join(cell(AT[o]["ours"][K], AT[o][v][K], o) for o, K in cols) + r" \\")
    w("attrib.tex", r"""
\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l""" + "c" * len(cols) + r"""}
\toprule
Swapped into our method & """ + " & ".join(hdr) + r""" \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Which component makes the difference.} One component of our method is replaced by the one a baseline uses, fitted on the same split. Headers give the benchmark and the number of tasks. First row: our Kendall $\tau$; other rows: the change in $\tau$, mean over 30 splits. $^{\dagger}$: significantly lower than ours.}
\label{tab:attrib}
\end{table*}
""")

# 实验 6：动态重跑（results/dyn_repeat）
DR = {}
for f_ in glob.glob(str(NR / "dyn_repeat/*.json")):
    for r in json.loads(open(f_).read()):
        DR[r["rep"]] = r
if len(DR) == 30:
    R_ = [DR[k] for k in sorted(DR)]
    ARM = [("uniform", "Uniform reruns, cell mean"), ("uniform+model", "Uniform reruns, model estimate"),
           ("disagree", "Rerun mixed cells first"), ("binom-2PL", "Binomial-2PL allocation"), ("ours", r"\textbf{Ours}")]
    CHs = ["89", "134", "178", "214", "267", "356"]
    g = lambda a, C, k="mae": np.array([r["arms"][a][C][k] for r in R_])
    def sig(a, C):
        d = g("ours", C) - g(a, C); rg = np.random.default_rng(0)
        bs = [rg.choice(d, 30).mean() for _ in range(2000)]; return np.percentile(bs, 97.5) < 0
    body = []
    for a, lab in ARM:
        cells = []
        for C in CHs:
            v = g(a, C).mean() * 100
            x = f"{v:.2f}"
            if a == "ours": x = rf"\textbf{{{x}}}"
            elif C != "89" and sig(a, C): x += r"$^{\dagger}$"
            cells.append(x)
        body.append(lab + " & " + " & ".join(cells) + r" \\")
    tau_row = r"Kendall $\tau$, ours / uniform & " + " & ".join(f"{g('ours', C, 'tau').mean():.3f} / {g('uniform', C, 'tau').mean():.3f}" for C in CHs) + r" \\"
    cp_row = r"Close pairs ordered, ours / uniform & " + " & ".join(f"{np.nanmean(g('ours', C, 'close_pair')):.2f} / {np.nanmean(g('uniform', C, 'close_pair')):.2f}" for C in CHs) + r" \\"
    cov_row = r"Coverage of our 90\% interval & " + " & ".join(f"{np.mean([r['coverage90'][C] for r in R_]):.2f}" for C in CHs) + r" \\"
    w("reruns_alloc.tex", r"""
\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
Runs per test agent (official protocol: 445) & 89 & 134 & 178 & 214 & 267 & 356 \\
\midrule
""" + "\n".join(body) + r"""
\midrule
""" + tau_row + "\n" + cp_row + "\n" + cov_row + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Deciding reruns on Terminal-Bench 2.0.} Every method first runs all 89 tasks once and then spends the same number of further runs, each returning one archived attempt drawn without replacement. Upper block: mean absolute error of the official score, $\times100$, over 30 splits; $^{\dagger}$: significantly above ours. Close pairs: test agents whose official scores differ by less than 0.03.}
\label{tab:reruns_alloc}
\end{table*}
""")

# 实验 7：校准后预测没做过的题（predict_unseen.py）
PU = {}
CMN = {}    # S2: the same predictions scored on the tasks that neither method administered (predict_unseen_v14)
for o in ORDER:
    f_ = NR / f"predict_unseen_v12_{TAGS[o]}.json"
    if not f_.exists():
        f_ = NR / f"predict_unseen_{TAGS[o]}.json"
    if f_.exists():
        PU[o] = json.loads(f_.read_text())["per_split"]
    f14 = NR / f"predict_unseen_v14_{TAGS[o]}.json"
    if f14.exists():
        d14 = json.loads(f14.read_text())
        if d14.get("common"):
            CMN[o] = d14["common"]
if PU:
    PU = {o: PU[o] for o in ORDER_A + ["Terminal-Bench 2.0"] if o in PU}
    MS = [("ours", r"\textbf{Ours}"), ("fluid", r"\fluid"), ("task-rate", "Task pass rate"), ("agent-rate", "Agent pass rate")]
    def sg(o, K, m, k, src=None):
        src = PU[o][K] if src is None else src
        a = np.array([x[k] for x in src["ours"]]); b = np.array([x[k] for x in src[m]])
        d = a - b; rg = np.random.default_rng(0); bs = [rg.choice(d, len(d)).mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        better = (lo > 0) if k in ("acc", "auc") else (hi < 0)
        worse = (hi < 0) if k in ("acc", "auc") else (lo > 0)
        return r"$^{\dagger}$" if better else (r"$^{\ast}$" if worse else "")
    body = []
    for o in PU:
        for K in PU[o]:
            cells = []
            for m, lab in MS:
                v = {k: np.nanmean([x[k] for x in PU[o][K][m]]) for k in ("acc", "auc", "brier")}
                cells.append(" / ".join(f"{v[k]:.3f}" + ("" if m == "ours" else sg(o, K, m, k)) for k in ("acc", "auc", "brier")))
            c = CMN.get(o, {}).get(K)
            if c:
                cm = lambda m, k: np.nanmean([x[k] for x in c[m]])
                cells.append(f"{cm('ours','auc'):.3f} / {cm('fluid','auc'):.3f}" + sg(o, K, "fluid", "auc", c))
                cells.append(f"{cm('ours','brier'):.3f} / {cm('fluid','brier'):.3f}" + sg(o, K, "fluid", "brier", c))
            else:
                cells += ["--", "--"]
            body.append((SHORT[o] if K == list(PU[o])[0] else "") + f" & {K} & " + " & ".join(cells) + r" \\")
    w("unseen.tex", r"""
\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrcccccc}
\toprule
& & \multicolumn{4}{c}{Tasks the method did not run: accuracy / AUC / Brier} & \multicolumn{2}{c}{Tasks neither ran: ours / \fluid} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-8}
Benchmark & Tasks run & \textbf{Ours} & \fluid & Task pass rate & Agent pass rate & AUC & Brier \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Predicting whether a test agent solves each task it has not run}, after a tenth or a fifth of the bank; 30 splits. Columns 3--6: each method on the tasks it did not run; last two: ours and \fluid\ on the tasks neither ran. $^{\dagger}$/$^{\ast}$: significantly worse/better than ours.}
\label{tab:unseen}
\end{table*}
""")

# ===== 两部分结构：A = 每格一次（Verified、Lite、CORE、τ-bench），B = 有重复（TB 2.0）=====
ORDER_A = ["SWE-bench Verified", "SWE-bench Lite", "CORE-bench Hard", "τ-bench airline"]
if ST:
    bsA = [b for o in ORDER_A for b in ST if b["bench"] == o]
    head = " & ".join(rf"{SHORT[b['bench']]} ({b['cells']['0.1']['K']})" for b in bsA)
    body = []
    for m in METH:
        cells = []
        for b in bsA:
            c = b["cells"]["0.1"]; vals = {k: v["mean"] for k, v in c.items() if isinstance(v, dict)}
            if m not in vals:
                cells.append("--"); continue
            x = f"{vals[m]:.3f}"; rank = sorted(vals.values(), reverse=True)
            if vals[m] == rank[0]: x = rf"\textbf{{{x}}}"
            elif vals[m] == rank[1]: x = rf"\underline{{{x}}}"
            v = c[m]
            if "diff" in v and v["lo"] > 0: x += r"$^{\dagger}$"
            if "diff" in v and v["hi"] < 0: x += r"$^{\ast}$"
            cells.append(x)
        body.append(DISP[m] + " & " + " & ".join(cells) + r" \\")
    w("budget10.tex", r"""
\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
Method & """ + head + r""" \\
\midrule
""" + "\n".join(body[:-1]) + "\n\\midrule\n" + body[-1] + r"""
\bottomrule
\end{tabular}
\caption{Every method runs 10\% of the bank (number of tasks in parentheses). Kendall $\tau$ with the official
ranking, mean over 30 agent splits. Bold: best; underline: second. $^{\dagger}$: significantly below ours (paired 95\%
bootstrap interval over splits); no baseline is significantly above ours. --: run not finished. \atlas's $\tau$-bench
cell uses the 28 splits on which its released code runs.}
\label{tab:budget10}
\end{table}
""")
    # 实验 1 的全预算表只放 A 部分
    fb_table_A = fb_table
    ORDER_SAVE = ORDER[:]
    ORDER[:] = ORDER_A
    fb_table((0.10, 0.20, 0.30, 0.50), "fixed_budget_full.tex", "tab:fixed_budget_full",
             r"\textbf{Kendall $\tau$ at a fixed budget}, as a share of the benchmark, on the single-attempt benchmarks; mean over 30 splits. Rankings are by estimated ability, as in the baselines' papers. Bold: best; underline: second. $^{\dagger}$/$^{\ast}$: significantly below/above ours.")
    ORDER[:] = ORDER_SAVE

# 更少的题达到 baseline 10% / 20% 的效果（match10.py 输出 match10.json、match20.json；中位校准）
MM = {}
for fr, fn in (("10", "match10.json"), ("20", "match20.json")):
    if (NR / fn).exists():
        MM[fr] = {r["bench"]: r for r in json.loads((NR / fn).read_text())}
if MM:
    bsA = [o for o in ORDER_A if all(o in MM[f] for f in MM)]
    head1 = " & ".join(r"\multicolumn{%d}{c}{%s}" % (len(MM), SHORT[o]) for o in bsA)
    head2 = " & ".join(" & ".join("%s\\%% (%d)" % (f, MM[f][o]["K10"]) for f in MM) for o in bsA)
    body = []
    for bl, lab in (("Random（通过率）", "Random"), ("Random（IRT 能力）", "Random + IRT"), ("Fluid", r"\fluid"), ("ATLAS", r"\atlas")):
        cells = []
        for o in bsA:
            for f in MM:
                d = MM[f][o]["match"].get(bl)
                if not d:
                    cells.append("--"); continue
                x = d["中位校准"]
                mark = r"$^{+}$" if x["lo"] > 0 else (r"$^{-}$" if x["hi"] < 0 else "")
                cells.append("%.0f\\%%%s" % (100 * x["items"] / MM[f][o]["K10"], mark))
        body.append(lab + " & " + " & ".join(cells) + r" \\")
    tex = (r"\begin{table}[t]" "\n" r"\centering\small" "\n" r"\setlength{\tabcolsep}{3.5pt}" "\n"
           r"\begin{tabular}{l" + "c" * (len(bsA) * len(MM)) + "}\n" r"\toprule" "\n"
           " & " + head1 + r" \\" "\n" "Target: baseline at & " + head2 + r" \\" "\n" r"\midrule" "\n"
           + "\n".join(body) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"
           r"\caption{\textbf{Share of a baseline's budget our method needs to match its mean Kendall $\tau$} at a tenth or a fifth of the benchmark, the baseline's task count in parentheses. Our budget is fixed by the certificate from training agents only. $^{+}$/$^{-}$: our $\tau$ is significantly higher/lower; unmarked: not significant.}" "\n" r"\label{tab:fewer_tasks}" "\n" r"\end{table}" "\n")
    w("fewer_tasks.tex", tex)

# B 部分：有重复的 benchmark，按运行次数比（repeated_compare.py）
RCF = NR / "repeated_compare.json"
if RCF.exists():
    RC = json.loads(RCF.read_text())
    RUNS = ["9", "18", "27", "45", "89", "134", "178", "267", "356", "445"]
    ROWS = [("Random ×1", "Random, once per task"), ("Fluid ×1", r"\fluid, once per task"),
            ("ATLAS ×1", r"\atlas, once per task"), ("Random ×5", "Random, five runs per task"),
            ("Fluid ×5", r"\fluid, five runs per task"), ("ATLAS ×5", r"\atlas, five runs per task"),
            ("Random ×5, mean", "Random, five runs per task, mean pass rate"),
            ("All 89 tasks, uniform reruns", "All tasks, uniform reruns (protocol family)"),
            ("Ours ×1", r"Ours, once per task"), ("Ours ×5", r"Ours, five runs per task"), ("Ours, dynamic reruns", r"\textbf{Ours, deciding reruns}")]
    colbest = {}
    for R in RUNS:
        vals = [RC[k][R] for k, _ in ROWS if k in RC and R in RC[k]]
        colbest[R] = max(vals) if vals else None
    body = []
    for k, lab in ROWS:
        cells = []
        for R in RUNS:
            if k not in RC or R not in RC[k]:
                cells.append("--" if (k.endswith("×1") and int(R) > 89) or (k.startswith("Ours, dyn") or k.startswith("All 89")) and int(R) < 89 else ("" if True else ""))
                continue
            v = RC[k][R]; x = "%.3f" % v
            if colbest[R] is not None and abs(v - colbest[R]) < 5e-4: x = r"\textbf{" + x + "}"
            cells.append(x)
        body.append(lab + " & " + " & ".join(cells) + r" \\")
        if k in ("ATLAS ×1", "ATLAS ×5", "Random ×5, mean", "All 89 tasks, uniform reruns"):
            body.append(r"\midrule")
    tex = (r"\begin{table*}[t]" "\n" r"\centering\small" "\n" r"\setlength{\tabcolsep}{3.5pt}" "\n"
           r"\begin{tabular}{l" + "c" * len(RUNS) + "}\n" r"\toprule" "\n"
           r"Runs per test agent & " + " & ".join(RUNS) + r" \\" "\n" r"\midrule" "\n" + "\n".join(body) + "\n"
           r"\bottomrule" "\n" r"\end{tabular}" "\n"
           r"\caption{Terminal-Bench 2.0: Kendall $\tau$ with the official ranking against the number of runs per test agent, mean over "
           r"30 agent splits; the official protocol uses 445 runs. A run returns one archived attempt of the cell. Baselines run "
           r"their released code, which accepts one binary outcome per task: once per task, each selected task is run once; five "
           r"runs per task, each selected task is run five times and reduced to its majority outcome; mean pass rate, the five attempts are passed as a pass rate, which only the random subset's released code accepts (\fluid's engine rejects non-binary responses and \atlas's test uses a dichotomous model). Bold: best in the column. "
           r"Empty cell: budget not reachable in that mode or run not finished.}" "\n" r"\label{tab:runs}" "\n" r"\end{table*}" "\n")
    w("runs.tex", tex)

# 训练集压缩（compress.py + eval_compress.py）与收缩敏感性（sens_shrink.py）
CS = NR / "compress_summary.json"
if CS.exists():
    CSd = json.loads(CS.read_text())
    TG = {"SWE-bench Verified": "indep_verified", "SWE-bench Lite": "indep_lite", "CORE-bench Hard": "halcorebench_hard",
          "τ-bench airline": "haltaubench_airline", "Terminal-Bench 2.0": "tb2"}
    body = []
    for o in ["SWE-bench Verified", "SWE-bench Lite", "CORE-bench Hard", "τ-bench airline", "Terminal-Bench 2.0"]:
        t = TG[o]
        if t not in CSd: continue
        raw = json.loads((NR / f"compress_{t}.json").read_text())
        K = str(raw["Ks"][1]); full = str(raw["n_cal"])
        mae = lambda m: np.mean([x["mae"] for x in raw["res"][str(m)][K]])
        cells = [f"{100*mae(m):.2f}" if str(m) in raw["res"] else "--" for m in (5, 10, 15, 20, 30)]
        body.append(f"{SHORT[o]} & {full} & {K} & " + " & ".join(cells) + f" & {100*mae(full):.2f} & {CSd[t][K]['lower_bound_m']} \\\\")
    w("compress.tex", r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lrrcccccc r}
\toprule
 & All & Tasks & \multicolumn{6}{c}{Score error ($\times100$) with $m$ training agents} & \\
Benchmark & agents & run & $m{=}5$ & 10 & 15 & 20 & 30 & all & $m^*$ \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{How many training agents the method needs}, at a tenth of the bank. Test agents are those of the main protocol; training agents are the first $m$ of the same random order. $m^*$: the smallest $m$ such that it and every larger $m$ stay within 0.5 percentage points of the full pool.}
\label{tab:compress}
\end{table}
""")
SSN = {o: NR / f"sens_shrink_{t}.json" for o, t in [("SWE-bench Verified", "indep_verified"), ("SWE-bench Lite", "indep_lite"),
       ("CORE-bench Hard", "halcorebench_hard"), ("τ-bench airline", "haltaubench_airline"), ("Terminal-Bench 2.0", "tb2")]}
if all(f.exists() for f in SSN.values()):
    keys = [("noclip|0.0", r"$\lambda{=}0$, no cap"), ("clip|0.0", r"$\lambda{=}0$"), ("clip|1.0", r"$\lambda{=}1$"), ("clip|3.0", r"$\lambda{=}3$"),
            ("clip|10.0", r"$\lambda{=}10$ (default)"), ("clip|30.0", r"$\lambda{=}30$"), ("clip|100.0", r"$\lambda{=}100$")]
    hdr = []; cols = []
    for o, f in SSN.items():
        d = json.loads(f.read_text()); K = str(d["Ks"][1]); hdr.append(f"{SHORT[o]} {K}"); cols.append((d, K))
    body = [r"\fluid & " + " & ".join(f"{np.mean(d['fluid'][K]):.3f}" for d, K in cols) + r" \\ \midrule"]
    for k, lab in keys:
        cells = []
        for d, K in cols:
            if k not in d["res"]: cells.append("--"); continue
            v = np.array([x["tau"] for x in d["res"][k][K]]); fl = np.array(d["fluid"][K]); dd = v - fl
            g = np.random.default_rng(0); bs = [g.choice(dd, 30).mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
            cells.append(f"{v.mean():.3f}" + (r"$^{+}$" if lo > 0 else (r"$^{-}$" if hi < 0 else "")))
        body.append(lab + " & " + " & ".join(cells) + r" \\")
    w("sens_shrink.tex", r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l""" + "c" * len(cols) + r"""}
\toprule
Discrimination penalty & """ + " & ".join(hdr) + r""" \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Sensitivity to the strength $\lambda$ of the penalty that pulls discriminations toward 1}, at a fifth of the bank, task counts after the benchmark name. Discriminations are capped to $[0.4,2.5]$ except in the first row. Kendall $\tau$, mean over 30 splits; $^{+}$/$^{-}$: significantly above/below \fluid.}
\label{tab:sens_shrink}
\end{table}
""")

# 主指标：预测全题库通过率（score_compare.py；ATLAS 的 p-IRT 由 atlas_pirt.py 另读）
SCF = NR / "score_compare.json"
if SCF.exists():
    SC = json.loads(SCF.read_text())
    # ATLAS p-IRT（官方 04）：读各划分的 pirt.json
    TGA = {"SWE-bench Verified": "indep_verified", "SWE-bench Lite": "indep_lite", "CORE-bench Hard": "halcorebench_hard",
           "τ-bench airline": "haltaubench_airline", "Terminal-Bench 2.0": "tb2"}
    def atlas_mae(o, K):
        v = []
        for rep in range(30):
            f = WORK / f"atlas_work/{TGA[o]}_r{rep:02d}/pirt.json"
            if not f.exists():
                v.append(np.nan); continue
            d = json.loads(f.read_text())["K"].get(str(K))
            v.append(np.mean(np.abs(np.array(d["pred"]) - np.array(d["truth"]))) if d else np.nan)
        v = np.array(v)
        return v if np.isfinite(v).sum() >= 28 else None       # τ-bench 上 ATLAS 官方代码有 2 次划分失败
    def ours_split(o, K):
        f = NR / f"score_pred_v12/{TGA[o]}.json"; d = json.loads(f.read_text())
        return np.array([np.mean(np.abs(np.array(r["K"][str(K)]["mix"]) - np.array(r["truth"]))) for r in d["rows"]])
    bsA = [o for o in ORDER_A + ["Terminal-Bench 2.0"] if o in SC]
    cols = []
    for o in bsA:
        Ks = list(SC[o]["cells"].keys())
        N = SC[o]["N"]
        for K in Ks:
            if abs(int(K) - round(0.1 * N)) <= 1 or abs(int(K) - round(0.2 * N)) <= 1:
                cols.append((o, K))
    # (bench, K) -> method -> formatted cell.  Written as score10.tex further down, together with the two static-panel
    # baselines (CTT panel, tinyBenchmarks) that used to have a table of their own.
    S10 = {}
    for o, K in cols:
        c = SC[o]["cells"][K]; S10[(o, K)] = {}
        for m in ("Random", "ATLAS", "Ours"):
            if m == "ATLAS":
                v = atlas_mae(o, K)
                if v is None: S10[(o, K)][m] = "--"; continue
                d = ours_split(o, K) - v; d = d[np.isfinite(d)]; g = np.random.default_rng(0); bs = [g.choice(d, len(d)).mean() for _ in range(2000)]
                lo, hi = np.percentile(bs, [2.5, 97.5]); x = {"mae": np.nanmean(v), "lo": lo, "hi": hi}
            elif m not in c:
                S10[(o, K)][m] = "--"; continue
            else:
                x = c[m]
            s = f"{100*x['mae']:.2f}"
            if m != "Ours" and x["hi"] < 0: s += r"$^{\dagger}$"
            elif m != "Ours" and x["lo"] > 0: s += r"$^{\ast}$"
            S10[(o, K)][m] = s

# 附录：分数预测全部预算（含低于 4 道题的预算）
if SCF.exists():
    rows = []
    for o in ORDER_A:
        if o not in SC: continue
        for K, c in SC[o]["cells"].items():
            cells = [f"{100*c['Ours']['mae']:.2f}"]
            for m in ("Random",):
                if m in c:
                    x = c[m]; mk = r"$^{\dagger}$" if x["hi"] < 0 else (r"$^{\ast}$" if x["lo"] > 0 else "")
                    cells.append(f"{100*x['mae']:.2f}{mk}")
                else:
                    cells.append("--")
            flag = r" (below floor)" if int(K) < 4 else ""
            rows.append(f"{SHORT[o]} & {K}{flag} & " + " & ".join(cells) + r" \\")
    w("score_full.tex", r"""\begin{table}[h]
\centering\small
\begin{tabular}{llcc}
\toprule
Benchmark & Tasks run & Ours & Random \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Error of the predicted full-bank pass rate}, percentage points, at every budget from a twentieth to half the bank, including budgets below the four-task floor of the main text. $^{\dagger}$/$^{\ast}$: significantly worse/better than ours.}
\label{tab:score_full}
\end{table}
""")

# 三分类：必过 / 必挂 / 可能过（tri_pred.py）
TRR = {}
for f_ in glob.glob(str(NR / "tri_pred/*.json")):
    for r in json.loads(open(f_).read()):
        TRR[r["rep"]] = r
if len(TRR) == 30 and RERUN is not None:
    # tab:reruns = next-attempt prediction (repeat_irt) + three-outcome classification (tri_pred), one table
    R3 = [TRR[k] for k in sorted(TRR)]
    m3 = lambda k, f: np.mean([r[k][f] for r in R3])
    sh = lambda k: " & ".join(f"{100*x:.1f}" for x in np.mean([r[k]["pred_share"] for r in R3], 0))
    obs = np.mean([r["repeat-IRT"]["obs_share"] for r in R3], 0)
    d3 = np.array([r["repeat-IRT"]["logloss"] - r["binomial-2PL"]["logloss"] for r in R3])
    M, d2 = RERUN["mean"], RERUN["d"]
    rows = [r"Observed & " + f"{M('empirical','p2_given_pass'):.3f} & {M('empirical','p2_given_fail'):.3f} & -- & -- & -- & "
            + " & ".join(f"{100*x:.1f}" for x in obs) + r" \\ \midrule",
            r"Task's historical frequencies & -- & -- & " + f"${M('task-rate','ll_per_run'):.3f}$ & {m3('task-frequency','logloss'):.3f} & "
            f"{100*m3('task-frequency','acc'):.1f} & " + sh("task-frequency") + r" \\",
            r"Binomial 2PL (independent attempts) & " + f"{M('2PL-indep','p2_given_pass'):.3f} & {M('2PL-indep','p2_given_fail'):.3f} & "
            f"${M('2PL-indep','ll_per_run'):.3f}$ & {m3('binomial-2PL','logloss'):.3f} & {100*m3('binomial-2PL','acc'):.1f} & " + sh("binomial-2PL") + r" \\",
            r"\textbf{Repeat-aware IRT (ours)} & " + f"\\textbf{{{M('repeat-IRT','p2_given_pass'):.3f}}} & \\textbf{{{M('repeat-IRT','p2_given_fail'):.3f}}} & "
            f"$\\mathbf{{{M('repeat-IRT','ll_per_run'):.3f}}}$ & \\textbf{{{m3('repeat-IRT','logloss'):.3f}}} & \\textbf{{{100*m3('repeat-IRT','acc'):.1f}}} & "
            + sh("repeat-IRT") + r" \\"]
    w("reruns.tex", r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccccc}
\toprule
& \multicolumn{3}{c}{Next attempt of a cell run once} & \multicolumn{5}{c}{Cell not run: always pass / always fail / mixed} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-9}
& $\Pr(\text{pass}\mid\text{passed})$ & $\Pr(\text{pass}\mid\text{failed})$ & Log-lik.\ per attempt & Log loss & Accuracy (\%) & \multicolumn{3}{c}{Predicted share (\%)} \\
& & & & & & pass & fail & mixed \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Predicting repeated attempts on Terminal-Bench 2.0}, mean over 30 splits. Left: a test agent runs each of the 89 tasks once and each model predicts the remaining archived attempts of every cell. Right: the agent runs every other task once and each model classifies the unrun cell. --: not defined for that row.}
\label{tab:reruns}
\end{table}
""")

# 达到目标排名准确度所需题数（tasks_to_target.py）
SIG = NR / "sig_table.json"
TTF = NR / "tasks_to_target.json"
if (NR / "tasks_to_target_score.json").exists():      # 2026-09-13: our curve ranks by the predicted full-bank score
    TTF = NR / "tasks_to_target_score.json"
if TTF.exists():
    TT = json.loads(TTF.read_text())
    ALL_METHS = ("Random", "Fluid", "ATLAS", "Ours")

    def ttt_rows(benches, targets=("0.8", "0.85", "0.9", "0.95"), METHS=ALL_METHS):
        rows = []
        for b in benches:
            if b not in TT: continue
            for t in targets:
                vals = {m: TT[b][m][t] for m in METHS if m in TT[b] and t in TT[b][m]}
                if not vals: continue
                fin = [v[0] for v in vals.values() if v[0] == v[0]]
                best = min(fin) if fin else None
                cells = []
                for m in METHS:
                    if m not in vals: cells.append("--"); continue
                    pt, lo, hi, _ = vals[m]
                    sig = m != "Ours" and TT[b].get("paired", {}).get(m, {}).get(t, [0])[0] > 0
                    dg = r"$^\dagger$" if sig else ""
                    if pt != pt: cells.append(r"n.r." + dg); continue
                    cens = (m != "Ours" and lo == lo and hi == hi and abs(hi - lo) < 1e-6)
                    # ± half the width of the 95% interval; an interval censored at n.r. keeps the bracket form
                    iv = "" if not (lo == lo and hi == hi) else ((f" [{lo:.0f}, n.r.]") if hi == float("inf") else f" $\\pm$ {(hi - lo) / 2:.0f}")
                    # a cell already met at the smallest budget of the method's grid carries no test: its true count is unknown below it
                    s_ = (r"$\leq$ " if cens else "") + f"{pt:.0f}" + ("" if cens else iv) + ("" if cens else dg)
                    if best is not None and abs(pt - best) < 1e-9: s_ = r"\textbf{" + s_ + "}"
                    cells.append(s_)
                rows.append((b.replace("τ", r"$\tau$") if t == targets[0] else "") + f" & $\\tau \\geq {t}$ & " + " & ".join(cells) + r" \\")
            rows.append(r"\midrule")
        return rows[:-1]
    def head_for(METHS):
        cols = {"Random": "Random", "Fluid": r"\fluid", "ATLAS": r"\atlas", "Ours": r"\method"}
        return (r"\begin{tabular}{ll" + "c" * len(METHS) + r"""}
\toprule
Benchmark & Target & """ + " & ".join(cols[m] for m in METHS) + r""" \\
\midrule
""")
    def ttt_table(benches, name, label, caption, targets=("0.8", "0.85", "0.9", "0.95"), METHS=ALL_METHS):
        w(name, r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
""" + head_for(METHS) + "\n".join(ttt_rows(benches, targets, METHS)) + r"""
\bottomrule
\end{tabular}
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\end{table}
""")
    cap = (r"\textbf{Tasks per test agent needed to reach a target ranking quality.} First budget at which each method's "
           r"mean Kendall $\tau$ over the 30 splits reaches the target, interpolated between budgets. $\pm$: half the width "
           r"of the 95\% interval from resampling splits; bold: fewest; n.r.: the mean curve never reaches the target on "
           r"the whole benchmark; $^\dagger$: \method\ needs significantly fewer tasks. The target is the official full-benchmark "
           r"pass-rate order.")
    BENCH4 = ["SWE-bench Verified", "SWE-bench Lite", "CORE-bench Hard", "τ-bench airline", "Terminal-Bench 2.0"]
    # ttt.tex and ttt_full.tex are written by ttt_unified_table.py (every method ranked by its predicted pass rate);
    # the two calls below keep the old ability-ranked version under other names so nothing in the paper is overwritten.
    ttt_table(BENCH4, "ttt_released_output.tex", "tab:ttt_released_output", cap,
              targets=("0.9", "0.95"), METHS=("Fluid", "ATLAS", "Ours"))
    ttt_table(BENCH4, "ttt_full_released_output.tex", "tab:ttt_full_released_output",
              r"\textbf{Tasks needed to reach a target ranking quality, all four targets.} Columns and marks as in the "
              r"two-target version.")
    TTT_TIME = ttt_rows(["Verified (time split)", "Lite (time split)", "TB 2.0 (time split)"])   # written into time_targets.tex below
    TTT_CAP = cap
    TTT_HEADFN, TTT_ALL = head_for, ALL_METHS      # the time-split table below is written outside this block

# 达到分数误差目标所需题数（tasks_to_score.py）
TSF = NR / "tasks_to_score.json"
if TSF.exists():
    TS = json.loads(TSF.read_text())
    TIME = [b for b in TS if "time split" in b]
    OMITTED = []     # (bench, target) rows on which no method reaches the target; stated in the caption instead
    def tts_rows(keys):
      rows = []
      for b in keys:
        v = TS[b]; first = True
        for t in ("0.04", "0.03", "0.02"):
            cells = []
            fin = [v[m][t][0] for m in ("Random", "ATLAS", "Ours") if m in v and v[m][t][0] == v[m][t][0]]
            best = min(fin) if fin else None
            for m in ("Random", "ATLAS", "Ours"):
                if m not in v:
                    cells.append("--"); continue
                pt, lo, hi, _ = v[m][t]
                sig = m != "Ours" and v.get("paired", {}).get(m, {}).get(t, [0])[0] > 0
                dg = r"$^\dagger$" if sig else ""
                if pt != pt:
                    cells.append("n.r." + dg); continue
                cens = (m != "Ours" and lo == lo and hi == hi and abs(hi - lo) < 1e-6)
                iv_ = "" if not (lo == lo and hi == hi) else (" [%.0f, n.r.]" % lo if hi == float("inf") else " $\\pm$ %.0f" % ((hi - lo) / 2))
                s_ = (r"$\leq$ " if cens else "") + f"{pt:.0f}" + ("" if cens else iv_) + dg
                if best is not None and abs(pt - best) < 1e-9:
                    s_ = r"\textbf{" + s_ + "}"
                cells.append(s_)
            if all(c.startswith("n.r.") for c in cells):
                OMITTED.append((b, t)); continue
            rows.append((b.replace("τ", r"$\tau$") if first else "") + f" & error $\\leq {float(t)*100:.0f}$ & " + " & ".join(cells) + r" \\")
            first = False
        rows.append(r"\midrule")
      return rows[:-1]
    TTS_HEAD = r"""\begin{tabular}{llccc}
\toprule
Benchmark & Target & Random & \atlas & \method \\
\midrule
"""
    TTS_CAP = (r"\textbf{Tasks per test agent needed to bring the score error below 4, 3 and 2 percentage points.} Read off "
               r"each method's mean curve over the 30 splits and interpolated between budgets; brackets are 95\% intervals "
               r"from resampling splits. Bold: fewest. n.r.: the mean curve stays above the target at every budget the method was run at, the whole benchmark for ours and half of it for the random subset and \atlas. "
               r"$^{\dagger}$: ours needs significantly fewer tasks. A baseline entry written $\leq K$ already meets the "
               r"target at the smallest budget its released code exposes and carries no interval. ")
    rows_r = tts_rows([b for b in TS if b not in TIME])
    om = "; ".join(f"{b.replace('τ', '$\\tau$')} at {float(t)*100:.0f} points" for b, t in OMITTED if "time split" not in b)
    w("tts.tex", r"""\begin{table}[t]
\centering\small
""" + TTS_HEAD + "\n".join(rows_r) + r"""
\bottomrule
\end{tabular}
\caption{""" + TTS_CAP + (f"Rows on which no method reaches the target are omitted ({om}). " if om else "") +
          r"""On Terminal-Bench 2.0 every method, ours included, consumes the five recorded attempts of an administered
task through its majority label, so the comparison in tasks is matched.}
\label{tab:tts}
\end{table}
""")
    # Time splits: the ranking targets (from tasks_to_target) and the score-error targets (from tasks_to_score) in one table
    if "TTT_TIME" in dir():
        rows_t = tts_rows(TIME)
        om_t = "; ".join(f"{b.replace('τ', '$\\tau$')} at {float(t)*100:.0f} points" for b, t in OMITTED if "time split" in b)
        w("time_targets.tex", r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
""" + TTT_HEADFN(TTT_ALL) + "\n".join(TTT_TIME) + r"""
\bottomrule
\end{tabular}

\medskip
""" + TTS_HEAD + "\n".join(rows_t) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Tasks per test agent under time splits}, six cutoffs. Top: to reach a target Kendall $\tau$; bottom: to bring the score error below a target. $\pm$: half-width of the 95\% interval over cutoffs; bold: fewest; n.r.: not reached; $^{\dagger}$: ours needs significantly fewer.}
\label{tab:time_targets}
\end{table}
""")

# 排行榜自身的重跑一致性（noise_ceiling.py）
NCF = NR / "noise_ceiling.json"
if NCF.exists():
    NC = json.loads(NCF.read_text())
    rows = [f"{k} & {v['n_agents']} & {v['n_tasks']} & " + " & ".join(
        f"{v[m]['tau']:.3f} & {v[m]['mae']*100:.2f}" for m in ("1v1", "2v2", "5vboot")) + r" \\" for k, v in NC.items()]
    w("ceiling.tex", r"""\begin{table}[t]
\centering\small
\begin{tabular}{lcccccccc}
\toprule
& & & \multicolumn{2}{c}{One attempt each} & \multicolumn{2}{c}{Two attempts each} & \multicolumn{2}{c}{Official protocol} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Release & Agents & Tasks & $\tau$ & Error & $\tau$ & Error & $\tau$ & Error \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{How much precision the leaderboard itself has. Every task of every agent is run five times, so the attempts can
be split into two disjoint evaluations of the whole bank. One attempt each: two evaluations that run every task once.
Two attempts each: two evaluations that run every task twice. Official protocol: the published five-attempt score against
a bootstrap resample of the same attempts. Each cell gives the Kendall $\tau$ between the two evaluations and the mean
absolute difference in full-bank pass rate, in percentage points, over 200 draws.}
\label{tab:ceiling}
\end{table}
""")

# 失配检测（E2）跨设定汇总（gate_summary.py）
GSF = NR / "gate_summary.json"
if GSF.exists():
    GS = json.loads(GSF.read_text())
    body = []
    for label, rec in GS.items():
        Cs = [str(c) for c in rec["budgets"]]
        pick = [Cs[1], Cs[3], Cs[-1]]
        cells = []
        for C in pick:
            c = rec["cells"][C]
            g = f"{c['gated']*100:.2f}"
            if c["gu"][1] < 0:
                g = r"\textbf{" + g + "}"
            cells.append(f"{int(C)} & {c['uniform']*100:.2f} & {c['ours']*100:.2f} & " + g)
        for i, cell in enumerate(cells):
            body.append((label if i == 0 else "") + f" & {cell} " + r"\\")
        body.append(r"\midrule")
    w("gate.tex", r"""\begin{table}[t]
\centering\small
\begin{tabular}{llccc}
\toprule
Setting & Runs & Uniform reruns & Deciding reruns & With the check \\
\midrule
""" + "\n".join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Score error when the item parameters may not fit the test agents}, in percentage points. With the check, an agent whose first pass is unlikely under the model falls back to spending half of each batch uniformly. Terminal-Bench 2.1 with items from 2.0 is the case where the release changed under the model. Bold: significantly below uniform reruns.}
\label{tab:gate}
\end{table}
""")

# 固定 10% 合不合适：各 benchmark 达到同一精度所需的题量占比
if TTF.exists() and TSF.exists() and SIG.exists():
    TT2 = json.loads(TTF.read_text()); TS2 = json.loads(TSF.read_text())
    NB = {"SWE-bench Verified": 500, "SWE-bench Lite": 300, "CORE-bench Hard": 45, "τ-bench airline": 50}
    sig = {d["bench"]: d for d in json.loads(SIG.read_text())}
    body = []
    for b, n in NB.items():
        k10 = max(2, round(.1 * n))
        tau10 = sig.get(b, {}).get("cells", {}).get("0.1", {}).get("Ours", {}).get("mean")
        kt = TT2.get(b, {}).get("Ours", {}).get("0.85", [float("nan")])[0]
        ks = TS2.get(b, {}).get("Ours", {}).get("0.03", [float("nan")])[0]
        body.append(f"{b.replace('τ', r'$\tau$')} & {n} & {k10} & " + (f"{tau10:.3f}" if tau10 else "--") +
                    f" & {kt:.0f} ({kt/n*100:.0f}\\%) & {ks:.0f} ({ks/n*100:.0f}\\%)" + r" \\")
    w("share.tex", r"""\begin{table}[t]
\centering\small
\begin{tabular}{lccccc}
\toprule
& & \multicolumn{2}{c}{A fixed 10\% of the benchmark} & \multicolumn{2}{c}{Tasks our method needs for} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Benchmark & Tasks & Tasks & $\tau$ reached & $\tau=0.85$ & error $\le 3$ points \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{A fixed share of the bank is the wrong unit. The same ranking quality costs 3\% of SWE-bench Verified and 63\%
of $\tau$-bench airline. Ten percent is three times more than Verified needs and six times less than $\tau$-bench needs,
which is why every method ranks poorly there at that budget. The last two columns read our method's mean curves over the
30 splits, as in Tables~\ref{tab:ttt} and~\ref{tab:tts}.}
\label{tab:share}
\end{table}
""")

# 校准 agent 数量对"需要多少题"的影响（tasks_vs_m.py）
TVM = NR / "tasks_vs_m_summary.json"
if TVM.exists():
    V = json.loads(TVM.read_text())
    ms = ["5", "10", "20", "40", "80", "all"]
    body = []
    for b, rec in V.items():
        for lab, key in (("$\\tau=0.85$", "tau85"), ("error $\\le 3$ points", "mae3")):
            cells = []
            for m in ms:
                v = rec.get(m, {}).get(key)
                cells.append("n.r." if v is None or v != v else f"{v:.0f}")
            body.append((b if key == "tau85" else "") + f" & {lab} & " + " & ".join(cells) + r" \\")
        body.append(r"\midrule")
    w("poolsize.tex", r"""\begin{table}[t]
\centering\small
\begin{tabular}{llcccccc}
\toprule
& & \multicolumn{6}{c}{Tasks needed with $m$ training agents} \\
\cmidrule(lr){3-8}
Benchmark & Target & 5 & 10 & 20 & 40 & 80 & all \\
\midrule
""" + "\n".join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{How many training agents a leaderboard needs before the method pays off.} The benchmark, the splits and the test agents are fixed; only the training pool changes, taking the first $m$ agents of the same order. n.r.: the mean curve does not reach the target within the 150 tasks this experiment administers.}
\label{tab:poolsize}
\end{table}
""")


# 部件裁决汇总表（手写内容，数字来自本文各表）
w("components.tex", r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{llll}
\toprule
Choice & Options we compared & Effect & Verdict \\
\midrule
C1 Item estimator & JML, MML, baselines' released fits & up to $-0.10$ $\tau$ & decisive \\
C2 Shrinkage & none, fixed, chosen per pool & ECE $0.017\to0.010$ & decisive \\
C3 Task selection & MFI, posterior-weighted, anchors, panel & $-0.20$ to $+0.01$ $\tau$ & MFI; rest harmful or free \\
C4 Ability estimate & MAP, grid posterior mean & $\le 0.006$ $\tau$ & free \\
C5 Exposure cap & on, off & $-0.017$ $\tau$ when on & remove \\
C6 Budget rule & fixed share, certificate, stopping & equal accuracy, unequal cost & fix in advance \\
C7 Repeats & independent, majority, interaction & 30/30 splits & model them \\
C7b Allocation & uniform, per task, per agent, guarded & $\ge 20\%$ of runs & per agent, guarded \\
\bottomrule
\end{tabular}
\caption{The seven choices of Section~\ref{sec:design}, measured on the same splits. Effects are the change in the metric
named in the corresponding subsection of Section~\ref{sec:components}.}
\label{tab:components}
\end{table}
""")

# ---- C3：选题规则的各个变体（variants.py）----
VD = NR / "variants"
if VD.exists():
    import numpy as _np
    TAGS_V = [("indep_verified", "Verified"), ("indep_lite", "Lite"), ("halcorebench_hard", "CORE"),
              ("haltaubench_airline", "τ-bench"), ("tb2", "TB 2.0"), ("indep_verified@chrono", "Verified (time)"),
              ("indep_lite@chrono", "Lite (time)"), ("tb2@chrono", "TB 2.0 (time)")]
    NV = {"indep_verified": 500, "indep_lite": 300, "halcorebench_hard": 45, "haltaubench_airline": 50, "tb2": 89}
    rows = []
    for tag, lab in TAGS_V:
        f0 = VD / "mfi" / f"{tag}.json"
        if not f0.exists():
            continue
        A = _np.array([r["tau"] for r in json.loads(f0.read_text())])
        n_ = NV[tag.split("@")[0]]; K10 = max(4, round(.1 * n_))
        cells = [f"{A[:, 3:9].mean():.3f}", f"{A[:, K10 - 1].mean():.3f}"]
        for v in ("anchor4", "panel", "postinfo"):
            f1 = VD / v / f"{tag}.json"
            if not f1.exists():
                cells += ["--", "--"]; continue
            B = _np.array([r["tau"] for r in json.loads(f1.read_text())])
            for sl in (slice(3, 9), slice(K10 - 1, K10)):
                d = (B[:, sl] - A[:, sl]).mean(1)
                g = _np.random.default_rng(0); bs = [d[g.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                lo, hi = _np.percentile(bs, [2.5, 97.5])
                cells.append(f"${d.mean():+.3f}$" + (r"$^{\dagger}$" if hi < 0 else ""))
        rows.append(f"{lab.replace('τ', r'$\tau$')} & " + " & ".join(cells) + r" \\")
    w("selection.tex", r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccccc}
\toprule
& \multicolumn{2}{c}{Maximum information} & \multicolumn{2}{c}{Four shared anchors} & \multicolumn{2}{c}{One designed static subset} & \multicolumn{2}{c}{Posterior-weighted} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Benchmark & 4--9 & 10\% & 4--9 & 10\% & 4--9 & 10\% & 4--9 & 10\% \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Alternatives to maximum-information selection}, holding everything else fixed. First pair of columns: Kendall $\tau$ of our selection, averaged over budgets of four to nine tasks and at a tenth of the bank. Other columns: the change from it. $^{\dagger}$: significantly worse.}
\label{tab:selection}
\end{table}
""")

# ---- C6：逐 agent 停止规则（stop_rule.py）----
SD_ = NR / "stop_rule"
if SD_.exists():
    import numpy as _np
    rows = []
    for tag, lab in (("indep_lite", "SWE-bench Lite"), ("halcorebench_hard", "CORE-bench Hard"),
                     ("haltaubench_airline", "τ-bench airline"), ("tb2", "Terminal-Bench 2.0")):
        f = SD_ / f"{tag}.json"
        if not f.exists():
            continue
        R = json.loads(f.read_text())
        for e in ("0.04", "0.03", "0.02"):
            g = lambda k: _np.array([r["eps"][e][k] for r in R])
            rows.append((lab.replace("τ", r"$\tau$") if e == "0.04" else "") +
                        f" & {float(e)*100:.0f} & {g('k_mean').mean():.0f} & {g('k_sd').mean():.0f} & "
                        f"{g('k_p10').mean():.0f}--{g('k_p90').mean():.0f} & {g('hit_stop').mean():.2f} & {g('hit_fix').mean():.2f} & "
                        f"${g('bias_stop').mean()*100:+.2f}$ & ${g('bias_fix').mean()*100:+.2f}$" + r" \\")
        rows.append(r"\midrule")
    w("stopping.tex", r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcccccccc}
\toprule
& & \multicolumn{3}{c}{Tasks used by the stopping rule} & \multicolumn{2}{c}{Target met} & \multicolumn{2}{c}{Signed error} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Benchmark & $\epsilon$ & mean & s.d. & 10--90\% & stop & fixed & stop & fixed \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{A per-agent stopping rule against a count fixed in advance at the same average cost.} $\epsilon$: the target error of the predicted full-bank pass rate, in percentage points. Target met: the share of test agents whose realized error is within $\epsilon$. Signed error: the mean error of the estimate, in percentage points.}
\label{tab:stopping}
\end{table}
""")

# ---- C6b：随机审计 + 模型辅助估计（audit_eval.py）----
AD = NR / "audit"
if AD.exists():
    import numpy as _np
    rows = []
    for tag, lab in (("indep_verified", "Verified"), ("indep_lite", "Lite"), ("halcorebench_hard", "CORE"),
                     ("haltaubench_airline", "τ-bench"), ("tb2", "TB 2.0")):
        f = AD / f"{tag}.json"
        if not f.exists():
            continue
        D = json.loads(f.read_text())
        for K in D["Ks"]:
            g = lambda k: _np.mean([r["K"][str(K)][k] for r in D["rows"]])
            rows.append((lab.replace("τ", r"$\tau$") if K == D["Ks"][0] else "") +
                        f" & {K} & {g('model')*100:.2f} & {g('diff')*100:.2f} & {g('ppi')*100:.2f} & {g('cover'):.2f} & {g('width')*100:.0f}" + r" \\")
        rows.append(r"\midrule")
    w("audit.tex", r"""\begin{table}[t]
\centering\small
\begin{tabular}{llccccc}
\toprule
& & \multicolumn{3}{c}{Score error (points)} & \multicolumn{2}{c}{Difference estimator} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}
Benchmark & Tasks & model only & difference & PPI++ & coverage & width \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Spending a quarter of the budget on tasks drawn at random}, so that the correction is unbiased by design and the interval has a coverage guarantee. Model only: the same budget spent adaptively.}
\label{tab:audit}
\end{table}
""")

# ---- C2：每次划分选出的收缩强度 ----
VT = NR / "v10"
if VT.exists():
    import collections as _c
    rows = []
    for tag, lab, ncal in (("indep_verified", "SWE-bench Verified", 130), ("indep_lite", "SWE-bench Lite", 63),
                           ("halcorebench_hard", "CORE-bench Hard", 49), ("haltaubench_airline", "τ-bench airline", 35),
                           ("tb2", "Terminal-Bench 2.0", 95), ("indep_tbench", "Terminal-Bench 1.0", 15),
                           ("indep_tbench4", "Terminal-Bench 4.0", 13)):
        f = VT / f"{tag}.json"
        if not f.exists():
            continue
        lams = [r["lam"] for r in json.loads(f.read_text())["rows"]]
        c = _c.Counter(lams)
        rows.append(f"{lab.replace('τ', r'$\tau$')} & {ncal} & " +
                    " & ".join(str(c.get(l, 0)) for l in (1.0, 3.0, 10.0, 30.0, 100.0)) + r" \\")
    w("lambda.tex", r"""\begin{table}[t]
\centering\small
\begin{tabular}{lcccccc}
\toprule
& Calibration & \multicolumn{5}{c}{Splits choosing $\lambda$} \\
\cmidrule(lr){3-7}
Benchmark & agents & 1 & 3 & 10 & 30 & 100 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{The shrinkage strength chosen by internal validation on the training agents.} The largest pool and the smallest both choose the lightest weight in every split; the three mid-sized pools spread across the grid, and Terminal-Bench 1.0 leans to the strongest. Pool size alone does not decide the choice. Nothing about the test agents enters this choice.}
\label{tab:lambda}
\end{table}
""")

# ---- C1：模型形式 2PL / 3PL / 4PL（pl_eval.py）----
PLD = NR / "pl"
if PLD.exists():
    import numpy as _np
    NB2 = {"indep_verified": ("SWE-bench Verified", 500), "indep_lite": ("SWE-bench Lite", 300),
           "halcorebench_hard": ("CORE-bench Hard", 45), "haltaubench_airline": ("τ-bench airline", 50),
           "tb2": ("Terminal-Bench 2.0", 89)}
    rows = []
    for tag, (lab, n_) in NB2.items():
        f = PLD / f"{tag}.json"
        if not f.exists():
            continue
        D = json.loads(f.read_text()); Ks = D["Ks"]
        sml = [K for K in Ks if 4 <= K <= 9]; K10 = max(4, round(.1 * n_))
        g_ = _np.mean([r["n_g"] for r in D["rows"]]); u_ = _np.mean([r["n_u"] for r in D["rows"]])
        cells = []
        for kk in (sml, [K10]):
            for form in ("2pl", "3pl", "4pl"):
                v = _np.mean([[r["K"][str(K)][form]["tau"] for K in kk] for r in D["rows"]])
                cells.append(f"{v:.3f}")
        rows.append(f"{lab.replace('τ', r'$\tau$')} & {g_:.0f} & {u_:.0f} & " + " & ".join(cells) + r" \\")
    w("plforms.tex", r"""\begin{table}[t]
\centering\small
\begin{tabular}{lcccccccc}
\toprule
& \multicolumn{2}{c}{Items leaving the boundary} & \multicolumn{3}{c}{$\tau$ at 4--9 tasks} & \multicolumn{3}{c}{$\tau$ at 10\% of the benchmark} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}
Benchmark & $g>0.01$ & $u<0.99$ & 2PL & 3PL & 4PL & 2PL & 3PL & 4PL \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Model form, fitted the same way. The guessing parameter $g$ is shrunk toward zero and the upper asymptote $u$
toward one, so a task stays at the boundary unless the data move it; the first two columns count how many tasks move.
Ranking quality is the same to the third decimal in every cell. Choosing the form per split by internal validation does
not help either.}
\label{tab:plforms}
\end{table}
""")

# ---- 题库诊断（task_diag.py）----
TDF = NR / "task_diag.json"
if TDF.exists():
    TD = json.loads(TDF.read_text())
    rows = []
    for lab, r in TD.items():
        ag = r.get("aging", {})
        rows.append(f"{lab.replace('τ', r'$\tau$')} & {r['n_agents']} & {r['n_tasks']} & "
                    f"{r['info_top10']*100:.0f}\\% & {r['info_zero']*100:.0f}\\% & {r['const_none']} & "
                    f"{ag.get('early_rate', float('nan')):.2f} & {ag.get('late_rate', float('nan')):.2f} & "
                    f"{ag.get('solved_by_90pct_late', 0)} & {ag.get('unsolved_by_all_late', 0)}" + r" \\")
    w("taskdiag.tex", r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccccc}
\toprule
& & & \multicolumn{3}{c}{What the benchmark carries} & \multicolumn{4}{c}{Recent agents against early ones} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-10}
Leaderboard & Agents & Tasks & top 10\% & dead & unsolved & early & recent & saturated & unsolved \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{What the model says about the banks themselves, fitted on all agents of each leaderboard. Top 10\%: the share of
the total Fisher information carried by the most informative tenth of the tasks. Dead: tasks carrying under 1\% of the
maximum information. Unsolved: tasks no agent has ever solved. Early and recent: mean pass rate of the earliest and the most
recent quarter of agents by submission date. Saturated: tasks solved by at least 90\% of the recent quarter. Unsolved
(right): tasks that no recent agent solves.}
\label{tab:taskdiag}
\end{table}
""")

# ---- 成本感知选题（cost_eval.py）----
CB = NR / "cost_band"
if CB.exists():
    import numpy as _np
    rows = []
    for tag, lab in (("indep_tbench2_1", "TB 2.1"), ("indep_tbench4", "TB 4.0")):
        f = CB / f"{tag}.json"
        if not f.exists():
            continue
        R = json.loads(f.read_text()); fc = _np.mean([r["full_cost"] for r in R])
        for fr in ("0.10", "0.20", "0.30", "0.50"):
            g = lambda arm, k: _np.mean([r["B"][fr][arm][k] for r in R])
            rows.append((f"{lab} (\\${fc:.0f})" if fr == "0.10" else "") +
                        f" & \\${float(fr)*fc:.0f} & {g('info','tasks'):.0f} & {g('info','mae')*100:.2f} & {g('info_c','mae')*100:.2f} & {g('band10','mae')*100:.2f} & "
                        f"{g('info','tau'):.3f} & {g('info_c','tau'):.3f} & {g('band10','tau'):.3f}" + r" \\")
        rows.append(r"\midrule")
    w("cost.tex", r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccccccc}
\toprule
& & & \multicolumn{3}{c}{Score error (points)} & \multicolumn{3}{c}{Kendall $\tau$} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}
Release (full cost) & Budget & Tasks & info & info/\$ & band & info & info/\$ & band \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Selecting tasks when the budget is money.} Info: our selection, which ignores cost. Info/\$: information divided by the expected cost of the task. Band: the cheapest among the tasks whose information is within 10\% of the best available. Tasks: how many tasks the information rule buys at that budget.}
\label{tab:cost}
\end{table}
""")

# ---- 三个 λ 规则的对照（附录）----
import glob as _glob
CANDS = [("cert_eval_nocap", "fixed $\\lambda=10$"), ("cert_eval_nocap_v10", "$\\lambda$ by log loss"), ("cert_eval_nocap_v11", "$\\lambda$ by the certificate")]
rows = []
for d, lab in CANDS:
    cov = []
    for tag in ("indep_verified", "indep_lite", "halcorebench_hard", "haltaubench_airline", "tb2"):
        rr = {}
        for f_ in _glob.glob(str(NR / d / f"{tag}_r*.json")):
            for r in json.loads(Path(f_).read_text()):
                rr[r["rep"]] = r
        if len(rr) < 30:
            continue
        cov += [np.mean([rr[r]["targets"][t]["ours"]["0.05"][0] for r in rr]) for t in ("0.75", "0.8", "0.85", "0.9")]
    if cov:
        rows.append(f"{lab} & {np.mean(cov):.3f} & {min(cov):.2f}" + r" \\")
if rows:
    w("lamcands.tex", r"""\begin{table}[t]
\centering\small
\begin{tabular}{lcc}
\toprule
Rule for the shrinkage strength & Mean realized reliability & Worst cell \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{The three rules we considered for the shrinkage strength, judged by the certificate they produce at a stated
reliability of 0.95, over five leaderboards and four targets. Choosing the strength by the certificate's own internal
validation is the rule we adopt; Section~\ref{sec:why-differ} reports what each rule costs on the other metrics.}
\label{tab:lamcands}
\end{table}
""")

# ---- 瘦身题库（slim_bench.py）----
SL = NR / "slim"
if SL.exists():
    import numpy as _np
    rows = []
    for tag, lab in (("indep_verified", "SWE-bench Verified"), ("indep_lite", "SWE-bench Lite"),
                     ("halcorebench_hard", "CORE-bench Hard"), ("haltaubench_airline", "τ-bench airline"),
                     ("tb2", "Terminal-Bench 2.0")):
        f_ = SL / f"{tag}.json"
        if not f_.exists():
            continue
        D = json.loads(f_.read_text()); N_ = D["N"]
        for fr in ("0.50", "0.30", "0.10"):
            g = lambda rule, k: _np.mean([r["f"][fr][rule][k] for r in D["rows"]])
            rows.append((lab.replace("τ", r"$\tau$") if fr == "0.50" else "") +
                        f" & {int(round(float(fr)*N_))} & {g('info','tau'):.3f} & {g('spread','tau'):.3f} & {g('random','tau'):.3f} & "
                        f"{g('info','mae_eq')*100:.2f} & {g('spread','mae_eq')*100:.2f} & {g('random','mae_eq')*100:.2f}" + r" \\")
        rows.append(r"\midrule")
    w("slim.tex", r"""\begin{table}[t]
\centering\small
\begin{tabular}{llcccccc}
\toprule
& & \multicolumn{3}{c}{Kendall $\tau$ with the full benchmark} & \multicolumn{3}{c}{Score error after equating} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Leaderboard & Tasks kept & information & spread & random & information & spread & random \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{Shrinking the bank itself and then running it in full, rather than selecting tasks per agent. Tasks are kept by
information at the training agents' abilities, by the spread of their training pass rate, or at random; the rule uses
training agents only, and the test agents run every kept task. Score error is after a linear map from the kept-task mean
to the full-bank mean, fitted on the training agents. Informative subsets reproduce the ranking better than random ones
and the score worse, because a random subset is an unbiased sample of the bank.}
\label{tab:slim}
\end{table}
""")

# Q2：同一批运行的四种打分统计量（score_stat.py）
_RES = RESULTS
_ss = json.loads((_RES / "score_stat.json").read_text())
_L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrrrr}", r"\toprule",
      r"Release & Agents & Tasks & Mean pass rate & Majority label & Weighted mean & Ability \\", r"\midrule"]
for _panel, _key in (("Reproducibility: the two halves against each other", "rel"),
                     ("Faithfulness: one half against the five-attempt ranking", "vs_full")):
    _L.append(r"\multicolumn{7}{l}{\emph{" + _panel + r"}} \\")
    for _lab, _v in _ss.items():
        _c = [_lab, str(_v["n_agents"]), str(_v["n_tasks"])]
        for _st in ("mean", "major", "wmean", "theta"):
            _x = f"{_v['agg'][_key][_st]:.3f}"
            if _st != "mean":
                _lo, _hi = _v["boot"][f"{_key}:{_st}-mean"][1:]
                _x += r"$^{+}$" if _lo > 0 else (r"$^{-}$" if _hi < 0 else "")
            _c.append(_x)
        _L.append(" & ".join(_c) + r" \\")
    if _key == "rel":
        _L.append(r"\midrule")
_L += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Scoring the same runs four ways. Item parameters are fitted on 75\% of the agents with all their "
       r"attempts. For each held-out agent the attempts of every cell are split into two disjoint halves, and each "
       r"statistic is computed from one half. Reproducibility is Kendall $\tau$ between the two halves. Faithfulness "
       r"is Kendall $\tau$ between one half and the five-attempt ranking. 30 splits. $^{+}$/$^{-}$: significantly "
       r"higher/lower than the mean pass rate (paired bootstrap over splits).}",
       r"\label{tab:rescore}", r"\end{table}"]
w("rescore.tex", "\n".join(_L))

# Q3：一个运行预算，同时决定跑哪些题与重跑哪些格（runs_joint.py）
_rj = json.loads((_RES / "runs_joint" / "summary.json").read_text())
_ORD = [k for k in ("TB 2.0", "TB 2.1", "TB 4.0") if k in _rj]
_FR = ("0.25", "0.50", "0.75", "1.00", "1.50", "2.00", "3.00", "4.00")
_L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{ll" + "r" * len(_FR) + "}", r"\toprule",
      r"Release & Allocation & " + " & ".join(f"${f}N$" for f in _FR) + r" \\", r"\midrule"]
for _lab in _ORD:
    _d = _rj[_lab]; _N = _d["N"]; _ks = sorted(int(k) for k in _d["tab"])
    _pick = [min(_ks, key=lambda c: abs(c / _N - float(f))) for f in _FR]
    for _arm, _nm in (("rand1", "random tasks, one run"), ("uniform", "the protocol's own order"),
                      ("tasks_only", "our selection, one run"), ("ours", "our selection and reruns")):
        _row = [_lab if _arm == "rand1" else "", _nm]
        for _c in _pick:
            _v = _d["tab"][str(_c)]["mae"][_arm]
            _row.append((r"\textbf{%.2f}" % _v) if _v == min(_d["tab"][str(_c)]["mae"].values()) else "%.2f" % _v)
        _L.append(" & ".join(_row) + r" \\")
    _L.append(r"\midrule" if _lab != _ORD[-1] else "")
_L += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Spending a budget of runs on Terminal-Bench. Error of the predicted full-benchmark pass rate, in "
       r"percentage points, against the five-attempt official score. $N$ is the number of tasks, so $1.00N$ runs is "
       r"exactly one complete single-attempt evaluation of the bank. 30 splits; best in each column in bold. Below one "
       r"full pass our selection is far more accurate than spending the same runs on random or protocol-ordered tasks. "
       r"At one full pass the census cannot be improved on. Above it the gains come from deciding which cell to run "
       r"again.}",
       r"\label{tab:runbudget}", r"\end{table}"]
w("runbudget.tex", "\n".join(_L))

# T2：人工工时标注的外部验证（task_extval.py）
_ev = json.loads((_RES / "task_extval.json").read_text())
_LVN = [("<15 min fix", "$<$15 min"), ("15 min - 1 hour", "15 min--1 h"), ("1-4 hours", "1--4 h"), (">4 hours", "$>$4 h")]
_L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrr}", r"\toprule",
      r"Human effort estimate & Tasks & Pass rate & Difficulty $b_j$ & Discrimination $a_j$ \\", r"\midrule"]
for _k, _n in _LVN:
    _L.append(f"{_n} & {_ev['level_counts'][_k]} & {_ev['mean_pass_by_level'][_k]:.3f} & "
              f"{_ev['mean_b_by_level'][_k]:+.2f} & {_ev['mean_a_by_level'][_k]:.2f} " + r"\\")
_L.append(r"\midrule")
for _nm, _lab in (("dead", "solved by no agent"), ("saturated", "solved by every recent agent")):
    _v = _ev[_nm]
    _L.append(f"Tasks {_lab} & {_v['n']} & \\multicolumn{{3}}{{l}}{{share $\\geq$1 h: {_v['share_ge1h']*100:.1f}\\%, "
              f"share $<$15 min: {_v['share_lt15']*100:.1f}\\%}} " + r"\\")
_L.append(f"Whole bank & {_ev['matched']} & \\multicolumn{{3}}{{l}}{{share $\\geq$1 h: {_ev['bank_share_ge1h']*100:.1f}\\%, "
          f"share $<$15 min: {_ev['bank_share_lt15']*100:.1f}\\%}} " + r"\\")
_sb = _ev["spearman_b_vs_human"]; _sa = _ev["spearman_a_vs_human"]; _si = _ev["spearman_info_vs_human"]
_L += [r"\bottomrule", r"\end{tabular}",
       r"\caption{The fitted item parameters against SWE-bench Verified's released human effort annotations, which "
       r"were produced without reference to any agent. Spearman correlation with the four-level effort scale: "
       f"difficulty ${_sb[0]:+.3f}$ [{_sb[1]:+.3f}, {_sb[2]:+.3f}], discrimination ${_sa[0]:+.3f}$ "
       f"[{_sa[1]:+.3f}, {_sa[2]:+.3f}], information ${_si[0]:+.3f}$ [{_si[1]:+.3f}, {_si[2]:+.3f}]; "
       r"2000 bootstrap resamples of tasks. Human effort tracks difficulty and carries no information about "
       r"discrimination.}",
       r"\label{tab:extval}", r"\end{table}"]
w("extval.tex", "\n".join(_L))

# T1：经典测量学基线（ctt_baseline.py）
_TG = [("indep_verified", "Verified"), ("indep_lite", "Lite"), ("halcorebench_hard", "CORE"),
       ("haltaubench_airline", "$\\tau$-bench"), ("tb2", "TB 2.0")]
_L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrrrr}", r"\toprule",
      r"Benchmark & Tasks run & \multicolumn{2}{c}{Score error (points)} & \multicolumn{2}{c}{Ranking $\tau$} & Accuracy \\",
      r" & & CTT subset & Ours & CTT subset & Ours & CTT / Ours \\", r"\midrule"]
import numpy as _np
for _tag, _lab in _TG:
    _c = json.loads((_RES / "ctt" / f"{_tag}.json").read_text())
    _o = json.loads((_RES / "score_pred_v12" / f"{_tag}.json").read_text())
    _om = {str(K): _np.mean([_np.mean(_np.abs(_np.array(r["K"][str(K)]["mix"]) - _np.array(r["truth"]))) for r in _o["rows"]])
           for K in _o["Ks"]}
    _u = json.loads((_RES / f"predict_unseen_v12_{_tag}.json").read_text())["mean"]
    _mfi = _np.array([r["tau"] for r in json.loads((_RES / "variants" / "mfi" / f"{_tag}.json").read_text())])
    for _K in _c["Ks"]:
        _cv = {k: float(_np.nanmean([r["K"][str(_K)][k] for r in _c["rows"]])) for k in _c["rows"][0]["K"][str(_K)]}
        _ours_mae = _om.get(str(_K), float("nan")) * 100
        _oacc = _u.get(str(_K), {}).get("ours", {}).get("acc", float("nan"))
        _otau = float(_mfi[:, _K - 1].mean()) if _mfi.shape[1] >= _K else float("nan")
        _L.append(f"{_lab if _K == _c['Ks'][0] else ''} & {_K} & {_cv['mae']*100:.2f} & {_ours_mae:.2f} & "
                  f"{_cv['tau']:.3f} & {_otau:.3f} & {_cv['acc']:.3f} / {_oacc:.3f} " + r"\\")
_L += [r"\bottomrule", r"\end{tabular}",
       r"\caption{A baseline without item response theory: a common static subset chosen by point-biserial discrimination "
       r"within five difficulty strata, with the panel score equated to the full-bank score by linear regression on "
       r"the training agents, and per-task predictions from a logistic model in the agent's panel score and the "
       r"task's calibration pass rate. 30 splits. Our score error is significantly lower in 8 of the 10 cells and tied "
       r"on $\tau$-bench airline.}",
       r"\label{tab:ctt}", r"\end{table}"]
w("ctt.tex", "\n".join(_L))

# tinyBenchmarks 官方流程（tiny_official.py）：与经典面板并列作为"非自适应"基线
_TN = {}
for _tag, _lab in _TG:
    _f = _RES / "tiny" / f"{_tag}_e300.json"
    if _f.exists():
        _TN[_tag] = json.loads(_f.read_text())
if _TN:
    _L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrrr}", r"\toprule",
          r"Benchmark & Tasks run & CTT subset & tinyBenchmarks & Ours & Ranking $\tau$ (CTT / ours) \\", r"\midrule"]
    for _tag, _lab in _TG:
        _c = json.loads((_RES / "ctt" / f"{_tag}.json").read_text())
        _o = json.loads((_RES / "score_pred_v12" / f"{_tag}.json").read_text())
        _om = {str(K): _np.mean([_np.mean(_np.abs(_np.array(r["K"][str(K)]["mix"]) - _np.array(r["truth"]))) for r in _o["rows"]])
               for K in _o["Ks"]}
        _mfi = _np.array([r["tau"] for r in json.loads((_RES / "variants" / "mfi" / f"{_tag}.json").read_text())])
        for _K in _c["Ks"]:
            _cv = {k: float(_np.nanmean([r["K"][str(_K)][k] for r in _c["rows"]])) for k in _c["rows"][0]["K"][str(_K)]}
            _tv = "--"
            if _tag in _TN:
                _rr = [r for r in _TN[_tag]["rows"] if str(_K) in r["K"]]
                if _rr:
                    _tv = "%.2f" % (_np.mean([r["K"][str(_K)]["gpirt"]["mae"] for _rr_ in [0] for r in _rr]) * 100)
            _ot = float(_mfi[:, _K - 1].mean()) if _mfi.shape[1] >= _K else float("nan")
            _L.append(f"{_lab if _K == _c['Ks'][0] else ''} & {_K} & {_cv['mae']*100:.2f} & {_tv} & "
                      f"\\textbf{{{_om.get(str(_K), float('nan'))*100:.2f}}} & {_cv['tau']:.3f} / {_ot:.3f} " + r"\\")
    _L += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Two baselines that administer the same tasks to every agent, against ours. CTT subset: the most "
           r"discriminating tasks within five difficulty strata, equated to the full-bank score by linear regression. "
           r"tinyBenchmarks: the authors' released pipeline, a multidimensional 2PL fitted with \texttt{py-irt}, anchor "
           r"points from $k$-means on the calibration responses, and the gp-IRT estimator, with their dimension "
           r"selection over $\{5,10\}$; at their default of 2000 training epochs the fit diverges on our pools, so the "
           r"table uses 300 epochs for every benchmark. Score error in percentage points, 30 splits.}",
           r"\label{tab:ctt}", r"\end{table}"]
    w("ctt.tex", "\n".join(_L))

# S2：共同题集（两个方法都没做过的题）上的逐题预测
_CM = {}
for _tag, _lab in (("indep_verified", "Verified"), ("indep_lite", "Lite"), ("halcorebench_hard", "CORE"),
                   ("haltaubench_airline", "$\\tau$-bench"), ("tb2", "TB 2.0")):
    _f = _RES / f"predict_unseen_v14_{_tag}.json"
    if _f.exists():
        _d = json.loads(_f.read_text())
        if _d.get("common"):
            _CM[_lab] = _d
if _CM:
    _L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrrrr}", r"\toprule",
          r"Benchmark & Tasks run & \multicolumn{2}{c}{Own unrun tasks} & \multicolumn{2}{c}{Tasks neither ran} & Brier \\",
          r" & & Ours & \fluid & Ours & \fluid & (common) \\", r"\midrule"]
    for _lab, _d in _CM.items():
        _Ks = list(_d["common"].keys())
        for _K in _Ks:
            _o = lambda src, m, k: _np.mean([x[k] for x in (_d["common"] if src == "c" else _d["per_split"])[_K][m]])
            _L.append(f"{_lab if _K == _Ks[0] else ''} & {_K} & {_o('o','ours','auc'):.3f} & {_o('o','fluid','auc'):.3f} & "
                      f"{_o('c','ours','auc'):.3f} & {_o('c','fluid','auc'):.3f} & "
                      f"{_o('c','ours','brier'):.3f} / {_o('c','fluid','brier'):.3f} " + r"\\")
    _L += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Area under the curve for predicting individual task outcomes, scored two ways. Left: each method "
           r"is scored on the tasks it did not administer, which is the operational quantity but not a comparison of "
           r"predictors, because adaptive selection changes which tasks remain. Right: both methods are scored on the "
           r"tasks that neither administered, which isolates the predictor. The last column gives the Brier score on the "
           r"common tasks. 30 splits.}",
           r"\label{tab:common}", r"\end{table}"]
    w("common.tex", "\n".join(_L))

# X1：匹配参照系（参照 = 独立的 3 次评测；采集池 2 次/格）
_MR = {}
for _stem, _lab in (("tb2", "TB 2.0"), ("tb2_1", "TB 2.1"), ("tb4", "TB 4.0")):
    _f = _RES / "matched_ref" / f"{_stem}.json"
    if _f.exists():
        _MR[_lab] = json.loads(_f.read_text())
if _MR:
    _FRS = ("0.25", "0.50", "0.75", "1.00", "1.50", "2.00")
    _L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{ll" + "r" * len(_FRS) + "}", r"\toprule",
          r"Release & Runs spent & " + " & ".join(f"${f}N$" for f in _FRS) + r" \\", r"\midrule"]
    for _lab, _d in _MR.items():
        _N = _d["N"]; _ks = _d["CHECK"]
        _pick = [min(_ks, key=lambda c: abs(c / _N - float(f))) for f in _FRS]
        for _arm, _nm in (("uniform", "one or two complete passes"), ("tasks_only", "our selection, one run"),
                          ("ours", "our selection and reruns")):
            _row = [_lab if _arm == "uniform" else "", _nm]
            for _c in _pick:
                _v = _d["agg"][_arm][str(_c)]["mae"] * 100
                _row.append(("%.2f" % _v) if not (_arm == "ours" and _v == min(_d["agg"][a][str(_c)]["mae"] * 100 for a in ("uniform", "tasks_only", "ours"))) else r"\textbf{%.2f}" % _v)
            _L.append(" & ".join(_row) + r" \\")
        _L.append(r"\midrule" if _lab != list(_MR)[-1] else "")
    _L += [r"\bottomrule", r"\end{tabular}",
           r"\caption{\textbf{A matched reference.} Each cell's five attempts are split into two for acquisition and three for reference; the target is the pass rate over the reference attempts. Error of the predicted benchmark score in points, 30 splits.}",
           r"\label{tab:matched}", r"\end{table}"]
    w("matched.tex", "\n".join(_L))

# Y1：在 TB 2.0 内部抽稀校准池（题目与被测 agent 固定）
_PT = _RES / "pool_thin" / "tb2.json"
if _PT.exists():
    _d = json.loads(_PT.read_text()); _N = _d["N"]; _CK = _d["CHECK"]; _MS = _d["MS"]; _rows = _d["rows"]
    _L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{r" + "rr" * len(_CK) + "}", r"\toprule",
          r"Calibration & " + " & ".join(r"\multicolumn{2}{c}{%d runs (%.1f$N$)}" % (c, c / _N) for c in _CK) + r" \\",
          r"agents & " + " & ".join(["Ours & difference"] * len(_CK)) + r" \\", r"\midrule"]
    for _m in _MS:
        _cells = []
        for _c in _CK:
            _o = _np.array([r["arms"][f"m{_m}_ours"][str(_c)]["mae"] for r in _rows]) * 100
            _u = _np.array([r["arms"][f"m{_m}_uniform"][str(_c)]["mae"] for r in _rows]) * 100
            _dif = _o - _u
            _bo = _np.array([_dif[_np.random.default_rng(61 + q).integers(0, len(_dif), len(_dif))].mean() for q in range(2000)])
            _lo, _hi = _np.quantile(_bo, .025), _np.quantile(_bo, .975)
            _star = r"$^{\ast}$" if _hi < 0 else (r"$^{\dagger}$" if _lo > 0 else "")
            _cells += ["%.2f" % _o.mean(), "%+.2f%s" % (_dif.mean(), _star)]
        _L.append(str(_m) + " & " + " & ".join(_cells) + r" \\")
    _u0 = {c: _np.mean([r["arms"]["m95_uniform"][str(c)]["mae"] for r in _rows]) * 100 for c in _CK}
    _L += [r"\bottomrule", r"\end{tabular}",
           r"\caption{\textbf{Thinning the training pool inside one release.} Terminal-Bench 2.0, with the benchmark and the same 32 held-out agents fixed and the pool subsampled to the size shown, 30 draws per size. \emph{Ours}: error of the predicted benchmark score in percentage points. \emph{Difference}: ours minus the protocol's own order at the same budget. $^{\ast}$/$^{\dagger}$: ours significantly lower/higher.}" % _u0[_CK[1]],
           r"\label{tab:poolthin}", r"\end{table}"]
    w("poolthin.tex", "\n".join(_L))

# E6：五个榜单上的固定 λ 扫描（lam_sweep.py）
_SW = {}
for _tag, _lab in (("indep_verified", "SWE-bench Verified"), ("indep_lite", "SWE-bench Lite"),
                   ("halcorebench_hard", "CORE-bench Hard"), ("haltaubench_airline", "$\\tau$-bench airline"),
                   ("tb2", "Terminal-Bench 2.0")):
    _f = _RES / f"lam_sweep_{_tag}.json"
    if _f.exists():
        _SW[_lab] = json.loads(_f.read_text())
if _SW:
    _L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrrrr}", r"\toprule",
          r"Benchmark & Tasks run & $\lambda=1$ & 3 & 10 & 30 & 100 \\", r"\midrule"]
    for _lab, _d in _SW.items():
        for _K in _d["KS"]:
            _m = {l: _np.mean([r["lam"][str(l)][str(_K)]["mae"] for r in _d["rows"]]) * 100 for l in _d["LAMS"]}
            _best = min(_m, key=_m.get)
            _cells = [(r"\textbf{%.2f}" % _m[l]) if l == _best else ("%.2f" % _m[l]) for l in _d["LAMS"]]
            _L.append((_lab if _K == _d["KS"][0] else "") + f" & {_K} & " + " & ".join(_cells) + r" \\")
        _L.append(r"\midrule" if _lab != list(_SW)[-1] else "")
    _L += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Score error in percentage points for a fixed shrinkage weight, over the same 30 splits, with the "
           r"best weight in each row in bold. The best weight depends on the leaderboard and on the budget, and the two "
           r"dependencies do not follow one rule: on SWE-bench Verified, the largest training pool, the lightest "
           r"shrinkage is best at every budget, while on the thinner pools the best weight grows with the budget. This "
           r"is why selecting the weight per budget helps Terminal-Bench and hurts Verified "
           r"(Section~\ref{sec:lamrule}).}",
           r"\label{tab:lamsweep}", r"\end{table}"]
    w("lamsweep.tex", "\n".join(_L))

# F1：区分度的可复现性（a_stability.py）与换实现的影响（irt_impl.py）
_AS = _RES / "a_stability.json"
if _AS.exists():
    _d = json.loads(_AS.read_text())
    _L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrr}", r"\toprule",
          r"Benchmark & Agents per half & Discrimination & (Spearman) & Difficulty \\", r"\midrule"]
    for _lab, _v in _d.items():
        _L.append(f"{_lab} & {_v['n_cal']//2} & {_v['a_pearson']:+.3f} & {_v['a_spearman']:+.3f} & {_v['b_pearson']:+.3f} " + r"\\")
    _L += [r"\bottomrule", r"\end{tabular}",
           r"\caption{How reproducible the item parameters are. The training pool of each split is cut in half at "
           r"random, both halves are fitted without shrinkage, and the two estimates are correlated across tasks; "
           r"means over 10 splits. Difficulty is reproducible; discrimination is not, and the less so the smaller the "
           r"pool. A parameter that a pool cannot reproduce from its own halves should not drive task selection at full "
           r"strength.}",
           r"\label{tab:astab}", r"\end{table}"]
    w("astab.tex", "\n".join(_L))

# W1/J5：固定运行总数下，每题该跑几次
_AT = {}
for _stem, _lab in (("tb2", "TB 2.0"), ("tb2_1", "TB 2.1"), ("tb4", "TB 4.0")):
    _f1 = _RES / "attempts" / f"{_stem}.json"; _f2 = _RES / "attempts_proto" / f"{_stem}.json"
    if _f1.exists() and _f2.exists():
        _AT[_lab] = (json.loads(_f1.read_text()), json.loads(_f2.read_text()))
if _AT:
    _FRS = (0.5, 1.0, 2.0, 3.0, 4.0)
    _L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{ll" + "r" * len(_FRS) + "}", r"\toprule",
          r"Release & Attempts per task & " + " & ".join(f"${f:g}N$" for f in _FRS) + r" \\", r"\midrule"]
    for _lab, (_d1, _d2) in _AT.items():
        _N = _d1["N"]
        for _R in (1, 2, 3, 5):
            _row = [_lab if _R == 1 else "", str(_R)]
            for _f in _FRS:
                _B = str(int(round(_f * _N)))
                _c = _d2["rows"][0]["B"].get(_B, {})
                if f"R{_R}" in _c:
                    _v = _np.mean([r["B"][_B][f"R{_R}"]["mae"] for r in _d2["rows"]]) * 100
                    _best = min(_np.mean([r["B"][_B][k]["mae"] for r in _d2["rows"]]) * 100 for k in _d2["rows"][0]["B"][_B])
                    _row.append((r"\textbf{%.2f}" % _v) if abs(_v - _best) < 1e-9 else ("%.2f" % _v))
                else:
                    _row.append("--")
            _L.append(" & ".join(_row) + r" \\")
        _L.append(r"\midrule" if _lab != list(_AT)[-1] else "")
    _L += [r"\bottomrule", r"\end{tabular}",
           r"\caption{How many times a protocol should run each task, at a fixed number of runs. Tasks are drawn at "
           r"random and the score is the plain average over the tasks administered, the estimator a benchmark designer "
           r"would use; $N$ is the number of tasks, so $1N$ runs is one complete pass. Error of the estimated bank score "
           r"in percentage points, 30 splits, best in each column in bold. A dash means the design does not fit the "
           r"budget, which is why five attempts occupy the last column alone. The best choice is always the smallest "
           r"number of attempts that fills the budget.}",
           r"\label{tab:attempts}", r"\end{table}"]
    w("attempts.tex", "\n".join(_L))
