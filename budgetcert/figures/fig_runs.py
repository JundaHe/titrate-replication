"""论文图：Terminal-Bench 2.0 上排名准确度随每个新 agent 的运行次数变化（results/repeated_compare.json）。"""
import json, matplotlib
from budgetcert.paths import RESULTS, PAPER_DIR
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = json.loads((RESULTS / "repeated_compare.json").read_text())
OUT = PAPER_DIR / "figs/F2_runs.pdf"; OUT.parent.mkdir(parents=True, exist_ok=True)
S = [("Ours, deciding reruns", "Ours", "#c0392b", "-", "o", 2.4),
     ("Ours ×1", None, "#c0392b", "-", "o", 2.4),
     ("All 89 tasks, uniform reruns", "Uniform reruns", "#7f8c8d", "--", "s", 1.4),
     ("Random ×5, mean", "Random (5)", "#2e86c1", "-", "^", 1.6),
     ("Random ×1", "Random (1)", "#2e86c1", ":", "^", 1.4),
     ("Fluid ×5", "Fluid (5)", "#27ae60", "-", "D", 1.4),
     ("Fluid ×1", "Fluid (1)", "#27ae60", ":", "D", 1.4),
     ("ATLAS ×5", "ATLAS (5)", "#8e44ad", "-", "v", 1.4)]
fig, ax = plt.subplots(figsize=(3.35, 2.85))
ours = {}
for k in ("Ours ×1", "Ours, dynamic reruns"):
    ours.update({int(x): v for x, v in R.get(k, {}).items()})
xs = sorted(ours); ax.plot(xs, [ours[x] for x in xs], color="#c0392b", lw=2.4, marker="o", ms=4, label="Ours")
for k, lab, c, ls, mk, lw in S[2:]:
    if k not in R: continue
    d = {int(x): v for x, v in R[k].items()}; x = sorted(d)
    ax.plot(x, [d[i] for i in x], color=c, ls=ls, marker=mk, ms=3.5, lw=lw, label=lab)
ax.axvline(445, color="k", lw=0.8, ls=":"); 
ax.axvline(89, color="k", lw=0.5, ls=":", alpha=.5)
ax.set_xscale("log"); ax.set_xticks([9, 18, 45, 89, 178, 445]); ax.set_xticklabels(["9", "18", "45", "89", "178", "445"])
ax.set_xlabel("runs per test agent (log scale)", fontsize=8); ax.set_ylabel("Kendall $\\tau$", fontsize=8); ax.set_ylim(0.6, 1.0)
ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=6, frameon=False, loc="lower right", handlelength=1.4, labelspacing=.35, borderpad=.2)
ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(OUT); fig.savefig(OUT.with_suffix(".png"), dpi=200); print("saved")
