"""论文图：左 = 榜单自己的精度（两份互不相交的完整评测彼此有多不一致），
右 = 一个运行预算该怎么花（0.25N–4N，选题 / 普查 / 重跑三段）。
数据：results/noise_ceiling.json、results/runs_joint/*.json、data/indep_tbench2/*。"""
from budgetcert.paths import RESULTS, DATA, PAPER_DIR
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
OUT = PAPER_DIR / "figs/F3_ceiling_budget.pdf"; OUT.parent.mkdir(parents=True, exist_ok=True)
NC = json.loads((RESULTS / "noise_ceiling.json").read_text())
VER = [("TB 2.0", "tb2", "#1b4f72"), ("TB 2.1", "tb2_1", "#2e86c1"), ("TB 3.0", "tb3", "#b9770e"), ("TB 4.0", "tb4", "#c0392b")]

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw=dict(width_ratios=[1, 1.15]))

# 左：把 TB 2.0 的 5 次尝试切成两份完整评测，画两份分数的散点
S = np.load(DATA / "indep_tbench2/successes.npy").astype(int)
T = np.load(DATA / "indep_tbench2/trials.npy").astype(int)
rng = np.random.default_rng(7)
n, N = S.shape
A = np.zeros((n, N)); B = np.zeros((n, N))
for i in range(n):
    for j in range(N):
        v = np.r_[np.ones(S[i, j]), np.zeros(T[i, j] - S[i, j])]; rng.shuffle(v)
        A[i, j] = v[0]; B[i, j] = v[1] if T[i, j] > 1 else v[0]      # 每格各取一次，得到两张单次评测的榜单
xa, xb = A.mean(1) * 100, B.mean(1) * 100
ax[0].scatter(xa, xb, s=14, color="#1b4f72", alpha=.7, edgecolors="none")
lim = [0, max(xa.max(), xb.max()) * 1.08]
ax[0].plot(lim, lim, color="#888", lw=.8, ls="--")
ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel("full-bank score, one complete pass (%)")
ax[0].set_ylabel("another complete pass (%)")
txt = "\n".join(f"{lab}: $\\tau$ {NC[lab]['1v1']['tau']:.3f}, "
                f"score gap {NC[lab]['1v1']['mae']*100:.1f} pts" for lab, _, _ in VER if lab in NC)
ax[0].text(.03, .97, "Two disjoint single-attempt evaluations\nof the whole bank:\n" + txt, transform=ax[0].transAxes,
           va="top", ha="left", fontsize=7.5)
ax[0].spines[["top", "right"]].set_visible(False)
ax[0].set_title("The leaderboard against itself (TB 2.0, 127 agents)", fontsize=9)

# 右：运行预算怎么花
STY = {"rand1": ("random tasks, one run", "#999999", ":"),
       "uniform": ("the protocol's own order", "#b9770e", "--"),
       "tasks_only": ("our selection, one run", "#2e86c1", "-."),
       "ours": ("our selection and reruns", "#1b4f72", "-")}
for lab, stem, _ in VER:
    f = RESULTS / f"runs_joint/{stem}.json"
    if stem != "tb2" or not f.exists():
        continue
    d = json.loads(f.read_text()); Nn = d["N"]; CH = d["CHECK"]
    for arm, (nm, c, ls) in STY.items():
        y = [d["agg"][arm][str(k)]["mae"] * 100 for k in CH]
        ax[1].plot([k / Nn for k in CH], y, ls, color=c, marker="o", ms=3, lw=1.6, label=nm)
ax[1].axvline(1.0, color="#333", lw=.8)
ax[1].text(1.02, ax[1].get_ylim()[1] * .95, "one complete\nsingle-attempt pass", fontsize=7.5, va="top")
ax[1].set_xlabel("runs per agent, in multiples of the number of tasks")
ax[1].set_ylabel("error of the predicted full-bank score (pts)")
ax[1].legend(frameon=False, fontsize=8)
ax[1].spines[["top", "right"]].set_visible(False)
ax[1].set_title("Where a run budget should go (TB 2.0)", fontsize=9)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT); fig.savefig(str(OUT).replace(".pdf", ".png"), dpi=160)
print("wrote", OUT)
