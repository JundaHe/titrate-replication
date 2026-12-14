"""F1（IMPROVE_PLAN 预注册）：排行榜自身的重跑一致性——把整个 benchmark 再跑一遍能得到多高的一致性。
Terminal-Bench 每格 5 次尝试，可以把尝试切成互不相交的两份，得到两张独立的榜单。
  1 次 vs 1 次   每格各抽 1 次（不放回）：单次榜单之间的一致性
  2 次 vs 2 次   每格抽 2 次 vs 另外 2 次：两次榜单之间的一致性
  5 次 vs 自助   官方分数（5 次）与对尝试自助重抽的分数：官方排名自身的抽样波动
指标：Kendall τ-b（随机打破平局）与全题库通过率的平均绝对差（百分点）。200 次重复。
用法：python noise_ceiling.py；输出 results/noise_ceiling.json
"""
from budgetcert.paths import RESULTS, DATA, REPO_LEGACY_ROOT
import json
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau

ROOT = REPO_LEGACY_ROOT
VER = [("indep_tbench2", "TB 2.0"), ("indep_tbench2_1", "TB 2.1"), ("indep_tbench3", "TB 3.0"), ("indep_tbench4", "TB 4.0")]
B = 200


def tau_tb(x, y, rng, J=8):
    return float(np.mean([kendalltau(x + rng.normal(0, 1e-9, len(x)), y + rng.normal(0, 1e-9, len(y)))[0] for _ in range(J)]))


def main():
    out = {}
    for d, label in VER:
        S = np.load(DATA / f"{d}/successes.npy").astype(int); T = np.load(DATA / f"{d}/trials.npy").astype(int)
        n, N = S.shape; rng = np.random.default_rng(4242)
        res = {k: {"tau": [], "mae": []} for k in ("1v1", "2v2", "5vboot")}
        for b in range(B):
            A1 = np.zeros((n, N)); A2 = np.zeros((n, N)); B1 = np.zeros((n, N)); B2 = np.zeros((n, N)); BT = np.zeros((n, N))
            for i in range(n):
                for j in range(N):
                    t = T[i, j]; v = np.r_[np.ones(S[i, j]), np.zeros(t - S[i, j])]; rng.shuffle(v)
                    A1[i, j] = v[0]; A2[i, j] = v[1] if t > 1 else v[0]
                    h = t // 2
                    B1[i, j] = v[:h].mean() if h else v[0]; B2[i, j] = v[h:2 * h].mean() if h else v[0]
                    BT[i, j] = v[rng.integers(0, t, t)].mean()
            full = (S / T).mean(1)
            for k, (x, y) in (("1v1", (A1.mean(1), A2.mean(1))), ("2v2", (B1.mean(1), B2.mean(1))), ("5vboot", (full, BT.mean(1)))):
                res[k]["tau"].append(tau_tb(x, y, rng)); res[k]["mae"].append(float(np.mean(np.abs(x - y))))
        out[label] = {"n_agents": int(n), "n_tasks": int(N),
                      **{k: {"tau": float(np.mean(v["tau"])), "tau_sd": float(np.std(v["tau"])), "mae": float(np.mean(v["mae"]))} for k, v in res.items()}}
        print(f"{label}（{n} agents × {N} 题）: " + "  ".join(f"{k} τ {out[label][k]['tau']:.3f} MAE {out[label][k]['mae']*100:.2f} 点" for k in ("1v1", "2v2", "5vboot")), flush=True)
    (RESULTS / "noise_ceiling.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
