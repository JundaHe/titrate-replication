"""训练集压缩的下界：每个 (benchmark, 预算)，与"用全部已有 agent"逐划分配对（30 次）。
非劣效判据（事先定）：配对差 ΔMAE = MAE(m) − MAE(全量) 的 95% 区间上界 < δ = 0.005（通过率 0.5 个百分点）即"不劣于全量"。
下界 m* = 最小的 m，使得它及所有更大的 m 都不劣于全量。严格版（区间下界 > 0 即显著变差）另报。
同时给出 m 下的平均误差、τ、AUC。"""
from budgetcert.paths import RESULTS
import json, glob, sys
import numpy as np
from pathlib import Path
R = RESULTS


def ci(d):
    g = np.random.default_rng(0); b = [g.choice(d, len(d)).mean() for _ in range(3000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


out = {}
for f in sorted(x for x in glob.glob(str(R / "compress_*.json")) if not x.endswith("summary.json")):
    d = json.loads(Path(f).read_text()); tag = Path(f).stem.replace("compress_", "")
    ms = d["ms"]; full = str(d["n_cal"]); out[tag] = {}
    print(f"\n== {tag}（已有 agent 全量 {full}，题库 {d['N']}）")
    for K in map(str, d["Ks"]):
        base = {k: np.array([x[k] for x in d["res"][full][K]]) for k in ("mae", "tau", "auc")}
        rows, worse = [], {}
        for m in map(str, ms):
            v = {k: np.array([x[k] for x in d["res"][m][K]]) for k in ("mae", "tau", "auc")}
            lo, hi = ci(v["mae"] - base["mae"])
            worse[m] = hi >= 0.005                                 # 非劣效不成立（δ = 0.005）
            rows.append((m, v["mae"].mean(), v["tau"].mean(), np.nanmean(v["auc"]), lo, hi))
        mstar = None
        for m in map(str, ms):
            if all(not worse[x] for x in map(str, ms) if int(x) >= int(m)):
                mstar = m; break
        out[tag][K] = {"lower_bound_m": int(mstar), "rows": rows}
        print(f"  预算 {K} 题：下界 m* = {mstar}")
        for m, mae, tau, auc, lo, hi in rows:
            print(f"    m={m:>4}  MAE {mae:.4f}  τ {tau:.3f}  AUC {auc:.3f}  ΔMAE vs 全量 [{lo:+.4f}, {hi:+.4f}]{'  超出 δ' if hi >= 0.005 else ''}")
(R / "compress_summary.json").write_text(json.dumps(out, indent=1, default=float))
