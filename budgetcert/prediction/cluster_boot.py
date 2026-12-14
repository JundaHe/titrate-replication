"""H5（IMPROVE_PLAN 预注册）：按脚手架家族的聚类自助，检验主结论是否依赖家族相关性。
用已存的逐 agent 预测；重抽家族（家族内全取）2000 次。
用法：python cluster_boot.py；输出 results/cluster_boot.json
"""
from budgetcert.paths import RESULTS, WORK
import json
import numpy as np
from pathlib import Path
from budgetcert.core import meta_prior
from budgetcert.core.compare_all import load, ROOT
from budgetcert.core.splits import get_split

NR = RESULTS
TG = [("indep_verified", "Verified"), ("indep_lite", "Lite"), ("halcorebench_hard", "CORE"),
      ("haltaubench_airline", "tau-bench"), ("tb2", "TB 2.0")]
SBK = {"halcorebench_hard": "hal:corebench_hard", "haltaubench_airline": "hal:taubench_airline"}


def fams(tag, n):
    try:
        _, scaf = meta_prior.load(SBK.get(tag, tag))
        return np.array([s if s else f"__{i}" for i, s in enumerate(scaf[:n])], dtype=object)
    except Exception:
        return np.array([f"__{i}" for i in range(n)], dtype=object)


def cboot(err_base, err_ours, fam, q=2000):
    """按家族重抽；err_* 是 (划分, agent) 的逐 agent 绝对误差列表拼接后的数组，fam 同长。"""
    d = err_base - err_ours
    uf = np.unique(fam)
    idx = {f: np.where(fam == f)[0] for f in uf}
    out = []
    for k in range(q):
        g = np.random.default_rng(300 + k)
        pick = g.choice(uf, len(uf), replace=True)
        sel = np.concatenate([idx[f] for f in pick])
        out.append(d[sel].mean())
    return float(d.mean()), float(np.quantile(out, .025)), float(np.quantile(out, .975))


def main():
    sb = json.loads((NR / "score_baselines.json").read_text())
    out = {}
    for tag, lab in TG:
        Y, full = load(SBK.get(tag, tag)); n, N = Y.shape
        F = fams(tag, n)
        o = json.loads((NR / f"score_pred_v12/{tag}.json").read_text())
        Ks = [K for K in o["Ks"] if abs(K - round(.1 * N)) <= 1 or abs(K - round(.2 * N)) <= 1]
        rec = {"n_fam": int(len(np.unique(F))), "max_fam_share": float(max(np.mean(F == f) for f in np.unique(F))), "K": {}}
        for K in Ks:
            eo, fa = [], []
            for rep, r in enumerate(o["rows"]):
                _, tst = get_split(SBK.get(tag, tag), n, rep)
                eo.append(np.abs(np.array(r["K"][str(K)]["mix"]) - np.array(r["truth"])))
                fa.append(F[tst])
            eo = np.concatenate(eo); fa = np.concatenate(fa)
            cell = {}
            # 随机子集
            c = sb.get(SBK.get(tag, tag), {}).get("random", {}).get(str(K))
            if c:
                er = np.concatenate([np.abs(np.array(x["pred"]) - np.array(x["truth"])) for x in c])
                if len(er) == len(eo):
                    cell["random"] = cboot(er, eo, fa)
            # ATLAS
            ea = []
            ok = True
            for rep in range(len(o["rows"])):
                f = WORK / f"atlas_work/{tag}_r{rep:02d}/pirt.json"
                if not f.exists():
                    ok = False; break
                d = json.loads(f.read_text())["K"].get(str(K))
                if not d:
                    ok = False; break
                ea.append(np.abs(np.array(d["pred"]) - np.array(d["truth"])))
            if ok:
                ea = np.concatenate(ea)
                if len(ea) == len(eo):
                    cell["atlas"] = cboot(ea, eo, fa)
            rec["K"][str(K)] = cell
        out[lab] = rec
        print(f"{lab}: {rec['n_fam']} 个家族，最大家族占 {rec['max_fam_share']:.2f}")
        for K, cell in rec["K"].items():
            for b, v in cell.items():
                print(f"   K={K} vs {b}: 差 {v[0]*100:+.2f} 点 [{v[1]*100:+.2f}, {v[2]*100:+.2f}]"
                      + ("  仍显著" if v[1] > 0 else "  不显著"), flush=True)
    (NR / "cluster_boot.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
