"""Our method v1 (CPU): cohort-prior IRT design + true-score equating + posterior rank groups, vs baselines on independent benchmarks.

Pipeline per fold (everything learned on the training pool only):
  1. 2PL fit on training agents (a_j, b_j).
  2. Screening block: n_s items stratified over 5 training-pass-rate bins (highest variance in bin). Cohort prior mean mu* = theta
     of the cohort's mean screen pass rate (via the training theta<->screen-rate monotone map), prior sd = sd of training thetas.
  3. Panel: remaining K-n_s items maximise E_{theta~N(mu*,sd^2)}[a^2 P(1-P)] within 7 strata over P_j(mu*) restricted to [0.2,0.8].
  4. Estimation: theta MAP with prior N(mu*, sd^2) on all K items; predicted full pass rate = mean_j P_j(theta_hat); rank by theta_hat.
  5. Rank groups: Laplace posterior sd; declare a>b only if Phi(diff/sd_diff) > 0.9; otherwise same group (chain over sorted order).
Baselines (same folds, same K): strata[0,1]+affine (strongest simple), strata[0.1,0.5]+affine, nearest-0.5+affine, mid-range random+affine (seed-avg tau),
PTA-IRT (from results/pta_indep_*.json, same fold manifests). Ablations: our panel + affine; strata[0,1] + true-score.
"""
from budgetcert.paths import DATA, PTA_RESULTS, REPO_LEGACY_ROOT
import json, sys, numpy as np, glob
from pathlib import Path
from scipy.stats import kendalltau, norm
ROOT = REPO_LEGACY_ROOT
rng = np.random.default_rng(0)

def fit_2pl(Yt, iters=60):
    n, N = Yt.shape; th = np.log((Yt.mean(1) + 1e-2) / (1 - Yt.mean(1) + 1e-2)); p = Yt.mean(0).clip(.01, .99); b = -np.log(p / (1 - p)); a = np.ones(N)
    for _ in range(iters):
        z = a[None, :] * (th[:, None] - b[None, :]); P = 1 / (1 + np.exp(-z)); W = (P * (1 - P)).clip(1e-3)
        th += ((Yt - P) * a[None, :]).sum(1) / ((W * a[None, :] ** 2).sum(1)); th = (th - th.mean()) / th.std()
        b -= ((Yt - P) * a[None, :]).sum(0) / ((W * a[None, :] ** 2).sum(0))
        a += 0.5 * (((Yt - P) * (th[:, None] - b[None, :])).sum(0) - 10.0 * (a - 1.0)) / ((W * (th[:, None] - b[None, :]) ** 2).sum(0) + 10.0); a = a.clip(0.4, 2.5)
    return a, b, th
P2 = lambda a, b, th: 1 / (1 + np.exp(-a * (th - b)))
def theta_map(a, b, items, y, mu, sd):
    th = mu
    for _ in range(40):
        P = P2(a[items], b[items], th); g = (a[items] * (y - P)).sum() - (th - mu) / sd ** 2; h = (a[items] ** 2 * P * (1 - P)).sum() + 1 / sd ** 2; th += g / h
    P = P2(a[items], b[items], th); return th, 1 / np.sqrt((a[items] ** 2 * P * (1 - P)).sum() + 1 / sd ** 2)
def strata_quota(keys_bin, score, k, n_bins=7):
    sizes = np.bincount(keys_bin, minlength=n_bins); raw = sizes / max(sizes.sum(), 1) * k; q = np.floor(raw).astype(int); rem = k - q.sum()
    for bb in np.argsort(-(raw - q))[:rem]: q[bb] += 1
    out = []
    for bb in range(n_bins):
        idx = np.where(keys_bin == bb)[0]; out += list(idx[np.argsort(-score[idx])][:q[bb]])
    return out
def strata_sel(p, k, lo=0.0, hi=1.0, n_bins=7, exclude=()):
    ok = np.array([j for j in np.where((p >= lo) & (p <= hi))[0] if j not in set(exclude)]); pp = p[ok]
    bins = np.minimum(((pp - lo) / (hi - lo + 1e-9) * n_bins).astype(int), n_bins - 1); sel = strata_quota(bins, (pp * (1 - pp)), k, n_bins)
    out = list(ok[sel])
    if len(out) < k: out += [j for j in np.argsort(np.abs(p - 0.5)) if j not in set(out) | set(exclude)][:k - len(out)]
    return np.array(out[:k])
def affine(Y, items, trn, tst, full):
    s = Y[np.ix_(trn, items)].mean(1); c = np.linalg.lstsq(np.c_[s, np.ones_like(s)], full[trn], rcond=None)[0]; return c[0] * Y[np.ix_(tst, items)].mean(1) + c[1]

def our_method(Y, trn, tst, K, full, n_s=None):
    N = Y.shape[1]; n_s = n_s or max(6, K // 5); a, b, th_tr = fit_2pl(Y[trn]); p_tr = Y[trn].mean(0); sd = th_tr.std()
    scr = []
    for bb in range(5):
        idx = np.where((p_tr >= bb / 5) & (p_tr < (bb + 1) / 5 + (1e-9 if bb == 4 else 0)))[0]; scr += list(idx[np.argsort(-(p_tr[idx] * (1 - p_tr[idx])))][:max(1, n_s // 5)])
    scr = np.array(scr[:n_s])
    # cohort prior mean: theta whose expected screen rate matches the cohort's mean screen rate (monotone map from 2PL)
    m_scr = Y[np.ix_(tst, scr)].mean(1).mean(); grid = np.linspace(-4, 4, 801); exp_scr = np.array([P2(a[scr], b[scr], g).mean() for g in grid]); mu = float(np.clip(grid[np.argmin(np.abs(exp_scr - m_scr))], th_tr.min() - 0.5, th_tr.max() + 1.0))
    # panel: expected information under N(mu, sd^2), strata over P_j(mu) in [0.2,0.8]
    nodes = mu + sd * np.array([-1.5, -0.75, 0, 0.75, 1.5]); w = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    info = sum(wi * a ** 2 * P2(a, b, g) * (1 - P2(a, b, g)) for g, wi in zip(nodes, w)); p_mu = P2(a, b, mu)
    ok = np.array([j for j in np.where((p_mu >= 0.2) & (p_mu <= 0.8))[0] if j not in set(scr)])
    bins = np.minimum(((p_mu[ok] - 0.2) / 0.6 * 7).astype(int), 6); sel = strata_quota(bins, info[ok], K - n_s); rest = ok[sel]
    if len(rest) < K - n_s: rest = np.r_[rest, [j for j in np.argsort(-info) if j not in set(rest) | set(scr)][:K - n_s - len(rest)]]
    items = np.r_[scr, rest].astype(int)
    ths, sds = zip(*[theta_map(a, b, items, Y[x, items], mu, sd) for x in tst]); ths, sds = np.array(ths), np.array(sds)
    pred = np.array([P2(a, b, t).mean() for t in ths])
    return dict(items=items, theta=ths, sd=sds, pred=pred, a=a, b=b, mu=mu, sd_prior=sd, pred_affine=affine(Y, items, trn, tst, full))
def truescore_on_panel(Y, items, trn, tst):
    a, b, th_tr = fit_2pl(Y[trn]); ths = [theta_map(a, b, items, Y[x, items], 0.0, 2.0)[0] for x in tst]; return np.array([P2(a, b, t).mean() for t in ths])
def rank_groups(theta, sd, thr=0.9):
    order = np.argsort(-theta); groups = []; cur = [order[0]]
    for i in range(1, len(order)):
        p_prev, p_cur = order[i - 1], order[i]; pr = norm.cdf((theta[p_prev] - theta[p_cur]) / np.sqrt(sd[p_prev] ** 2 + sd[p_cur] ** 2))
        if pr > thr: groups.append(cur); cur = [p_cur]
        else: cur.append(p_cur)
    groups.append(cur); return groups
def declared_pairs_accuracy(theta, sd, truth, thr=0.9):
    n = len(theta); dec = cor = 0
    for i in range(n):
        for j in range(i + 1, n):
            pr = norm.cdf((theta[i] - theta[j]) / np.sqrt(sd[i] ** 2 + sd[j] ** 2))
            if pr > thr or pr < 1 - thr: dec += 1; cor += int((theta[i] > theta[j]) == (truth[i] > truth[j]))
    return dec / (n * (n - 1) / 2), (cor / dec if dec else np.nan)

def load_pta(tag):
    f = PTA_RESULTS / f"pta_{tag}_seed42.json"
    if not f.is_file(): return {}
    d = json.load(open(f)); out = {}
    for fo in d["folds"]:
        r = [x for x in fo["results"][0]["by_calib_frac"] if abs(x["calib_frac"] - 0.10) < 0.02][0]; out[int(fo["fold"])] = (np.array(r["true_full"]), np.array(r["pred_subset"]), np.array(r["pred_full"]))
    return out

def run(data, foldset, frac=0.10):
    d = DATA / data; Y = np.loadtxt(d / "matrix.csv", delimiter=","); meta = json.load(open(d / "metadata.json")); fi = {a["folder"]: i for i, a in enumerate(meta["agents"])}
    N = Y.shape[1]; K = int(round(N * frac)); full = Y.mean(1); pta = load_pta(foldset)
    rows = {}; per_fold_pred = {}
    for fp in sorted((DATA / "folds" / foldset).glob("fold_*.json")):
        m = json.load(open(fp)); k = int(m["fold"]); trn = np.array([fi[x["folder"]] for x in m["train_models"]]); tst = np.array([fi[x["folder"]] for x in m["test_models"]])
        if len(tst) < 5: continue
        t = full[tst]; strong = t >= 0.6; p_tr = Y[trn].mean(0)
        preds = {}
        st = strata_sel(p_tr, K); preds["strata[0,1]+affine"] = affine(Y, st, trn, tst, full); preds["strata[0,1]+truescore"] = truescore_on_panel(Y, st, trn, tst)
        preds["strata[0.1,0.5]+affine"] = affine(Y, strata_sel(p_tr, K, 0.1, 0.5), trn, tst, full); preds["nearest0.5+affine"] = affine(Y, np.argsort(np.abs(p_tr - 0.5))[:K], trn, tst, full)
        mid = np.where((p_tr >= 0.3) & (p_tr <= 0.7))[0]; mids = [affine(Y, rng.choice(mid, min(K, len(mid)), replace=False), trn, tst, full) for _ in range(30)]
        ours = our_method(Y, trn, tst, K, full); preds["OURS panel+affine"] = ours["pred_affine"]; preds["OURS full (panel+prior theta+truescore)"] = ours["pred"]
        if k in pta and len(pta[k][0]) == len(tst): preds["PTA-IRT (rebuilt S)"] = pta[k][1]; preds["PTA-IRT full-extrap"] = pta[k][2]
        dec, acc = declared_pairs_accuracy(ours["theta"], ours["sd"], t); groups = rank_groups(ours["theta"], ours["sd"])
        per_fold_pred[k] = (t, preds, strong, mids)
        for name, p in preds.items():
            rows.setdefault(name, []).append((kendalltau(t, p)[0], np.abs(p - t).mean(), kendalltau(t[strong], p[strong])[0] if strong.sum() > 3 else np.nan))
        rows.setdefault("mid30-70 rand+affine", []).append((np.mean([kendalltau(t, p)[0] for p in mids]), np.mean([np.abs(p - t).mean() for p in mids]), np.nanmean([kendalltau(t[strong], p[strong])[0] if strong.sum() > 3 else np.nan for p in mids])))
        rows.setdefault("_groups", []).append((dec, acc, len(groups), max(len(g) for g in groups), ours["mu"], ours["sd_prior"]))
    print(f"\n===== {data} / {foldset} @ {frac:.0%} (K={K}); test sizes {[len(json.load(open(f))['test_models']) for f in sorted((DATA / 'folds' / foldset).glob('fold_*.json'))]} =====")
    print(f"{'method':<40}{'tau per fold':<44}{'mean tau':>9}{'mean MAE':>9}{'strong tau':>11}")
    for name, v in rows.items():
        if name == "_groups": continue
        v = np.array(v); print(f"{name:<40}{' '.join(f'{x:.3f}' for x in v[:, 0]):<44}{np.nanmean(v[:, 0]):>9.3f}{np.nanmean(v[:, 1]):>9.4f}{np.nanmean(v[:, 2]):>11.3f}")
    g = np.array(rows["_groups"]); print(f"OURS rank groups (P>0.9): declared-pair share {g[:, 0].mean():.2f}, accuracy on declared {np.nanmean(g[:, 1]):.3f}, #groups per fold {g[:, 2].astype(int).tolist()}, largest group {g[:, 3].astype(int).tolist()}, cohort mu {np.round(g[:, 4], 2).tolist()}")
    # paired bootstrap of OURS full vs strongest baselines
    for other in ("strata[0,1]+affine", "strata[0.1,0.5]+affine", "PTA-IRT (rebuilt S)"):
        line, pooled = [], []
        for k, (t, preds, strong, mids) in per_fold_pred.items():
            if other not in preds: continue
            pa, pb = preds["OURS full (panel+prior theta+truescore)"], preds[other]; dd = []
            for _ in range(300):
                ix = rng.integers(0, len(t), len(t))
                if len(set(ix)) < 4: continue
                dd.append(kendalltau(t[ix], pa[ix])[0] - kendalltau(t[ix], pb[ix])[0])
            line.append(f"{np.mean(dd):+.3f}[{np.percentile(dd, 2.5):+.2f},{np.percentile(dd, 97.5):+.2f}]"); pooled.append(np.mean(dd))
        if line: print(f"  paired tau diff OURS − {other:<22}: " + "  ".join(line) + f"  | pooled {np.mean(pooled):+.3f}, wins {sum(p > 0 for p in pooled)}/{len(pooled)}")

if __name__ == "__main__":
    for data, fs in (("indep_verified", ("indep_verified_rolling", "indep_verified_famcv4")), ("indep_lite", ("indep_lite_rolling", "indep_lite_famcv4"))):
        for f in fs: run(data, f, 0.10)
    run("indep_verified", "indep_verified_rolling", 0.20); run("indep_verified", "indep_verified_famcv4", 0.20)
