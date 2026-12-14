"""证书的正式评测：只跑我们自己的方法。所有 baseline 由各自官方代码另跑（fluid_official.py、atlas_official.py、run_pta_ours.py）。

由 equal_hit4.py 去掉自写的 baseline 臂（Fluid 停止、ATLAS 停止、固定比例、随机）得到。我们方法的逻辑与种子不变。

协议（与三个官方 baseline 共用同一套划分）：
  划分      rep = 0..29，rng(20000+rep) 打乱 agent，前 75% 为已有 agent（校准），后 25% 为新 agent。
  真值      新 agent 在全题库上的通过率（TB2 为五次尝试的平均）。
  指标      Kendall τ-b（随机打破平局），命中 = τ ≥ τ*。
  选题      2PL（只在已有 agent 上拟合）+ Fisher 信息 + 曝光上限 0.3 + 有界网格 EAP。
  停止      事前证书：K 只由已有 agent 决定，看不到新 agent 的任何作答。

臂：
  cert_cal   证书 + 校准余量（已有 agent 内部 30 次分裂，误差的 1−α 分位，α=0.01）
  cert_mult  证书给出的 K 乘系数 c；c 在已有 agent 内部分裂上选"全部达标的最小一档"
  ours@α     事后比较用：α 网格，报第一个 30/30 的档
  mult@c     事后比较用：c 网格，报第一个 30/30 的档
另存每次划分在每个 K 上的实测 τ，供固定题数比较使用。

用法：python cert_eval.py <tag> [rep_from rep_to]；分块结果写 results/cert_eval/<tag>_r<from>-<to>.json。
"""
from budgetcert.paths import RESULTS, DATA, REPO_LEGACY_ROOT
import sys, collections, time, json
import numpy as np
from budgetcert.core.splits import get_split, n_reps      # 随机划分或按时间划分（tag@chrono）
from pathlib import Path
from scipy.stats import kendalltau

from budgetcert.core.method_v1 import fit_2pl, P2
from budgetcert.core.fit_auto import pick_lambda, AUTO
from budgetcert.core.method_v10 import fit_2pl_lam

ROOT = REPO_LEGACY_ROOT
G = np.linspace(-4, 4, 161)
import os
CAP = float(os.environ.get("CERT_CAP", "0.3"))   # 曝光上限；v8 起取消（CERT_CAP=99），见 VERSIONS.md
K0 = 4
OUT = RESULTS / ("cert_eval_full" if CAP < 1 else "cert_eval_nocap")   # 另存校准误差与内部曲线
CERT_LAM = os.environ.get("CERT_LAM", "cert")   # G3：证书用自己的内部验证选 λ（cert）或沿用预测用的 λ（pred）
CERT_INFO = os.environ.get("CERT_INFO", "raw")    # U2：discount = 用按日期的内部划分给信息曲线打折
CERT_VAR = os.environ.get("CERT_VAR", "cal")      # U1：robust = 用滚动窗口方差的 10% 分位替代校准集方差
SEL_INFO = os.environ.get("SEL_INFO", "point")    # Q5：post = 选题信息量对 θ 后验积分，而不是代入点估计
INNER = os.environ.get("CERT_INNER", "random")   # B1（IMPROVE_PLAN）：chrono = 内部验证也按时间切，镜像外层协议
if INNER == "chrono":
    OUT = RESULTS / "cert_eval_innerchrono"
if AUTO:
    OUT = Path(str(OUT) + ("_v11" if CERT_LAM == "cert" else "_v10"))   # G1/G3：收缩强度自适应
if CERT_VAR == "robust":
    OUT = Path(str(OUT) + "_rv")                 # U1 另存，绝不覆盖现有证书结果
if CERT_INFO == "discount":
    OUT = Path(str(OUT) + "_id")                 # U2 另存
REPS, JCAL = 30, 30
TARGETS = (0.75, 0.80, 0.85, 0.90)
ALPHAS = (0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.002)
MULTS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def load(tag):
    tag = tag.split("@")[0]                 # 划分方式后缀（@chrono）不影响数据
    if tag.startswith("hal:"):
        Y = (np.load(DATA / f"hal_matrices/{tag[4:]}_Y.npy") > 0.5).astype(float)
        return Y, Y.mean(1)
    if tag == "tb2x1":                    # 有重复：已有 agent 用 5 次取多数，新 agent 每题只跑 1 次（见 load_new）
        D = DATA / "indep_tbench2"
        P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        return (P > 0.5).astype(float), P.mean(1)
    if tag == "tb2":
        D = DATA / "indep_tbench2"
        P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        return (P > 0.5).astype(float), P.mean(1)
    if tag in ("indep_tbench", "indep_tbench3", "indep_tbench4", "indep_toolathlon") or tag.startswith("rsi_"):    # 事前确认集：与 TB 2.0 同一口径（多数标签，真值为通过率）
        D = DATA / f"{tag}"
        if (D / "successes.npy").exists():
            P = np.load(D / "successes.npy").astype(float) / np.load(D / "trials.npy").astype(float)
        else:
            P = np.loadtxt(D / "matrix.csv", delimiter=",")          # TB 1.0 只存了通过率矩阵
        return (P > 0.5).astype(float), P.mean(1)
    Y = np.loadtxt(DATA / f"{tag}/matrix.csv", delimiter=",")
    return Y, Y.mean(1)

def load_new(tag):
    """新 agent 的作答矩阵。只有 tb2x1 与已有 agent 的矩阵不同：每格一次真实尝试（matrix_single.csv，seed 2026 抽取）。"""
    tag = tag.split("@")[0]
    if tag == "tb2x1":
        return np.loadtxt(DATA / "indep_tbench2/matrix_single.csv", delimiter=",").astype(float)
    return None


def tau_tb(t, p, rng, J=12):
    return float(np.mean([kendalltau(t, p + rng.normal(0, 1e-9, len(p)))[0] for _ in range(J)])) if np.std(p) else np.nan


def replay(Y, rows, a, b, mu, sd, N, KMAX, seed):
    r2 = np.random.default_rng(seed)
    M = len(rows)
    used = [[] for _ in range(M)]; th = [mu] * M; info = [0.0] * M; shown = np.zeros(N)
    Qg = np.clip(P2(a[None, :], b[None, :], G[:, None]), 1e-6, 1 - 1e-6)
    lg, l1 = np.log(Qg), np.log(1 - Qg)
    IG = a[None, :] ** 2 * Qg * (1 - Qg)                               # (网格, 题)：每个 θ 格点上的 Fisher 信息
    ll = np.tile(-.5 * ((G - mu) / sd) ** 2, (M, 1))
    out = {}
    for K in range(1, KMAX + 1):
        for i in r2.permutation(M):
            ag = rows[i]
            free = np.setdiff1d(np.arange(N), used[i])
            if not len(free):
                continue
            if SEL_INFO == "post":                                    # Q5：信息量对 θ 的后验积分，而不是代入点估计
                wi = np.exp(ll[i] - ll[i].max()); wi /= wi.sum()
                I = wi @ IG[:, free]
            else:
                Q = P2(a[free], b[free], th[i]); I = a[free] ** 2 * Q * (1 - Q)
            I = I * np.exp(-8.0 * np.maximum(shown[free] / M - CAP, 0.0))
            j = int(free[np.argmax(I)])
            Qj = P2(a[j], b[j], th[i]); info[i] += float(a[j] ** 2 * Qj * (1 - Qj))
            used[i].append(j); shown[j] += 1
            y = Y[ag, j]
            ll[i] += y * lg[:, j] + (1 - y) * l1[:, j]
            w = np.exp(ll[i] - ll[i].max()); w /= w.sum()
            th[i] = float((w * G).sum())
        out[K] = (np.array(th), np.array(info))
    return out


def robust_var(Y, full, idx, tag, fitf, rep, width=0.25, stride=0.05, q=0.10):
    """U1：把给定的一批 agent 按日期排序，取宽度 25%、步长 5% 的滚动窗口，
    返回各窗口内能力方差的 10% 分位。没有日期时改用随机窗口（事前声明的退回方式）。"""
    from budgetcert.core.splits import date_order, is_chrono
    m = len(idx)
    w = max(6, int(round(width * m)))
    try:
        od = date_order(tag.split("@")[0])
        rank = {int(a): r for r, a in enumerate(od)}
        order = sorted(idx, key=lambda i: rank.get(int(i), 0))
    except Exception:
        order = list(np.random.default_rng(7100 + rep).permutation(idx))
    _, _, th_all = fitf(Y[np.asarray(order)])
    vs = []
    st = max(1, int(round(stride * m)))
    for s0 in range(0, max(1, m - w + 1), st):
        seg = th_all[s0:s0 + w]
        if len(seg) >= 6:
            vs.append(float(np.var(seg)))
    return float(np.quantile(vs, q)) if vs else float(np.var(th_all))


def cert_curve(var_th, info_curve, off, KMAX):
    c = {}
    for K in range(1, KMAX + 1):
        e = float(np.mean(1.0 / np.maximum(info_curve[K], 1e-6)))
        r = np.sqrt(max(var_th, 1e-9) / (var_th + e))
        c[K] = 2 / np.pi * np.arcsin(min(r, 1.0)) + off
    return c


TAG = None


def pick_lambda_cert(Y, full, trn, rep, N, KMAX):
    """G3：在校准 agent 内部切 3 次，对每个 λ 走完整证书流程，取 |预测 − 实测| 平均最小者。"""
    from budgetcert.core.fit_auto import LAMS
    rng = np.random.default_rng(880 + rep); best, bl = None, np.inf
    splits = []
    for j in range(3):
        q = np.random.default_rng(6100 + 10 * rep + j).permutation(len(trn)); nB = max(4, len(trn) // 4)
        splits.append((trn[q[nB:]], trn[q[:nB]]))
    for lam in LAMS:
        errs = []
        for j, (A, B) in enumerate(splits):
            if len(A) < 8:
                continue
            aA, bA, thA = fit_2pl_lam(Y[A], lam)
            muA, sdA, varA = float(thA.mean()), float(thA.std()), float(thA.var())
            rA = replay(Y, A, aA, bA, muA, sdA, N, KMAX, 63000 + rep * 100 + j)
            rB = replay(Y, B, aA, bA, muA, sdA, N, KMAX, 64000 + rep * 100 + j)
            offA = tau_tb(full[A], rA[KMAX][0], rng) - cert_curve(varA, {K: rA[K][1] for K in rA}, 0.0, KMAX)[KMAX]
            cA = cert_curve(varA, {K: rA[K][1] for K in rA}, offA, KMAX)
            errs += [abs(cA[K] - tau_tb(full[B], rB[K][0], rng, J=4)) for K in range(K0, KMAX + 1, max(1, KMAX // 20))]
        if errs and np.mean(errs) < bl:
            bl, best = float(np.mean(errs)), lam
    return best or 10.0


def one_rep(Y, full, rep, m=None):
    rng = np.random.default_rng(555 + rep)
    n, N = Y.shape
    KMAX = N
    trn, tst = get_split(TAG, n, rep)
    YN = load_new(TAG)
    if YN is not None:
        Y = Y.copy(); Y[tst] = YN[tst]
    if m is not None:
        trn = trn[:m]            # 校准压缩：新 agent 不变，已有 agent 取同一排列的前 m 个（嵌套子集）
    nt = len(tst)
    LAM = pick_lambda(Y, trn, rep) if AUTO else 10.0
    if AUTO and CERT_LAM == "cert":      # G3：按"证书预测曲线与实测的偏差"选 λ（只用校准 agent）
        LAM = pick_lambda_cert(Y, full, trn, rep, N, KMAX)
    fitf = (lambda Z: fit_2pl_lam(Z, LAM)) if AUTO else fit_2pl
    a, b, th_tr = fitf(Y[trn])
    mu, sd0 = float(th_tr.mean()), float(th_tr.std())
    var_tr = float(th_tr.var())
    if CERT_VAR == "robust":                       # U1：按日期滚动窗口取方差的 10% 分位（只用校准 agent）
        var_tr = robust_var(Y, full, trn, tag, fitf, rep)

    # 事前证书：只用已有 agent 自己的信息曲线
    tr = replay(Y, trn, a, b, mu, sd0, N, KMAX, 30000 + rep)
    info_tr = {K: tr[K][1] for K in tr}
    disc = []                                     # U2：内部按日期划分上"实际/预测"的信息比

    # 校准：已有 agent 内部切 A（拟合）/ B（模拟新 agent，规模等于新 agent 数），走完整管线
    errs = collections.defaultdict(list)
    ihit = collections.defaultdict(list)
    inner = []                                   # 每次内部分裂的 (cA, tB) 曲线
    inner_splits = []
    if INNER == "chrono":                         # 已有 agent（按日期排序）内部：最早 (50+5k)% 拟合，紧随其后 25% 当新 agent
        c_ = len(trn)
        for k in range(6):
            cc, ww = int(round((0.50 + 0.05 * k) * c_)), int(round(0.25 * c_))
            inner_splits.append((trn[:cc], trn[cc:cc + ww]))
    else:
        for j in range(JCAL):
            g = np.random.default_rng(5000 + rep * 100 + j)
            q = g.permutation(len(trn))
            nB = max(6, min(nt, len(trn) // 3))
            inner_splits.append((trn[q[nB:]], trn[q[:nB]]))
    for j, (A, Bs) in enumerate(inner_splits):
        if len(A) < 8:
            continue
        aA, bA, thA = fitf(Y[A])
        muA, sdA = float(thA.mean()), float(thA.std())
        varA = float(thA.var()) if CERT_VAR != "robust" else robust_var(Y, full, A, tag, fitf, rep)
        rA = replay(Y, A, aA, bA, muA, sdA, N, KMAX, 61000 + rep * 100 + j)
        rB = replay(Y, Bs, aA, bA, muA, sdA, N, KMAX, 62000 + rep * 100 + j)
        offA = tau_tb(full[A], rA[KMAX][0], rng) - cert_curve(varA, {K: rA[K][1] for K in rA}, 0.0, KMAX)[KMAX]
        cA = cert_curve(varA, {K: rA[K][1] for K in rA}, offA, KMAX)
        tB = {K: tau_tb(full[Bs], rB[K][0], rng, J=4) for K in range(1, KMAX + 1)}
        for K in range(1, KMAX + 1):
            errs[K].append(cA[K] - tB[K])
        inner.append(([round(float(cA[K]), 4) for K in range(1, KMAX + 1)], [round(float(tB[K]), 4) for K in range(1, KMAX + 1)]))
        for tgt in TARGETS:
            baseA = next((K for K in range(K0, KMAX + 1) if cA[K] >= tgt), KMAX)
            for mm in MULTS:
                ihit[(tgt, mm)].append(tB[int(min(KMAX, np.ceil(baseA * mm)))] >= tgt)
        if CERT_INFO == "discount":               # U2：B（更晚的 agent）实际拿到的信息 / A 预测的信息
            disc.append([float(np.mean(rB[K][1]) / max(float(np.mean(rA[K][1])), 1e-9)) for K in range(1, KMAX + 1)])

    delta = 1.0
    if CERT_INFO == "discount" and disc:
        D = np.asarray(disc)                      # (内部划分数, KMAX)
        delta = float(np.quantile(D, 0.10))       # 单一标量折扣，取 10% 分位（事前写死）
        info_tr = {K: info_tr[K] * delta for K in info_tr}
    off_tr = tau_tb(full[trn], tr[KMAX][0], rng) - cert_curve(var_tr, info_tr, 0.0, KMAX)[KMAX]
    cert_pre = cert_curve(var_tr, info_tr, off_tr, KMAX)

    # 部署：K 已经定下，之后才对新 agent 施测
    te = replay(Y, tst, a, b, mu, sd0, N, KMAX, 40000 + rep)
    obs = {K: tau_tb(full[tst], te[K][0], rng) for K in range(1, KMAX + 1)}
    res = dict(rep=rep, lam=float(LAM), n_cal=int(len(trn)), n_new=int(nt), delta=float(delta), obs_tau=[obs[K] for K in range(1, KMAX + 1)],
               cert_pre=[float(cert_pre[K]) for K in range(1, KMAX + 1)], inner=inner, targets={})
    for tgt in TARGETS:
        ks = [K for K in range(1, KMAX + 1) if obs[K] >= tgt]
        base = next((K for K in range(K0, KMAX + 1) if cert_pre[K] >= tgt), KMAX)
        d = dict(oracle=ks[0] if ks else None, base=base, ours={}, mult={})
        for al in ALPHAS:
            # 已有 agent 太少、内部分裂一次都做不了时，没有余量可言：退回买满题库
            m = {K: (float(np.percentile(errs[K], 100 * (1 - al))) if errs[K] else np.inf) for K in range(1, KMAX + 1)}
            st = next((K for K in range(K0, KMAX + 1) if cert_pre[K] - m[K] >= tgt), KMAX)
            d["ours"][str(al)] = [bool(obs[st] >= tgt), st]
        for mm in MULTS:
            st = int(min(KMAX, np.ceil(base * mm)))
            d["mult"][str(mm)] = [bool(obs[st] >= tgt), st]
        m_ = next((mm for mm in MULTS if ihit[(tgt, mm)] and all(ihit[(tgt, mm)])), None)
        Km = KMAX if m_ is None else int(min(KMAX, np.ceil(base * m_)))
        d["cert_mult"] = [bool(obs[Km] >= tgt), Km, m_]
        d["cert_cal"] = d["ours"]["0.01"]
        res["targets"][str(tgt)] = d
    return res


if __name__ == "__main__":
    tag = sys.argv[1]
    TAG = tag
    r0, r1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, REPS)
    m = int(sys.argv[4]) if len(sys.argv) > 4 else None
    Y, full = load(tag)
    OUT.mkdir(parents=True, exist_ok=True)
    suf = f"_m{m}" if m is not None else ""
    t0 = time.time()
    rows = []
    for rep in range(r0, r1):
        rows.append(one_rep(Y, full, rep, m))
        print(f"{tag}{suf} rep {rep} done ({time.time()-t0:.0f}s)", flush=True)
        (OUT / f"{tag.replace(':', '')}{suf}_r{r0:02d}-{r1:02d}.json").write_text(json.dumps(rows))
