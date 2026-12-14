"""所有实验共用的 agent 划分。

tag 的写法：
  <base>            随机划分：rep = 0..29，rng(20000+rep) 打乱，前 75% 已有 agent，后 25% 新 agent（此前全部实验的协议）
  <base>@chrono     按时间划分：agent 按提交日期排序（同日按目录名），rep = 0..5：
                    已有 agent = 最早的 (50 + 5·rep)%，新 agent = 紧随其后的 25%；rep = 5 即"最早 75% → 最新 25%"。
                    只有带日期的 benchmark 可用：indep_verified、indep_lite（目录名即提交日期）、tb2 / tb2x1（metadata 的 date）。
"""
from budgetcert.paths import DATA, REPO_LEGACY_ROOT
import json
import numpy as np
from pathlib import Path

ROOT = REPO_LEGACY_ROOT
DATE_SRC = {"indep_verified": "indep_verified/metadata.json", "indep_lite": "indep_lite/metadata.json",
            "tb2": "indep_tbench2/metadata.json", "tb2x1": "indep_tbench2/metadata.json",
            # 事前确认集（09-12 判据更正后新增）
            "indep_full": "indep_full/metadata.json", "indep_tbench": "indep_tbench/metadata.json",
            "indep_tbench3": "indep_tbench3/metadata.json", "indep_tbench4": "indep_tbench4/metadata.json"}


def base_tag(tag):
    return tag.split("@")[0]


def is_fold4(tag):
    return "@fold4" in tag


def fold4_reps(tag):
    """@fold4 = one 4-fold partition; @fold4x<R> = R independent partitions, 4R folds in all."""
    w = tag.split("@fold4")[1]
    return int(w[1:]) if w.startswith("x") else 1


def is_chrono(tag):
    return "@chrono" in tag


def chrono_window(tag):
    """<base>@chrono:recentM → ("recent", M)；<base>@chrono:randM → ("rand", M)；否则 None。
    时间划分的校准池只取 cutoff 之前最近的 M 个 agent（recent），或从 cutoff 之前的 agent 里随机抽 M 个（rand，
    控制池大小的对照，种子 70000+rep）。新 agent 集合与 @chrono 完全相同。"""
    if "@chrono:" not in tag:
        return None
    w = tag.split("@chrono:")[1]
    kind = "recent" if w.startswith("recent") else "rand"
    return kind, int(w[len(kind):])


def n_reps(tag):
    return 4 * fold4_reps(tag) if is_fold4(tag) else (6 if is_chrono(tag) else 30)


def date_order(tag):
    b = base_tag(tag)       # rsi_* (self-improvement data, built outside this repository): dates in <tag>/metadata.json
    ags = json.loads((DATA / (DATE_SRC[b] if b in DATE_SRC else f"{b}/metadata.json")).read_text())["agents"]
    keys = [(str(a["date"]), a["folder"]) for a in ags]
    return np.array(sorted(range(len(ags)), key=lambda i: keys[i]))


def get_split(tag, n, rep):
    if is_fold4(tag):
        # proper 4-fold cross-validation: one fixed permutation cut into four disjoint quarters, so every agent is a
        # new agent exactly once. Fold sizes differ by at most one; the seed is fixed and never chosen by outcome.
        r, k = divmod(rep, 4)                       # r indexes the partition, k the fold inside it
        order = np.random.default_rng(40000 + r).permutation(n)
        cuts = [int(round(c * n / 4)) for c in range(5)]
        tst = np.sort(order[cuts[k]:cuts[k + 1]])
        return np.sort(np.setdiff1d(order, tst)), tst
    if is_chrono(tag):
        order = date_order(tag)
        assert len(order) == n
        c = int(round((0.50 + 0.05 * rep) * n)); w = int(round(0.25 * n))
        trn, tst = order[:c], order[c:c + w]
        win = chrono_window(tag)
        if win is not None:
            kind, m = win; m = min(m, c)
            trn = trn[-m:] if kind == "recent" else np.sort(np.random.default_rng(70000 + rep).choice(trn, size=m, replace=False))
        return trn, tst
    import os
    pm = np.random.default_rng(int(os.environ.get("SPLIT_BASE", "20000")) + rep).permutation(n)   # U5：换一组种子重抽划分
    return pm[: int(.75 * n)], pm[int(.75 * n):]
