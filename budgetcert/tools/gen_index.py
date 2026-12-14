"""生成 INDEX.md：把每个脚本连到它在 RESULTS.md 里的小节。

手写的索引一定会过期，因为写实验的时候没人回头改索引。这里改成从 RESULTS.md 反向抽：
只要小节里用反引号写了脚本名（我们一直是这么写的），索引就自动是对的。
标题里带"撤回"的小节会被打上标记，免得有人引用已经被推翻的数字。
"""
from budgetcert.paths import REPO, RESULTS
import re
from pathlib import Path

H = REPO
LABEL = {"lib": "共用库", "data": "数据抓取与构建", "experiment": "实验",
         "figs": "作图", "audit": "审计与投稿前检查", "report": "汇总"}
ORDER = ["lib", "data", "experiment", "figs", "audit", "report"]
PREFIX = (("fetch_", "data"), ("build_", "data"), ("download_", "data"), ("parse_", "data"),
          ("fig", "figs"), ("make_figs", "figs"), ("audit_", "audit"), ("fix_", "audit"),
          ("method_v", "lib"), ("summarize_", "report"), ("run_", "experiment"))
TOOLS = {"preflight.py", "release_manifest.py", "add_figrefs.py", "gen_index.py"}


def bucket(f):
    if f in TOOLS:
        return "audit"
    for pre, b in PREFIX:
        if f.startswith(pre):
            return b
    return "experiment"


def main():
    mapping = {}
    for sec in re.split(r"\n(?=## )", (H / "docs" / "log" / "RESULTS.md").read_text()):
        head = sec.split("\n", 1)[0].strip()
        if not head.startswith("## "):
            continue
        for f in sorted(set(re.findall(r"`([A-Za-z0-9_]+\.py)`", sec))):
            mapping.setdefault(f, []).append(head[3:].strip())

    out = [Path(__file__).with_name("INDEX_HEADER.md").read_text()] if \
        H.joinpath("INDEX_HEADER.md").exists() else [HEADER]
    # every module under budgetcert/ (archive included), grouped by subpackage; RESULTS.md cites bare file names
    files = sorted((p.parent.name, p.name) for p in (H / "budgetcert").rglob("*.py")
                   if p.name != "__init__.py" and "__pycache__" not in p.parts)
    rows = [(sub, f, mapping.get(f, [])) for sub, f in files]
    for sub in sorted({r[0] for r in rows}, key=lambda x: (x == "archive", x)):
        rs = [r for r in rows if r[0] == sub]
        out += [f"\n## budgetcert/{sub}（{len(rs)}）\n", "| 脚本 | RESULTS 小节 |", "|---|---|"]
        for _, f, ts in rs:
            cell = "<br>".join(("**[撤回]** " if "撤回" in t else "") + t[:64] for t in ts) \
                if ts else "*未在 RESULTS 中引用*"
            out.append(f"| `{f}` | {cell} |")
    out += ["\n\n## 说明\n", "`budgetcert/archive/` 是早期方法版本与被否定的实验，保留可复核；`archive/pilots/` 是最早的探索脚本。\n"]
    (H / "docs" / "log" / "INDEX.md").write_text("\n".join(out) + "\n")
    print("INDEX.md:", len(rows), "脚本，", sum(1 for r in rows if r[2]), "个已连到小节")


HEADER = """# 代码索引

`budgetcert/` 下每个脚本对应 `docs/log/RESULTS.md` 的哪一节。**这张表由 `gen_index.py` 自动生成**，
数据源是 RESULTS.md 里的反引号文件名，所以只要写实验时把脚本名写进小节，索引就不会过期。

- 标着 **[撤回]** 的小节其结论已被后续实验推翻，脚本保留是为了可复核，**不要引用它的数字**。
- "未在 RESULTS 中引用"多数是工具脚本（抓数据、作图、审计），不是死代码。

---
"""

main()
