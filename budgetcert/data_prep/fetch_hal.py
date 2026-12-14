"""把 HAL 的逐题成败抓下来，用作第一篇 §89 的额外 benchmark。

HAL 没有逐格重复（279 个配置里 260 个只跑一次），所以它帮不了 §88 与 §90 那两条依赖重复的结论。
但 §89 的端到端停止规则对比只需要一个 agent×题的 0/1 矩阵，HAL 正好能把它从三个 benchmark
（其中两个是 SWE-bench 变体）扩到七个、覆盖客服/网页/科学等新领域。

发布形式是每个提交一个 60–600 MB 的 zip，里面只有一个加密 JSON。口令 `hal1234` 硬编码在
hal/utils/decrypt.py，加密是防自动爬取的混淆而不是保密。我要的只是 results.successful_tasks /
failed_tasks 这两个列表，所以下载→解密→只留结果→立刻删 zip，磁盘占用可以忽略。
"""
from budgetcert.paths import DATA
import json, base64, zipfile, io, sys, time, urllib.request, collections
from pathlib import Path
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

OUT = (DATA / "hal"); OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://huggingface.co/datasets/agent-evals/hal_traces/resolve/main/"
WANT = sys.argv[1:] or ["scienceagentbench", "taubench", "browser-use", "corebench"]


def listing():
    r = urllib.request.Request("https://huggingface.co/api/datasets/agent-evals/hal_traces?blobs=true",
                               headers={"User-Agent": "curl/8"})
    d = json.load(urllib.request.urlopen(r, timeout=120))
    return [(s["rfilename"], s.get("size") or 0) for s in d["siblings"] if s["rfilename"].endswith(".zip")]


def decrypt(blob):
    z = zipfile.ZipFile(io.BytesIO(blob))
    enc = json.load(z.open(z.namelist()[0]))
    salt = base64.b64decode(enc["salt"])
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=480000)
    key = base64.urlsafe_b64encode(kdf.derive(b"hal1234"))
    return json.loads(Fernet(key).decrypt(base64.b64decode(enc["encrypted_data"])).decode())


files = [(f, s) for f, s in listing() if any(f.startswith(w) for w in WANT)]
files.sort(key=lambda x: x[1])
print(f"要抓 {len(files)} 个提交，合计 {sum(s for _, s in files)/1e9:.1f} GB（只留结果，zip 用完即删）",
      flush=True)
ok = bad = 0
t0 = time.time()
for i, (f, sz) in enumerate(files):
    dst = OUT / (f[:-len("_UPLOAD.zip")] + ".json")
    if dst.exists():
        ok += 1; continue
    try:
        r = urllib.request.Request(BASE + f, headers={"User-Agent": "curl/8"})
        blob = urllib.request.urlopen(r, timeout=900).read()
        d = decrypt(blob)
        res = d.get("results", {})
        keep = {
            "config": d.get("config", {}),
            "successful_tasks": res.get("successful_tasks", []),
            "failed_tasks": res.get("failed_tasks", []),
            "accuracy": res.get("accuracy"),
            "total_cost": d.get("total_cost"),
            "n_eval": len(d.get("raw_eval_results", {}) or {}),
        }
        dst.write_text(json.dumps(keep))
        ok += 1
        del blob
    except Exception as e:
        bad += 1
        print(f"  失败 {f}: {type(e).__name__} {e}", flush=True)
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(files)}  成功 {ok} 失败 {bad}  {time.time()-t0:.0f}s", flush=True)

print(f"\n完成：成功 {ok}，失败 {bad}，用时 {time.time()-t0:.0f}s")
# 汇总每个 benchmark 拿到多少 agent、多少题
agg = collections.defaultdict(lambda: [0, set()])
for p in OUT.glob("*.json"):
    d = json.loads(p.read_text())
    b = d["config"].get("benchmark_name") or p.name.split("_")[0]
    agg[b][0] += 1
    agg[b][1] |= set(d["successful_tasks"]) | set(d["failed_tasks"])
print(f"\n{'benchmark':28}{'提交数':>8}{'题数':>8}")
for b, (c, ts) in sorted(agg.items(), key=lambda x: -x[1][0]):
    print(f"{b:28}{c:>8}{len(ts):>8}")
