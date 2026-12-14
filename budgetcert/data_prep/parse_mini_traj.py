"""mini-swe-agent .traj.json -> PTA-IRT summarizer record (quadruples). Handles tool-call (v1.1+) and text-bash formats."""
import json, re, sys
from pathlib import Path

def _bash_from_text(content: str):
    m = re.search(r"```bash\n([\s\S]*?)\n```", content or "")
    return (content[: m.start()].strip(), m.group(1).strip()) if m else (content or "", None)

def _tool_output(content: str):
    c = content or ""
    rc = re.search(r"<returncode>(.*?)</returncode>", c, re.DOTALL); out = re.search(r"<output>([\s\S]*?)</output>", c)
    if rc or out: return f"[returncode={rc.group(1).strip() if rc else '?'}]\n{out.group(1).strip() if out else ''}"
    return c

def traj_to_record(path: Path, task_goal: str, ground_truth: str) -> dict:
    d = json.load(open(path)); msgs = d.get("messages") or []; quads = []; step = 0
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") != "assistant": i += 1; continue
        reasoning = m.get("reasoning_content") or ""
        content = m.get("content") if isinstance(m.get("content"), str) else ""
        tool_name, params = "", ""
        tcs = m.get("tool_calls") or []
        if tcs:
            fn = tcs[0].get("function") or {}; tool_name = fn.get("name") or "bash"
            try: params = json.loads(fn.get("arguments") or "{}").get("command") or fn.get("arguments")
            except Exception: params = fn.get("arguments") or ""
            reasoning = (reasoning + "\n" + content).strip()
        else:
            thought, cmd = _bash_from_text(content)
            tool_name = "bash" if cmd else ""; params = cmd or ""
            reasoning = (reasoning + "\n" + thought).strip()
        result = ""
        if i + 1 < len(msgs) and msgs[i + 1].get("role") in ("tool", "user"):
            result = _tool_output(msgs[i + 1].get("content") if isinstance(msgs[i + 1].get("content"), str) else json.dumps(msgs[i + 1].get("content"))[:4000])
        quads.append({"step": step, "reasoning": reasoning, "tool_name": tool_name, "parameters": params, "result": result}); step += 1; i += 1
    info = d.get("info") or {}
    pred = info.get("submission") or ""
    if not pred and msgs and msgs[-1].get("role") == "exit": pred = msgs[-1].get("content") or ""
    exit_status = info.get("exit_status") or ""
    quality = "full" if quads else "eval_only"
    return {"instance_id": d.get("instance_id") or path.stem.replace(".traj", ""), "task_goal": task_goal, "ground_truth": ground_truth,
            "prediction": pred, "traj_quality": quality, "exit_status": exit_status, "quadruples": quads}

if __name__ == "__main__":
    rec = traj_to_record(Path(sys.argv[1]), "TASK", "GT")
    print(len(rec["quadruples"]), "quads; exit", rec["exit_status"], "; pred chars", len(rec["prediction"]))
    for q in rec["quadruples"][:3]: print(json.dumps({k: str(v)[:150] for k, v in q.items()}, ensure_ascii=False))
    print("last:", json.dumps({k: str(v)[:150] for k, v in rec["quadruples"][-1].items()}, ensure_ascii=False))
