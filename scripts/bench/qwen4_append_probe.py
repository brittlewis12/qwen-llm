# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Agent-shaped append sweep for `qwen serve`: the prompt and tools of
qwen4_agent_session.py, effort off, short outputs; every tool result is a slice
of repo text of a scheduled size, so the append per request is controlled.

usage: qwen4_append_probe.py BASE REPO OUT.jsonl CHARS[,CHARS...] [CYCLES] [EFFORT]
Run the server with RUST_LOG=warn,qwen_diag=debug and read the `serve prefill:`
and `serve phases:` lines for per-command GPU time and prefill time."""
import json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_agent_session as a

base, repo, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sizes = [int(x) for x in sys.argv[4].split(",")]  # chars per tool result
cycles = int(sys.argv[5]) if len(sys.argv) > 5 else 1
effort = sys.argv[6] if len(sys.argv) > 6 else "off"
model = json.loads(urllib.request.urlopen(base + "/v1/models").read())["data"][0]["id"]
instructions = a.build_instructions(repo)
filler = (repo / "docs/QWEN4-BRINGUP.md").read_text() + (repo / "docs/PERF-ROADMAP.md").read_text()
history = [{"role": "user", "content": a.QUESTIONS[0]}]
schedule = sizes * cycles
fo = open(out, "a")
cursor = 0
for turn, n in enumerate([None] + schedule, 1):
    body = {"model": model, "instructions": instructions, "input": history, "tools": a.TOOLS,
            "reasoning": {"effort": effort}, "stream": True, "max_output_tokens": 400,
            "x_qwen": {"seed": 5000 + turn, "stats": True}}
    final, marks = a.post_stream(base, body)
    u = final["usage"]
    items = final["output"]
    calls = [i for i in items if i["type"] == "function_call"]
    rec = {"turn": turn, "scheduled_chars": n, "status": final["status"], "input": u["input_tokens"],
           "cached": u["input_tokens_details"]["cached_tokens"], "out": u["output_tokens"],
           "matched": final.get("x_qwen", {}).get("matched_tokens"), "done_s": marks["done"], "calls": len(calls)}
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(rec, flush=True)
    for item in items:
        if item["type"] == "reasoning":
            history.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "".join(p["text"] for p in item["content"])}]})
        elif item["type"] == "message":
            history.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "".join(p["text"] for p in item["content"])}]})
        elif item["type"] == "function_call":
            history.append({k: item[k] for k in ("type", "call_id", "name", "arguments")})
    if turn > len(schedule):
        break
    size = schedule[turn - 1]
    chunk = filler[cursor:cursor + size]; cursor = (cursor + size) % (len(filler) - 30000)
    if calls:
        for c in calls:
            history.append({"type": "function_call_output", "call_id": c["call_id"], "output": chunk})
    else:
        history.append({"role": "user", "content": "Continue with the next check. Details: " + chunk})
