# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""A conversation at depth through `qwen serve`: a needle prompt (qwen4_needles.py) as turn 1, then appends
of growing size (a short question, then about 600, 2,600 and 3,800 tokens of pasted text) and a long
generation, so serve's per-turn prefill, reuse and decode at depth are measured.
usage: qwen4_long_session.py BASE PROMPT.txt OUT.jsonl REPO_DIR   (REPO_DIR supplies the pasted text;
start the server with --max-context-tokens above the prompt plus about 9,000)"""
import json, sys, time, urllib.request
from pathlib import Path
base, prompt_file, out, repo = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
text = prompt_file.read_text()
pre = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
suf = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
assert text.startswith(pre) and text.endswith(suf)
user1 = text[len(pre):-len(suf)]
model = json.loads(urllib.request.urlopen(base + "/v1/models").read())["data"][0]["id"]
doc = (repo / "docs/QWEN4-BRINGUP.md").read_text() + (repo / "docs/SERVE.md").read_text()[:60000]
history = [{"role": "user", "content": user1}]
turns = [
    (None, 64),
    ("Thanks. Reply with only the number of unrelated records you saw before the ratified entry, as best you can estimate.", 64),
    ("Here is a pasted excerpt; summarise it in one sentence.\n\n" + doc[:1800], 96),
    ("Here is a pasted excerpt; list three facts from it.\n\n" + doc[1800:8800], 160),
    ("Here is a pasted excerpt; what is it about?\n\n" + doc[8800:22800], 160),
    ("Now write a detailed explanation, about 500 words, of how a registry of launch codes could be ratified and audited.", 700),
]
fo = open(out, "a")
for i, (msg, maxtok) in enumerate(turns, 1):
    if msg is not None:
        history.append({"role": "user", "content": msg})
    body = {"model": model, "input": history, "reasoning": {"effort": "off"}, "max_output_tokens": maxtok,
            "temperature": 0, "stream": False, "x_qwen": {"stats": True}}
    req = urllib.request.Request(base + "/v1/responses", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    r = json.loads(urllib.request.urlopen(req, timeout=7200).read())
    wall = time.perf_counter() - t0
    reply = "".join(p["text"] for it in r["output"] if it["type"] == "message" for p in it["content"])
    u = r["usage"]
    rec = {"turn": i, "wall_s": wall, "input_tokens": u["input_tokens"], "cached_tokens": u["input_tokens_details"]["cached_tokens"],
           "output_tokens": u["output_tokens"], "matched": r.get("x_qwen", {}).get("matched_tokens"), "status": r["status"], "reply": reply[:200]}
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(json.dumps(rec)[:300], flush=True)
    history.append({"role": "assistant", "content": reply})
