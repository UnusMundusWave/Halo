#!/usr/bin/env python3
"""Author: UnusMundusWave
Speeds of one conversation, with what a reader needs to judge them: the tokens really in the context, those reused from the cache, the drafts accepted. It asks a server that is already running:

    halo-mistral serve --port 8090 --seats 1 --ctx 81920 --mtp 3 --model model.gguf 2> server.log
    python tools/measure.py --port 8090 --log server.log --out nano-3.jsonl [--passes 5] [--levels 500,4000,16000,64000]

Started again with the same file, it goes on where it stopped. Every time is taken here: TTFT = from the request to the first token; decode = (tokens - 1) / (last token - first token).
Temperature 0, no thinking. "cold": the prompt starts with a line of its own, so nothing can come from the cache. "warm": the next question of the same conversation. Drafts are read in the log of the server."""
import argparse, json, re, statistics as st, time, urllib.request
from pathlib import Path

SHORT = {"code": "Write a C++ header with a small Vec3 struct: addition, subtraction, scaling, dot, cross, length. Only the code.", "list": "Write the numbers from 1 to 60 in words, one per line, with their number in front.",
         "sky": "Explain in about 150 words why the sky is blue.", "story": "Tell the story of a lighthouse keeper who finds a letter in a bottle."}
LINE = re.compile(r"prompt (\d+) \(reused (\d+)\) in ([\d.]+) s; (\d+) tokens at ([\d.]+) t/s; drafts accepted (\d+)/(\d+)")
p = argparse.ArgumentParser(); p.add_argument("--port", type=int, default=8090); p.add_argument("--log", default=""); p.add_argument("--out", required=True); p.add_argument("--passes", type=int, default=5); p.add_argument("--levels", default="500,4000,16000,64000"); a = p.parse_args()


def post(path, body, wait=600): return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=wait)
def told(): return LINE.findall(Path(a.log).read_text(encoding="utf8", errors="replace")) if a.log else []
def count(text): return json.load(post("/v1/messages/count_tokens", {"model": "x", "messages": [{"role": "user", "content": text}]}))["input_tokens"]


def ask(messages, most):
    before, first, last, use, text = len(told()), None, None, {}, ""; start = time.perf_counter()
    with post("/v1/chat/completions", {"model": "x", "messages": messages, "max_tokens": most, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "none"}) as answer:
        for line in answer:
            if not line.startswith(b"data:") or b"[DONE]" in line: continue
            event = json.loads(line[5:]); use = event.get("usage") or use
            for choice in event.get("choices") or []:
                if piece := (choice.get("delta") or {}).get("content"): last = time.perf_counter(); first = first or last; text += piece
    read, wrote = use.get("prompt_tokens", 0), use.get("completion_tokens", 0)
    if first is None or not read or not wrote: raise SystemExit("answer cut or empty: nothing kept")
    for _ in range(30):         # the server writes its own line right after the answer
        if not a.log or len(told()) > before: break
        time.sleep(.1)
    own = told()[before:]; cached = (use.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {"read": read, "cached": cached, "wrote": wrote, "first": first - start, "whole": last - start, "reading": (read - cached) / (first - start), "writing": (wrote - 1) / (last - first) if wrote > 1 and last > first else None,
            "accepted": int(own[-1][5]) if own else 0, "drafted": int(own[-1][6]) if own else 0, "text": text}


source = "".join(f"\n=== {f.as_posix()} ===\n{f.read_text(encoding='utf8')}" for f in sorted([*Path("src").rglob("*.cppm"), *Path("src").rglob("*.cpp")], key=lambda f: f.as_posix())); texts = {}
for level in [int(x) for x in a.levels.split(",") if x]:         # a text of the length wanted, in tokens of this model
    size = level * 3
    for _ in range(4): size = min(len(source), int(size * (level - 40) / count(source[:size])))
    texts[f"{level}"] = source[:source.rfind("\n", 0, size)]
out = Path(a.out); rows = [json.loads(x) for x in out.read_text(encoding="utf8").splitlines()] if out.exists() else []; done = {(r["pass"], r["name"]) for r in rows}; names = [*SHORT, *texts]
ask([{"role": "user", "content": "Read this, then say OK.\n\n" + source[500:6000]}], 8)         # the first request pays for the start
for turn in range(1, a.passes + 1):
    for name in names if turn % 2 else names[::-1]:
        if (turn, name) in done: continue
        talk = [{"role": "user", "content": f"[pass {turn}, {name}] " + (SHORT[name] if name in SHORT else texts[name] + "\n\nIn about 150 words, say what this code does.")}]; new = [ask(talk, 200) | {"state": "cold"}]
        if name in texts: new.append(ask([*talk, {"role": "assistant", "content": new[0]["text"]}, {"role": "user", "content": "Which part would you test first, and why? Two sentences."}], 100) | {"state": "warm"})
        new = [{"pass": turn, "name": name} | r for r in new]; rows += new
        with out.open("a", encoding="utf8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
show = lambda v, k: f"{st.median(v):,.{k}f} ({min(v):,.{k}f} to {max(v):,.{k}f})" if v else "-"
print("| | Context | Reused | TTFT, s | Decode, t/s | MTP accepted | Total, s |\n|---|---|---|---|---|---|---|")
for name in names:
    for state in ("cold", "warm"):
        if v := [r for r in rows if r["name"] == name and r["state"] == state]:
            tried = sum(r["drafted"] for r in v); print(f"| {name}, {state} | {st.median(r['read'] for r in v):,.0f} | {st.median(r['cached'] for r in v):,.0f} | {show([r['first'] for r in v], 2)} | {show([r['writing'] for r in v if r['writing']], 1)} | {f'{100 * sum(r['accepted'] for r in v) / tried:.0f} %' if tried else 'none'} | {show([r['whole'] for r in v], 1)} |")
