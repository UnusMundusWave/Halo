#!/usr/bin/env python3
"""Author: UnusMundusWave
Halo and llama.cpp in turn, on the same model file. llama-server and Halo get the same tokens; llama-bench draws its own. Usage: compare_llama.py <llama.cpp folder> <model.gguf> <steps>
Steps, in order and separated by commas: halo:<pass>, bench:<ub>, server:<drafts>, drafts from 0 to 3. The raw figures go to build/compare/<llama.cpp folder>/."""
import json, re, subprocess, sys, time, urllib.request
from pathlib import Path

LLAMA, MODEL, STEPS = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
OUT, T0, PORT = Path("build/compare") / LLAMA.name, time.time(), 8123
OUT.mkdir(parents=True, exist_ok=True)
say = lambda *x: print(f"{time.time() - T0:5.0f} s", *x, flush=True)

def random_tokens(n):  # the same list as Parity.cppm
    r, v = 7, []
    for _ in range(n): r = (r * 1664525 + 1013904223) & 0xFFFFFFFF; v.append(1000 + (r >> 8) % 100000)
    return v

SKY = ('[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Explique en cinq phrases pourquoi le ciel est bleu, '
       'puis écris une fonction Rust qui calcule la suite de Fibonacci.[/INST]')

def bench(k):
    r = subprocess.run([LLAMA / "llama-bench.exe", "-m", MODEL, "-ngl", "99", "-fa", "on", "-b", str(max(2048, int(k))), "-ub", k, "-p", "512,4096", "-n", "100", "-r", "3", "-o", "jsonl"], capture_output=True, text=True)
    (OUT / f"bench-{k}.jsonl").write_text(r.stdout)
    for l in r.stdout.splitlines():
        if l.startswith("{"): d = json.loads(l); say("llama-bench", f"ub {d['n_ubatch']}", f"read {d['n_prompt']}: {d['avg_ts']:.0f} t/s" if d["n_prompt"] else f"write {d['n_gen']}: {d['avg_ts']:.2f} t/s")
    if r.returncode: say("llama-bench failed", r.stderr[-600:])

def halo(k):
    r = subprocess.run(["./build/win/halo-mistral.exe", "parity", "--only", "ciel,hasard512,hasard4096", "--out", str(OUT / f"halo-{k}.json"), "--n", "100"], capture_output=True, text=True, timeout=200)
    lines = [l for l in re.split(r"[\r\n]", r.stdout + r.stderr) if "t/s" in l]
    (OUT / f"halo-{k}.log").write_text("\n".join(lines))
    for l in lines: say("halo", l[:110])

def server(k):
    log = open(OUT / f"server-{k}.log", "w")
    p = subprocess.Popen([LLAMA / "llama-server.exe", "-m", MODEL, "-ngl", "99", "-fa", "on", "-c", "8192", "-b", "2048", "-ub", "2048", "-np", "1", "--port", str(PORT)] + (["--spec-type", "draft-mtp", "--spec-draft-n-max", k] if k != "0" else []), stdout=log, stderr=log)
    try:
        for _ in range(170):
            time.sleep(1)
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200: break
            except Exception: pass
            if p.poll() is not None: return say("llama-server stopped, see its log")
        say("llama-server ready"); rows = []
        for rep in range(3):
            for name, prompt in (("sky", SKY), ("random4096", random_tokens(4096))):
                body = {"prompt": prompt, "n_predict": 100, "temperature": 0, "cache_prompt": False, "ignore_eos": True}
                q = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
                d = json.loads(urllib.request.urlopen(q, timeout=120).read()); t = d["timings"]; rows.append({"name": name, "drafts": k, "rep": rep, "timings": t, "text": d["content"][:300]})
                say("server", name, f"drafts {k}: {t['predicted_per_second']:.2f} t/s, read {t['prompt_n']} at {t['prompt_per_second']:.0f} t/s, accepted {t.get('draft_n_accepted')}/{t.get('draft_n')}")
        (OUT / f"server-{k}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    finally:
        p.terminate(); p.wait(20); log.close()

for x in STEPS:
    name, k = x.split(":")
    try: {"halo": halo, "bench": bench, "server": server}[name](k)
    except Exception as e: say(x, "failed:", repr(e)[:300])
say("end")
