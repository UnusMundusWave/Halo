#!/usr/bin/env python3
"""Author: UnusMundusWave
Halo, Gufo and llama.cpp in turn, on the same model file. The servers and Halo get the same prompts; llama-bench and gufo bench draw their own. Usage: compare_llama.py <llama.cpp or Gufo folder> <model.gguf> <steps>
Steps, in order and separated by commas: halo:<batch>, bench:<ub>, server:<drafts> (0 to 3), gufo:<off or mtp> (its bench), gufoserver:<off or mtp>. The raw figures go to build/compare/<folder>/. Variables: HALO_EXE, another Halo; GUFO_MTP, the draft file when the model does not hold it."""
import json, os, re, subprocess, sys, time, urllib.error, urllib.request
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
# For Gufo, which only takes text: a conversation goes through its own template, a plain text as it is. Names, texts and numbers of tokens: those of Parity.cppm.
TALK = {"ciel": SKY.split("[INST]")[1].split("[/INST]")[0], "liste": "Donne la liste numérotée des 60 premières planètes, lunes et astéroïdes du système solaire par taille décroissante, un par ligne, avec le diamètre en kilomètres."}
PLAIN = {"capitale": "The capital of France is", "code": "// A small LRU cache in C++23, header only.\n#pragma once\n#include <list>\n#include <unordered_map>\n#include <optional>\n\ntemplate <typename Key, typename Value>\nclass LruCache {\npublic:\n    explicit LruCache(std::size_t capacity) : capacity_(capacity) {}\n"}
COUNT = {"ciel": 39, "liste": 52, "capitale": 6, "code": 63}

def bench(k):
    r = subprocess.run([LLAMA / "llama-bench.exe", "-m", MODEL, "-ngl", "99", "-fa", "on", "-b", str(max(2048, int(k))), "-ub", k, "-p", "512,4096", "-n", "100", "-r", "3", "-o", "jsonl"], capture_output=True, text=True)
    (OUT / f"bench-{k}.jsonl").write_text(r.stdout)
    for l in r.stdout.splitlines():
        if l.startswith("{"): d = json.loads(l); say("llama-bench", f"ub {d['n_ubatch']}", f"read {d['n_prompt']}: {d['avg_ts']:.0f} t/s" if d["n_prompt"] else f"write {d['n_gen']}: {d['avg_ts']:.2f} t/s")
    if r.returncode: say("llama-bench failed", r.stderr[-600:])

def halo(k):
    exe, seen = os.environ.get("HALO_EXE", "./build/win/halo-mistral.exe"), []
    for a in (["parity", "--only", "ciel,hasard512,hasard4096", "--out", str(OUT / f"halo-{k}.json"), "--n", "100", "--ctx", "8192"], ["bench", "--mtp", "0", "--reading", "1", "--ctx", "20480", "--prompt", "8192", "--batches", "512,4096,8192,8192,4096,512"]):
        r = subprocess.run([exe, *a, "--model", MODEL, "--ub", "8192" if a[0] == "bench" else k], capture_output=True, text=True, timeout=300); seen += [l for l in re.split(r"[\r\n]", r.stdout + r.stderr) if "t/s" in l or l.startswith("read")]
    (OUT / f"halo-{k}.log").write_text("\n".join(seen))
    for l in seen: say("halo", l[:150])

def gufo_options(k):
    mtp = os.environ.get("GUFO_MTP", ""); return ["--speculative", "off"] if k == "off" else ["--speculative", "mtp"] + (["--mtp-model", mtp] if mtp else [])

def gufo(k):
    exe, more = LLAMA / "gufo.exe", gufo_options(k)
    r = subprocess.run([exe, "bench", "-m", MODEL, "-p", "512,4096,8192", "-n", "100", "-r", "3", *more], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=400); (OUT / f"gufo-bench-{k}.log").write_text(r.stdout + r.stderr)
    for l in r.stdout.splitlines():
        if l.startswith("|"): say("gufo", l[:150])

def gufoserver(k):  # the figures are those of its own clock, as for the two other engines
    exe, more = LLAMA / "gufo.exe", gufo_options(k)
    log = open(OUT / f"gufo-server-{k}.log", "w"); p = subprocess.Popen([exe, "serve", "llm", "-m", MODEL, "--port", str(PORT), "-c", "8192", "-j", "1", *more], stdout=log, stderr=log, stdin=subprocess.DEVNULL); rows = []
    try:
        for _ in range(170):
            time.sleep(1)
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).status == 200: break
            except Exception: pass
            if p.poll() is not None: return say("gufo serve stopped, see its log")
        for rep in range(3):
            for name in (*TALK, *PLAIN):
                body = {"max_tokens": 100, "temperature": 0, "cache_prompt": False} | ({"messages": [{"role": "user", "content": TALK[name]}], "reasoning_effort": "low"} if name in TALK else {"prompt": PLAIN[name]})
                q = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/{'chat/' if name in TALK else ''}completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                try: d = json.loads(urllib.request.urlopen(q, timeout=120).read())
                except urllib.error.HTTPError as e: return say("gufo serve refused:", e.read()[:300])
                t, u, c = d.get("timings") or {}, d.get("usage") or {}, d["choices"][0]; rows.append({"name": name, "drafts": k, "rep": rep, "timings": t, "usage": u, "answer": c})
                say("gufo server", name, f"{k}: {t.get('predicted_n')} tokens at {t.get('predicted_per_second', 0):.2f} t/s, prompt of {u.get('prompt_tokens')} (Halo: {COUNT[name]}), accepted {t.get('draft_n_accepted')}/{t.get('draft_n')}")
    finally:
        (OUT / f"gufo-server-{k}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1)); p.terminate(); p.wait(20); log.close()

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
    try: {"halo": halo, "bench": bench, "server": server, "gufo": gufo, "gufoserver": gufoserver}[name](k)
    except Exception as e: say(x, "failed:", repr(e)[:300])
say("end")
