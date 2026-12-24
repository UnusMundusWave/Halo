#!/usr/bin/env python3
# Author: UnusMundusWave
# Checks the server with the official OpenAI client: models, a whole answer, streaming, a tool call, an error, two requests at once.
# Usage: python3 tools/openai/client.py http://127.0.0.1:8090/v1     (needs: pip install openai)
import json, sys, threading, time
import openai

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8090/v1"
client, bad = openai.OpenAI(base_url=base, api_key="none", timeout=90, max_retries=0), []

def check(ok, what):
    print(("  right  " if ok else "  WRONG  ") + what)
    if not ok: bad.append(what)

model = client.models.list().data[0].id
check(bool(model), f"list of models: {model}")
ask = lambda text, **k: client.chat.completions.create(model=model, messages=[{"role": "user", "content": text}], temperature=0, **k)
whole = ask("What is the capital of Japan? One word only.", max_tokens=300)
text = whole.choices[0].message.content or ""
check("Tokyo" in text and whole.choices[0].finish_reason == "stop", f"whole answer: {text!r}")
check(whole.usage.prompt_tokens > 0 and whole.usage.completion_tokens > 0, f"token counts: {whole.usage.prompt_tokens} + {whole.usage.completion_tokens}")
start, first, spoken, parts, end = time.time(), None, None, [], None
for c in ask("What is the capital of Japan? One word only.", max_tokens=300, stream=True):
    if c.choices:
        d = c.choices[0].delta; said = d.content or ""
        if first is None and (said or getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)): first = time.time() - start
        if spoken is None and said: spoken = time.time() - start
        parts.append(said); end = c.choices[0].finish_reason or end
check("".join(parts) == text and end == "stop", f"same answer when streamed, {len(parts)} pieces; first token after {first or 0:.2f} s, first word of the answer after {spoken or 0:.2f} s")
tools = [{"type": "function", "function": {"name": "weather", "description": "Gives the weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
call = ask("What is the weather in Lisbon? Use the tool.", max_tokens=400, tools=tools).choices[0]
calls = call.message.tool_calls or []
check(len(calls) == 1 and calls[0].function.name == "weather" and "Lisbon" in json.loads(calls[0].function.arguments).get("city", ""), f"tool call: {[(x.function.name, x.function.arguments) for x in calls]}, end {call.finish_reason}")
try: client.chat.completions.create(model=model, messages=[]); check(False, "an empty request is refused")
except openai.BadRequestError as e: check(True, f"an empty request is refused: {e.message[:80]}")
out = {}
def run(k, q): out[k] = ask(q, max_tokens=300).choices[0].message.content or ""
both = [threading.Thread(target=run, args=a) for a in ((0, "What is the capital of Italy? One word only."), (1, "What is the capital of Japan? One word only."))]
for t in both: t.start()
for t in both: t.join()
check("Rome" in out.get(0, "") and "Tokyo" in out.get(1, ""), f"two requests at once, each with its own answer: {out}")
print("all right" if not bad else f"{len(bad)} check(s) failed"); sys.exit(bool(bad))
