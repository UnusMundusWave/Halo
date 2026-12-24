#!/usr/bin/env python3
"""Author: UnusMundusWave
Checks a recording of routes against the description of localmind.routes, version 1. Usage: check_routes.py <file.jsonl>"""
import json, sys
START = {"format", "version", "model", "cache", "arena", "usage", "prior", "extents"}; EVENT = {"e", "t", "p", "l", "x", "h"}
bad = []; lines = open(sys.argv[1], encoding="utf-8").read().splitlines(); head = json.loads(lines[0]); m = head["model"]
def check(ok, what): print(("right  " if ok else "WRONG  ") + what); ok or bad.append(what)
check(head["format"] == "localmind.routes" and head["version"] == 1, "format and version")
check(set(head) == START, f"fields of the first line (extra: {sorted(set(head) - START)}, missing: {sorted(START - set(head))})")
check(len(head["usage"]) == m["layers"] * m["experts"], f"usage: one cell per expert, {len(head['usage'])}")
events = [json.loads(l) for l in lines[1:]]
check(all(set(e) == EVENT and e["e"] == "lookup" for e in events), f"{len(events)} events, with the expected fields only: no text, no token, no weight")
check(all(len(set(e["x"])) == m["expertsPerToken"] and all(0 <= x < m["experts"] for x in e["x"]) for e in events), f"{m['expertsPerToken']} different experts per event")
seen = {}
for e in events: seen.setdefault(e["p"], []).append(e["l"])
check(all(v[i:i + m["layers"]] == list(range(m["layers"])) for v in seen.values() for i in range(0, len(v), m["layers"])), f"{len(seen)} positions, every layer of each")
check(all(a["t"] <= b["t"] for a, b in zip(events, events[1:])), "times never go back")
sys.exit(bool(bad))
