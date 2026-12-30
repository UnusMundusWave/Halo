# Author: UnusMundusWave
#
# Halo — reference_muse_draft: the words that the draft layers of Muse Glimmer 1.5 write, computed apart from Halo, from what `reference_muse.py` saved with TAPS (what enters the blocks that they read).
# For each place of a text: the fifteen words that follow, how many of them the text really holds, and, with `drafts.json` written by `halo-mistral drafts`, whether Halo found the same.
#   python tools/reference_muse_draft.py <model.gguf> <drafts.gguf> <texts.json> <out.taps.f32> <out.json> [place every n words, 16] [drafts.json of Halo]
import json, os, sys, time
import numpy as np, torch
from weights import File

model, drafts, texts, taps, out = sys.argv[1:6]; every = int(sys.argv[6]) if len(sys.argv) > 6 else 16; g, d = File(model), File(drafts); torch.set_grad_enabled(False)
T = lambda f, n, i=None: torch.from_numpy(np.array(f.get(n, i))).float(); m = {k.split(".", 1)[1]: v for k, v in d.meta.items() if k.startswith("dflash.")}; D, H, K, S, N = m["embedding_length"], m["attention.head_count"], m["attention.head_count_kv"], m["attention.key_length"], m["block_size"]; EPS = m["attention.layer_norm_rms_epsilon"]
scale = {"file": 1.0, "model": g.meta["muse-glimmer.logit_scale"]}; cap = g.meta["muse-glimmer.final_logit_softcapping"]; ways = os.environ.get("WAYS", "model,file").split(",")
norm = lambda x, w: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w
freq = 1 / m["rope.freq_base"] ** (torch.arange(0, S, 2).float() / S)


def turn(x, at): a = at[:, None].float() * freq; a = torch.cat([a, a], 1)[None]; p, q = x.chunk(2, -1); return x * a.cos() + torch.cat([-q, p], -1) * a.sin()


def conv(x, own, base, side):  # own: [word][side][tap][group], one weight for 16 values
    w = own[:, side].repeat_interleave(D // own.shape[-1], -1) + base[side][None]; before = torch.cat([torch.zeros(1, D), x[:-1]]); return w[:, 0] * x + w[:, 1] * before


def layer(i): b = f"blk.{i}."; return {k: T(d, b + n) for k, n in dict(an="attn_norm.weight", fn="ffn_norm.weight", qn="attn_q_norm.weight", kn="attn_k_norm.weight", ab="attn_conv_base", fb="ffn_conv_base", q="attn_q.weight", k="attn_k.weight", v="attn_v.weight", o="attn_output.weight", gate="ffn_gate.weight", up="ffn_up.weight", down="ffn_down.weight", ac="attn_conv_proj.weight", fc="ffn_conv_proj.weight").items()}


all_ = json.load(open(texts, encoding="utf8")); total = sum(len(t["ids"]) for t in all_); seen = torch.from_numpy(np.fromfile(taps, np.float32).reshape(-1, total, D)); theirs = json.load(open(sys.argv[7])) if len(sys.argv) > 7 else None; at, start = 0, time.time()
fc, fn = T(d, "fc.weight"), T(d, "enc.output_norm.weight"); known, places = [], []; mask = T(g, "token_embd.weight", [d.meta["tokenizer.ggml.mask_token_id"]])
for t in all_: n = len(t["ids"]); known.append(norm(seen[:, at:at + n].permute(1, 0, 2).reshape(n, -1) @ fc.T, fn)); places.append(list(range(every, n - 1, every))); at += n
del fc; x = [[torch.cat([T(g, "token_embd.weight", [t["ids"][p]]), mask.expand(N - 1, -1)]) for p in ps] for t, ps in zip(all_, places)]  # the words 0 to p - 1 were read, the word p was just chosen
for i in range(m["block_count"]):  # one block in memory at a time
    l = layer(i)
    for k, ps in enumerate(places):
        n = len(known[k]); hk = turn(norm((known[k] @ l["k"].T).view(n, K, S), l["kn"]).transpose(0, 1), torch.arange(n)); hv = (known[k] @ l["v"].T).view(n, K, S).transpose(0, 1)
        for j, p in enumerate(ps):
            z = x[k][j]; here = torch.arange(p, p + N); y = norm(z, l["an"]); own = (y @ l["ac"].T).view(N, 2, 2, -1); y = conv(y, own, l["ab"].view(2, 2, D), 0)
            q = turn(norm((y @ l["q"].T).view(N, H, S), l["qn"]).transpose(0, 1), here); ks = turn(norm((y @ l["k"].T).view(N, K, S), l["kn"]).transpose(0, 1), here); vs = (y @ l["v"].T).view(N, K, S).transpose(0, 1)
            ks, vs = (torch.cat([a[:, :p], b], 1).repeat_interleave(H // K, 0) for a, b in ((hk, ks), (hv, vs))); far = here[:, None] - torch.arange(p + N)[None]; w = (q @ ks.transpose(1, 2) / S ** 0.5).masked_fill(far >= m["attention.sliding_window"], -torch.inf).softmax(-1)
            z = z + conv((w @ vs).transpose(0, 1).reshape(N, -1) @ l["o"].T, own, l["ab"].view(2, 2, D), 1)
            y = norm(z, l["fn"]); own = (y @ l["fc"].T).view(N, 2, 2, -1); y = conv(y, own, l["fb"].view(2, 2, D), 0); x[k][j] = z + conv((torch.nn.functional.silu(y @ l["gate"].T) * (y @ l["up"].T)) @ l["down"].T, own, l["fb"].view(2, 2, D), 1)
    del l; print(f"block {i + 1}, {time.time() - start:.0f} s", flush=True)
last = norm(torch.cat([torch.stack(v) for v in x if v]), T(d, "output_norm.weight")); gates = last @ T(d, "selector_hidden.weight").T; before, after = T(d, "selector_predecessor.weight"), T(d, "selector_successor.weight"); top, rows = m["selector_top_k"], g.at["output.weight"][2][0]; best = torch.empty(*last.shape[:2], 0), torch.empty(*last.shape[:2], 0, dtype=torch.long)
for a in range(0, rows, 32768): v = (last @ T(g, "output.weight", range(a, min(a + 32768, rows))).T).topk(top, -1); best = torch.cat([best[0], v.values], -1), torch.cat([best[1], v.indices + a], -1); o = best[0].topk(top, -1); best = o.values, best[1].gather(-1, o.indices)
result, z = [], 0
for k, (t, ps) in enumerate(zip(all_, places)):
    ids, out_ = t["ids"], []
    for p in ps:
        row = {"place": p}; real = ids[p + 1:p + N]
        for way in ways:
            prev, words = ids[p], []
            for i in range(1, N): c = best[1][z, i]; v = best[0][z, i]; v = v if way == "file" else torch.tanh(v * scale["model"] / cap) * cap; v = v + after[c] @ (before[prev] * gates[z, i]); prev = int(c[v.argmax()]); words.append(prev)
            row[way] = words; row["good " + way] = next((i for i, (a, b) in enumerate(zip(words, real)) if a != b), len(real))
        row["room"] = len(real); out_.append(row); z += 1
    result.append({"rows": out_}); print(f"text {k + 1}, {len(ps)} places: " + "; ".join(f"{way}: {np.mean([r['good ' + way] for r in out_]):.2f} words right" for way in ways) + f" of {np.mean([r['room'] for r in out_]):.1f}", flush=True)
    if theirs:
        for way in ways: print(f"   as Halo ({way}), words before the first difference:", [next((i for i, (a, b) in enumerate(zip(r[way], h)) if a != b), N - 1) for r, h in zip(out_, theirs[k])])
json.dump(result, open(out, "w"))
