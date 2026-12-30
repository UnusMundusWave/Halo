# Author: UnusMundusWave
#
# Halo — reference_muse: what the code published with the architecture (transformers, muse_glimmer) finds with the weights of a GGUF file.
# One block in memory at a time. Writes <out>.json and <out>.f32, read by `halo-mistral match`.
# A text may show images: "seen", one entry each, [squares, file.f32 written by `halo-mistral image --out`], in place of the marks that "ids" repeats.
#   python tools/reference_muse.py <model.gguf> <texts.json: [{"text", "ids", "special"}]> <out> [first blocks only, 0 for all]
import json, os, sys, time
import numpy as np, torch
from transformers.models.muse_glimmer import modeling_muse_glimmer as q
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from weights import File

path, texts, out = sys.argv[1:4]; first = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "0" else None; g = File(path); m = {k.split(".", 1)[1]: v for k, v in g.meta.items() if k.startswith("muse-glimmer.")}; torch.set_grad_enabled(False)
blocks, width, heads, sides, size = m["block_count"], m["embedding_length"], m["attention.head_count"], m["attention.head_count_kv"], m["attention.key_length"]; T = lambda n, i=None: torch.from_numpy(np.array(g.get(n, i)))
c = MuseGlimmerTextConfig(vocab_size=g.at["token_embd.weight"][2][0], hidden_size=width, intermediate_size=m["feed_forward_length"], num_hidden_layers=blocks, num_attention_heads=heads, num_key_value_heads=sides, head_dim=size, rms_norm_eps=m["attention.layer_norm_rms_epsilon"], sliding_window=m["attention.sliding_window"],
    layer_types=["sliding_attention" if w else "full_attention" for w in m["attention.sliding_window_pattern"]], rope_parameters={"rope_type": "default", "rope_theta": m["rope.freq_base_swa"]}, final_logit_softcapping=m["final_logit_softcapping"], output_multiplier=m["logit_scale"], attn_implementation="eager")
gain = T("blk.0.attn_q_norm.weight"); assert (gain == gain[0]).all() and (T("blk.0.attn_k_norm.weight") == 1).all(); c.qk_scale_factor = float(gain[0])
print({k: getattr(c, k) for k in ("qk_scale_factor", "output_multiplier", "final_logit_softcapping", "post_norm_eps", "rms_norm_eps", "sliding_window", "layer_rope_theta")})


def halves(x, n): return x.unflatten(0, (n, size // 2, 2)).transpose(1, 2).flatten(0, 2)  # the file keeps side by side two values that turn together, the code half a head apart


def block(i):
    with torch.device("meta"): layer = q.MuseGlimmerTextDecoderLayer(c, i)
    b = f"blk.{i}."; norms = {"input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm", "pre_feedforward_layernorm": "ffn_norm", "post_feedforward_layernorm": "post_ffw_norm"}
    w = {"self_attn.q_proj.weight": halves(T(b + "attn_q.weight"), heads), "self_attn.k_proj.weight": halves(T(b + "attn_k.weight"), sides), "self_attn.v_proj.weight": T(b + "attn_v.weight"), "self_attn.gate_proj.weight": T(b + "attn_gate.weight"), "self_attn.o_proj.weight": T(b + "attn_output.weight"),
         **{f"mlp.{n}_proj.weight": T(f"{b}ffn_{n}.weight") for n in ("gate", "up", "down")}, **{f"{k}.weight": T(f"{b}{v}.weight") - 1 for k, v in norms.items()}}
    layer.load_state_dict(w, assign=True); return layer.eval()


all_ = json.load(open(texts, encoding="utf8")); rope = q.MuseGlimmerTextRotaryEmbedding(c); end = q.MuseGlimmerRMSNorm(width, eps=c.rms_norm_eps); end.weight = torch.nn.Parameter(T("output_norm.weight"), requires_grad=False); unit = q.MuseGlimmerRMSNorm(eps=c.rms_norm_eps, with_scale=False); x, given, states, seen = [], [], [[] for _ in all_], [None] * len(all_)
for t in all_:
    n = len(t["ids"]); e = unit(T("token_embd.weight", t["ids"])[None]); i = 0
    for squares, file in t.get("seen", []): i = t["ids"].index(200092, i); e[0, i:i + squares] = unit(torch.from_numpy(np.fromfile(file, np.float32).reshape(squares, -1))); i += squares
    place = torch.arange(n); far = place[:, None] - place[None]; hide = lambda bad: torch.zeros(1, 1, n, n).masked_fill(bad, -torch.inf); x.append(e); given.append((rope(e, place[None]), hide(far < 0), hide((far < 0) | (far >= c.sliding_window))))
LAST = 256  # of a long text, only the last words are predicted
half = lambda y: y.half().float()
if os.environ.get("HALF"):  # what Halo keeps in half precision: what a product reads, the queries, the keys and the values
    turn = q.apply_rotary_pos_emb; q.apply_rotary_pos_emb = lambda *v, **k: (lambda r: (half(r[0]), half(r[1])))(turn(*v, **k))
TAPS, taps = [int(v) for v in os.environ.get("TAPS", "").split(",") if v], []  # what enters these blocks, for tools/reference_muse_draft.py: <out>.taps.f32 [tap][word of every text][value]
start = time.time()
for i in range(first or blocks):
    if i in TAPS: taps.append(torch.cat([v[0] for v in x]).numpy().astype(np.float32))
    layer = block(i); now = [None]
    if os.environ.get("HALF"):
        for m in layer.modules():
            if isinstance(m, torch.nn.Linear): m.register_forward_pre_hook(lambda _, a: (half(a[0]), *a[1:]))
        layer.self_attn.v_proj.register_forward_hook(lambda _m, _a, r: half(r))
    keep = lambda s: states[now[0]].append(end(s[0, -1:])[0].numpy().copy()); layer.pre_feedforward_layernorm.register_forward_pre_hook(lambda _, a: keep(a[0]))
    if i == 0: layer.self_attn.register_forward_hook(lambda _m, _a, r: seen.__setitem__(now[0], r[1][0, :, -1].numpy().copy()))
    for k, (turned, whole, near) in enumerate(given):
        now[0] = k; y = layer(x[k], position_embeddings=turned if c.layer_rope_theta[i] else None, attention_mask=near if c.layer_types[i] == "sliding_attention" else whole); x[k] = y[0] if isinstance(y, tuple) else y; keep(x[k])
    print(f"block {i + 1} of {blocks}, {time.time() - start:.0f} s", flush=True)
result = []; rows = g.at["output.weight"][2][0]; ys = [end(v)[0, -LAST:] for v in x]; logits = [[] for _ in all_]
for a in range(0, rows, 16384):
    w = T("output.weight", range(a, min(a + 16384, rows))).T
    for l, y in zip(logits, ys): l.append(y @ w)
for k, t in enumerate(all_):
    p = torch.cat(logits[k], 1) * c.output_multiplier; p = (torch.tanh(p / c.final_logit_softcapping) * c.final_logit_softcapping).log_softmax(1); two = p.topk(2, 1); skip = [0] * (len(t["ids"]) - len(p)); ten = p[-1].topk(10)
    result.append({**t, "top": ten.indices.tolist(), "log": ten.values.tolist(), "next": skip + two.indices[:, 0].tolist(), "lead": skip + (two.values[:, 0] - two.values[:, 1]).tolist(), "attention": seen[k].tolist() if len(t["ids"]) < 1000 else []})
json.dump(result, open(out + ".json", "w")); np.array(states, np.float32).tofile(out + ".f32"); print(np.array(states).shape, [r["top"][:3] for r in result])
if TAPS: np.array(taps, np.float32).tofile(out + ".taps.f32")
