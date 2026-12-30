# Author: UnusMundusWave
#
# Halo — reference_qwen4exp: what the code published with the architecture (transformers, qwen4_exp) finds with the weights of a GGUF file.
# One block in memory at a time, and only the experts called. Writes <out>.json and <out>.f32, read by `halo-mistral match`.
# A text may show images: "seen", one entry each, [rows, tokens in a row, file.f32 written by `halo-mistral image --out`], in place of the marks that "ids" repeats.
#   python tools/reference_qwen4exp.py <first part.gguf> <texts.json: [{"text", "ids"}]> <out> [first blocks only, 0 for all] [experts chosen by Halo]
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from torch import nn
from transformers.models.qwen4_exp import modeling_qwen4_exp as q
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from weights import File

path, texts, out = sys.argv[1:4]; first = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "0" else None; theirs = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else None; g = File(path); m = {k.split(".", 1)[1]: v for k, v in g.meta.items() if k.startswith("qwen4exp.")}; torch.set_grad_enabled(False)
blocks, width, eos = m["block_count"], m["embedding_length"], m["ple.eos_token_id"]; T = lambda n, i=None: torch.from_numpy(np.array(g.get(n, i)))
c = Qwen4ExpTextConfig(vocab_size=g.at["token_embd.weight"][2][0], hidden_size=width, num_hidden_layers=blocks, num_attention_heads=m["attention.head_count"], num_key_value_heads=m["attention.head_count_kv"], head_dim=m["attention.key_length"],
    rms_norm_eps=m["attention.layer_norm_rms_epsilon"], num_experts=m["expert_count"], num_experts_per_tok=m["expert_used_count"], moe_intermediate_size=m["expert_feed_forward_length"], shared_expert_intermediate_size=m["expert_shared_feed_forward_length"],
    layer_types=["indexed_attention" if (i + 1) % m["full_attention_interval"] == 0 else "linear_attention" for i in range(blocks)], eos_token_id=eos, attn_implementation="eager", output_gate_type=os.environ.get("GATE", "sigmoid"), rope_parameters={"rope_type": "default", "rope_theta": m["rope.freq_base"], "partial_rotary_factor": m["rope.dimension_count"] / m["attention.key_length"], "mrope_section": m["rope.dimension_sections"][:3]},
    linear_num_key_heads=m["ssm.group_count"], linear_num_value_heads=m["ssm.time_step_rank"], linear_key_head_dim=m["ssm.state_size"], linear_value_head_dim=m["ssm.state_size"], linear_conv_kernel_dim=m["ssm.conv_kernel"], hc_count=m["hyper_connection.count"], hc_lowrank=m["hyper_connection.low_rank"],
    indexer_n_heads=m["attention.indexer.head_count"], indexer_kv_heads=1, indexer_head_dim=m["attention.indexer.key_length"], indexer_budget=m["attention.indexer.top_k"], indexer_compress_ratio=max(m["attention.compress_ratios"]), ple_layer_ids=[i + 1 for i in m["ple.layers"]], ngram_size=m["ple.ngram_size"], heads_per_ngram=m["ple.heads_per_ngram"], ple_conv_kernel_size=m["ple.conv_kernel"])
print({k: getattr(c, k) for k in ("linear_num_value_heads", "linear_num_key_heads", "linear_key_head_dim", "linear_conv_kernel_dim", "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio", "hc_count", "hc_lowrank", "ple_layer_ids", "ple_embed_dim", "ngram_size", "heads_per_ngram", "norm_topk_prob", "hidden_act", "output_gate_type", "rope_parameters", "attention_bias", "ngram_vocab_size_base", "seed")})
K, V, S = m["ssm.group_count"], m["ssm.time_step_rank"], m["ssm.state_size"]; heads = torch.tensor([r * K + k for k in range(K) for r in range(V // K)])  # the file keeps the value heads by rank, the code by key


def order(x, size=1): return x.unflatten(0, (V, size))[heads].flatten(0, 1)
def mixed(x): return torch.cat([x[:2 * K * S], order(x[2 * K * S:], S)])  # queries, keys, then values


experts = ThreadPoolExecutor(12)


class Experts(nn.Module):
    def __init__(self, block): super().__init__(); self.block = block
    def forward(self, x, chosen, weight):
        y = torch.zeros_like(x)
        load = lambda e: [T(f"blk.{self.block}.ffn_{n}_exps.weight", [e])[0] for n in ("gate", "up", "down")]; ids = chosen.unique().tolist()
        for e, (gate, up, down) in zip(ids, experts.map(load, ids)):
            row, k = torch.where(chosen == e); y.index_add_(0, row, (nn.functional.silu(x[row] @ gate.T) * (x[row] @ up.T)) @ down.T * weight[row, k, None])
        return y


class Table(nn.Module):
    def __init__(self): super().__init__(); self.weight = nn.Parameter(torch.zeros(1))
    def forward(self, ids): return T("per_layer_token_embd.weight", ids.flatten().tolist()).reshape(*ids.shape, -1)


def hyper(name): return {"hc_norm.weight": T(f"{name}_norm.weight") - 1, "input_mix_weight_down.weight": T(f"{name}_down.weight"), "input_mix_weight_up.weight": T(f"{name}_up.weight"), **({"block_inject_weight.weight": T(f"{name}_inject.weight")} if f"{name}_inject.weight" in g else {})}


def block(i):
    with torch.device("meta"): layer = q.Qwen4ExpTextDecoderLayer(c, i)
    layer.mlp.experts = Experts(i); w = {}; b = f"blk.{i}."; put = lambda prefix, d: w.update({f"{prefix}.{k}": v for k, v in d.items()})
    put("attn_hyper_connection", hyper(b + "hc_attn")); put("mlp_hyper_connection", hyper(b + "hc_ffn")); put("mlp", {"gate.weight": T(b + "ffn_gate_inp.weight"), "shared_expert_gate.weight": T(b + "ffn_gate_inp_shexp.weight").reshape(1, -1), **{f"shared_expert.{n}_proj.weight": T(f"{b}ffn_{n}_shexp.weight") for n in ("gate", "up", "down")}})
    if c.layer_types[i] == "linear_attention":
        put("linear_attn", {"in_proj_qkv.weight": mixed(T(b + "attn_qkv.weight")), "in_proj_z.weight": order(T(b + "attn_gate.weight"), S), "conv1d.weight": mixed(T(b + "ssm_conv1d.weight"))[:, None], "in_proj_a.weight": order(T(b + "ssm_alpha.weight")), "in_proj_b.weight": order(T(b + "ssm_beta.weight")), "dt_bias": order(T(b + "ssm_dt.bias")), "A_log": order((-T(b + "ssm_a")).log()), "norm.weight": T(b + "ssm_norm.weight"), "out_proj.weight": order(T(b + "ssm_out.weight").T, S).T})
    else:
        put("self_attn", {**{f"{n}_proj.weight": T(f"{b}attn_{'output' if n == 'o' else n}.weight") for n in "qkvo"}, **{f"{n}_norm.weight": T(f"{b}attn_{n}_norm.weight") - 1 for n in "qk"}, "indexer.index_qk_proj.weight": torch.cat([T(b + "indexer.q_proj.weight"), T(b + "indexer.k_proj.weight")]), "indexer.q_layernorm.weight": T(b + "indexer.q_norm.weight") - 1, "indexer.k_layernorm.weight": T(b + "indexer.k_norm.weight") - 1})
    if layer.ple is not None:
        e = layer.ple.ple_embedding; assert e.head_vocab_sizes == m["ple.head_vocab_sizes"] and e.head_offsets == m["ple.head_offsets"], "sizes of the n-gram table"
        e.layer_multipliers = torch.tensor(m["ple.layer_multipliers"]); e.ngram_heads_vocab_sizes = torch.tensor(e.head_vocab_sizes); e.ngram_heads_offsets = torch.tensor(e.head_offsets); e.ngram_embedding = Table()
        put("ple", {"key_proj.weight": T(b + "ple_key.weight"), "value_proj.weight": T(b + "ple_value.weight"), "conv1d.weight": T(b + "ple_conv1d.weight")[:, None], **{f"norm_{n}.weight": T(f"{b}ple_norm_{n}.weight") - 1 for n in ("key", "query", "conv")}})
    missing, extra = layer.load_state_dict(w, strict=False, assign=True); assert not extra and all("ple_embedding" in k for k in missing), (missing, extra); return layer.eval()


def shown(t, e):
    """The words of a text with its images among them, and the place of each token: rank, row and column."""
    place, now, i = [], 0, 0; images = iter(t.get("seen", []))
    while i < len(t["ids"]):
        if t["ids"][i] != m["ple.image_token_id"]: place.append([now] * 3); now += 1; i += 1; continue
        rows, cols, file = next(images); n = rows * cols; e[0, i:i + n] = torch.from_numpy(np.fromfile(file, np.float32).reshape(n, -1)); place += [[now, now + r, now + k] for r in range(rows) for k in range(cols)]; now += max(rows, cols); i += n
    return e, torch.tensor(place).T[:, None]


all_ = json.load(open(texts, encoding="utf8")); rope = q.Qwen4ExpTextRotaryEmbedding(c); head = q.Qwen4ExpTextGatedResidual(c, use_combine=False); head.load_state_dict(hyper("output_hc")); x, given, states, seen, routed = [], [], [[] for _ in all_], [None] * len(all_), [[] for _ in all_]
for t in all_:
    ids = torch.tensor([t["ids"]]); e, place = shown(t, T("token_embd.weight", t["ids"])[None]); common = {"config": c, "inputs_embeds": e, "attention_mask": None, "cache": None}
    x.append(e.repeat(1, 1, c.hc_count)); given.append({"position_embeddings": rope(e, place), "attention_mask": q.create_compression_mask(**common), "conv_mask": q.create_recurrent_attention_mask(**common), "ple_input_ids": ids})


LAST = 256  # of a long text, only the last words are predicted
TIE = 2e-3  # scores of two experts closer than this are a tie, that rounding settles


def route(_m, _a, r):
    """The ten experts of every token. At a tie, those chosen by Halo are taken, so that what follows compares the same computation; any other disagreement is counted and kept as it is here."""
    k = now[0]; score, share, ten = r[0], r[1].clone(), r[2].clone()
    for n, mine in enumerate(theirs[k][len(routed[k])] if theirs else []):
        out, new = set(ten[n].tolist()) - set(mine), set(mine) - set(ten[n].tolist())
        if not new: continue
        gap = float(max(score[n, i] for i in out) - min(score[n, i] for i in new)); (ties if gap < TIE else apart)[k].append(gap)
        if gap < TIE: ten[n] = torch.tensor(mine); share[n] = score[n, ten[n]].softmax(0)
    routed[k].append(ten.flatten().tolist()); return score, share, ten


ties, apart = [[] for _ in all_], [[] for _ in all_]
def low(x):
    """To half precision and back: to the nearest value, or towards zero with HALF=cut."""
    y = x.half(); return (torch.where(y.float().abs() > x.abs(), torch.nextafter(y, torch.zeros_like(y)), y) if os.environ["HALF"] == "cut" else y).float()


if os.environ.get("HALF"):  # keys and values kept in half precision, as Halo keeps them
    turn = q.apply_rotary_pos_emb; q.apply_rotary_pos_emb = lambda *v, **k: (lambda r: (r[0], low(r[1])) if isinstance(r, tuple) else r)(turn(*v, **k))
start = time.time()
for i in range(first or blocks):
    layer = block(i); now = [None]
    if os.environ.get("HALF") and hasattr(layer, "self_attn"): layer.self_attn.v_proj.register_forward_hook(lambda _m, _a, r: low(r))
    keep = lambda s: states[now[0]].append(head(s[:, -1:])[0, 0].numpy().copy())
    if layer.ple is not None: layer.attn_hyper_connection.register_forward_pre_hook(lambda _, a: keep(a[0]))
    layer.mlp_hyper_connection.register_forward_pre_hook(lambda _, a: keep(a[0])); layer.mlp.gate.register_forward_hook(route)
    if hasattr(layer, "self_attn"): layer.self_attn.register_forward_hook(lambda _m, _a, r: seen.__setitem__(now[0], r[1][0, :, -1].numpy().copy()) if i == 3 else None)
    for k in range(len(all_)): now[0] = k; x[k] = layer(x[k], **given[k]); keep(x[k])
    print(f"block {i + 1} of {blocks}, {time.time() - start:.0f} s", flush=True)
result = []; rows = g.at["output.weight"][2][0]; ys = [head(v)[0, -LAST:] for v in x]; logits = [[] for _ in all_]
for a in range(0, rows, 16384):
    w = T("output.weight", range(a, min(a + 16384, rows))).T
    for l, y in zip(logits, ys): l.append(y @ w)
for k, t in enumerate(all_):
    p = torch.cat(logits[k], 1).log_softmax(1); two = p.topk(2, 1); skip = [0] * (len(t["ids"]) - len(p)); ten = p[-1].topk(10)
    result.append({**t, "top": ten.indices.tolist(), "log": ten.values.tolist(), "next": skip + two.indices[:, 0].tolist(), "lead": skip + (two.values[:, 0] - two.values[:, 1]).tolist(), "experts": routed[k], "ties": ties[k], "apart": apart[k], "attention": seen[k].tolist() if seen[k] is not None else []})
json.dump(result, open(out + ".json", "w")); np.array(states, np.float32).tofile(out + ".f32"); print(np.array(states).shape, [r["top"][:3] for r in result])
print("ties", [len(v) for v in ties], "largest", max((max(v) for v in ties if v), default=0), "; other disagreements", [len(v) for v in apart], [round(max(v), 4) for v in apart if v])
