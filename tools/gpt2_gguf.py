#!/usr/bin/env python3
"""Author: UnusMundusWave
Writes GPT-2, as published on Hugging Face (safetensors), in a GGUF file that Halo reads. Usage: gpt2_gguf.py <folder of the model> <out.gguf>
The names of the tensors are those of llama.cpp. Weights stay in 32 bits: nothing is lost."""
import json, struct, sys
from pathlib import Path
import numpy as np
src, out = Path(sys.argv[1]), Path(sys.argv[2]); c = json.loads((src / "config.json").read_text())
def tensors(path):
    b = np.memmap(path, np.uint8, "r"); n = int(b[:8].view("<u8")[0]); h = json.loads(bytes(b[8:8 + n]))
    return {k.removeprefix("transformer."): b[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]].view({"F32": "<f4", "F16": "<f2"}[v["dtype"]]).reshape(v["shape"]).astype("<f4") for k, v in h.items() if k != "__metadata__"}
w = tensors(src / "model.safetensors"); T = {"token_embd.weight": w["wte.weight"], "position_embd.weight": w["wpe.weight"], "output_norm.weight": w["ln_f.weight"], "output_norm.bias": w["ln_f.bias"]}
for i in range(c["n_layer"]):
    for ours, theirs in (("attn_norm", "ln_1"), ("attn_qkv", "attn.c_attn"), ("attn_output", "attn.c_proj"), ("ffn_norm", "ln_2"), ("ffn_up", "mlp.c_fc"), ("ffn_down", "mlp.c_proj")):
        x = w[f"h.{i}.{theirs}.weight"]; T[f"blk.{i}.{ours}.weight"] = x.T.copy() if x.ndim == 2 else x; T[f"blk.{i}.{ours}.bias"] = w[f"h.{i}.{theirs}.bias"]  # GPT-2 stores [inputs][outputs]
vocab = json.loads((src / "vocab.json").read_text(encoding="utf8")); words = [k for k, _ in sorted(vocab.items(), key=lambda x: x[1])]; merges = [l for l in (src / "merges.txt").read_text(encoding="utf8").splitlines() if l and not l.startswith("#version")]
s = lambda x: struct.pack("<Q", len(x.encode())) + x.encode(); u32 = lambda x: struct.pack("<II", 4, x); f32 = lambda x: struct.pack("<If", 6, x); text = lambda x: struct.pack("<I", 8) + s(x); many = lambda v, t, f: struct.pack("<IIQ", 9, t, len(v)) + b"".join(map(f, v))
meta = {"general.architecture": text("gpt2"), "general.name": text("GPT-2"), "gpt2.block_count": u32(c["n_layer"]), "gpt2.context_length": u32(c["n_ctx"]), "gpt2.embedding_length": u32(c["n_embd"]), "gpt2.feed_forward_length": u32(4 * c["n_embd"]), "gpt2.attention.head_count": u32(c["n_head"]), "gpt2.attention.layer_norm_epsilon": f32(c["layer_norm_epsilon"]),
        "tokenizer.ggml.model": text("gpt2"), "tokenizer.ggml.pre": text("gpt-2"), "tokenizer.ggml.tokens": many(words, 8, s), "tokenizer.ggml.token_type": many([3 if x == "<|endoftext|>" else 1 for x in words], 5, lambda x: struct.pack("<i", x)), "tokenizer.ggml.merges": many(merges, 8, s), "tokenizer.ggml.bos_token_id": u32(c["bos_token_id"]), "tokenizer.ggml.eos_token_id": u32(c["eos_token_id"])}
with open(out, "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, len(T), len(meta))); [f.write(s(k) + v) for k, v in meta.items()]; at = 0
    for k, x in T.items(): f.write(s(k) + struct.pack("<I", x.ndim) + struct.pack(f"<{x.ndim}Q", *reversed(x.shape)) + struct.pack("<IQ", 0, at)); at += (x.nbytes + 31) // 32 * 32
    f.write(b"\0" * (-f.tell() % 32))
    for x in T.values(): f.write(np.ascontiguousarray(x).tobytes()); f.write(b"\0" * (-x.nbytes % 32))
print(f"{out}: {len(T)} tensors, {out.stat().st_size / 1e6:.0f} MB")
