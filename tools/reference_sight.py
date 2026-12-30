# Author: UnusMundusWave
#
# Halo — reference_sight: what the code published with the architecture (transformers, qwen4_exp) sees in an image, with the weights of the file that Halo reads.
# The image comes as `halo-mistral image --pixels` wrote it, so that both look at the same pixels. Compares with what `--out` wrote, if given.
#   python tools/reference_sight.py <images.gguf> <read.rgb> <rows of tokens> <tokens in a row> <out.f32> [seen.f32 of Halo]
import sys, time
import numpy as np, torch
from transformers.models.qwen4_exp import modeling_qwen4_exp as q
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
from weights import File

path, pixels, rows, cols, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; g = File(path); T = lambda n: torch.from_numpy(np.array(g.get(n))).float(); H, W = rows * 32, cols * 32
c = Qwen4ExpVisionConfig(depth=27, hidden_size=1152, intermediate_size=4304, num_heads=16, patch_size=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=2560, num_position_embeddings=2304, hidden_act="gelu_pytorch_tanh", attn_implementation="sdpa")
with torch.device("meta"): m = q.Qwen4ExpVisionModel(c)
w = {"patch_embed.proj.weight": torch.stack([T("v.patch_embd.weight"), T("v.patch_embd.weight.1")], 2), "patch_embed.proj.bias": T("v.patch_embd.bias"), "pos_embed.weight": T("v.position_embd.weight")}
for there, here in {"merger.norm": "v.post_ln", "merger.linear_fc1": "mm.0", "merger.linear_fc2": "mm.2", **{f"blocks.{i}.{a}": f"v.blk.{i}.{b}" for i in range(27) for a, b in {"norm1": "ln1", "norm2": "ln2", "attn.qkv": "attn_qkv", "attn.proj": "attn_out", "mlp.linear_fc1": "ffn_up", "mlp.linear_fc2": "ffn_down"}.items()}}.items():
    for k in ("weight", "bias"): w[f"{there}.{k}"] = T(f"{here}.{k}")
print(m.load_state_dict(w, strict=True, assign=True)); m.eval()
for k, x in list(m.named_children()):
    if "rotary" in k: setattr(m, k, type(x)(c))  # it holds no weight, only its frequencies
x = torch.from_numpy(np.fromfile(pixels, np.uint8).reshape(H, W, 3)).float().permute(2, 0, 1) / 127.5 - 1
x = x.reshape(3, rows, 2, 16, cols, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)[:, :, :, :, :, None].expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(rows * cols * 4, -1)  # square after square, their four patches, both frames the same
t = time.time()
with torch.no_grad(): y = m(x, torch.tensor([[1, rows * 2, cols * 2]])).pooler_output.numpy()
y.astype(np.float32).tofile(out); print(y.shape, f"{time.time() - t:.0f} s")
if len(sys.argv) > 6:
    z = np.fromfile(sys.argv[6], np.float32).reshape(y.shape); same = (y * z).sum(1) / np.linalg.norm(y, axis=1) / np.linalg.norm(z, axis=1); print(f"same direction: {same.mean():.6f} on average, {same.min():.6f} at worst; error {np.linalg.norm(y - z) / np.linalg.norm(y):.5f}")
