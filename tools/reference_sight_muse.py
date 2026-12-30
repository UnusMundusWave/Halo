# Author: UnusMundusWave
#
# Halo — reference_sight_muse: what the code published with the architecture (transformers, muse_glimmer) sees in an image, with the weights of the file that Halo reads. One block in memory at a time.
# The image comes as `halo-mistral image --pixels` wrote it. Compares with what `--out` wrote, if given. The places are those of version 1.5: rows then columns, read with grid_sample.
#   python tools/reference_sight_muse.py <images.gguf> <read.rgb> <rows of tokens> <tokens in a row> <out.f32> [seen.f32 of Halo] [image file, to compare the pixels too]
import sys, time
import numpy as np, torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer as q
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerVisionConfig
from weights import File

path, pixels, rows, cols, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; g = File(path); T = lambda n: torch.from_numpy(np.array(g.get(n))).float(); H, W, R, C = rows * 28, cols * 28, rows * 2, cols * 2; torch.set_grad_enabled(False)
c = MuseGlimmerVisionConfig(rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, attn_implementation="sdpa"); D, N = c.hidden_size, c.num_attention_heads
half = lambda w: w.reshape(N, D // N // 2, 2, -1).transpose(1, 2).reshape(w.shape)  # the file keeps the two values that turn together side by side, the code half a head apart
WHERE = {"norm1": "ln1", "norm2": "ln2", "q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "attn.proj": "attn_out", "fc1": "ffn_up", "fc2": "ffn_down"}


class Block(nn.Module):
    """One block in memory at a time."""
    def __init__(self, i, layer): super().__init__(); self.i, self.kind, self.keys = i, type(layer), list(layer.state_dict())
    def forward(self, *a, **k):
        with torch.device("meta"): layer = self.kind(c)
        w = {}
        for n in self.keys: b = next(b for a_, b in WHERE.items() if a_ in n); x = T(f"v.blk.{self.i}.{b}.{n.rsplit('.', 1)[1]}"); w[n] = half(x) if b in ("attn_q", "attn_k") else x
        layer.load_state_dict(w, strict=True, assign=True); return layer(*a, **k)


class Enter(nn.Module):
    def forward(self, x, grid, **k):
        w = torch.stack([T("v.patch_embd.weight"), T("v.patch_embd.weight.1")], 1).reshape(D, -1); at = lambda n: (torch.arange(n) + 0.5) * 2 / n - 1; y, x_ = torch.meshgrid(at(R), at(C), indexing="ij")
        table = T("v.position_embd.weight").reshape(1, 32, 32, D).permute(0, 3, 1, 2); return x @ w.T + nn.functional.grid_sample(table, torch.stack([x_, y], -1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0).reshape(-1, D)


with torch.device("meta"): m = q.MuseGlimmerVisionModel(c)
m.patch_embedder = Enter(); m.layers = nn.ModuleList([Block(i, x) for i, x in enumerate(m.layers)]); m.rotary_emb = type(m.rotary_emb)(c)
print(m.load_state_dict({f"{a}.{k}": T(f"v.{b}.{k}") for a, b in {"ln_pre": "pre_ln", "ln_post": "post_ln"}.items() for k in ("weight", "bias")}, strict=True, assign=True))
raw = np.fromfile(pixels, np.uint8).reshape(H, W, 3)
if len(sys.argv) > 7:
    from PIL import Image
    theirs = np.array(Image.open(sys.argv[7]).convert("RGB").resize((W, H), Image.LANCZOS)); d = np.abs(theirs.astype(int) - raw); print(f"pixels against Pillow: {d.max()} at most, {(d > 0).mean():.5f} of them differ")
x = torch.from_numpy(raw.copy()).float().permute(2, 0, 1) / 255; x = (x - 0.5) / 0.5; x = x.reshape(3, R, 14, C, 14).permute(1, 3, 0, 2, 4)[:, :, None].expand(-1, -1, 2, -1, -1, -1).reshape(R * C, -1); t = time.time()
y = m(x, torch.tensor([[1, R, C]])).last_hidden_state; act = nn.GELU()
y = (act(act(y @ T("mm.0.weight").T) @ T("mm.1.weight").T) @ T("mm.2.weight").T).numpy(); y.astype(np.float32).tofile(out); print(y.shape, f"{time.time() - t:.0f} s")
if len(sys.argv) > 6:
    z = np.fromfile(sys.argv[6], np.float32).reshape(y.shape); same = (y * z).sum(1) / np.linalg.norm(y, axis=1) / np.linalg.norm(z, axis=1); print(f"same direction: {same.mean():.6f} on average, {same.min():.6f} at worst; error {np.linalg.norm(y - z) / np.linalg.norm(y):.5f}")
