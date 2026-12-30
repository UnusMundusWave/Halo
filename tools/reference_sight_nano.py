# Author: UnusMundusWave
#
# Halo — reference_sight_nano: what the code published with the architecture (transformers, pixtral and mistral3) sees in an image, with the weights of the file that Halo reads. One block in memory at a time.
# The image comes as `halo-mistral image --pixels` wrote it. Compares with what `--out` wrote, if given.
#   python tools/reference_sight_nano.py <images.gguf> <read.f32> <rows of tokens> <tokens in a row> <out.f32> [seen.f32 of Halo]
import sys, time
import numpy as np, torch
from torch import nn
from transformers.models.pixtral.configuration_pixtral import PixtralVisionConfig
from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel
from transformers.models.mistral3 import modeling_mistral3 as q
from types import SimpleNamespace
from weights import File

path, pixels, rows, cols, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; g = File(path); T = lambda n: torch.from_numpy(np.array(g.get(n))).float(); H, W = rows * 28, cols * 28
c = PixtralVisionConfig(hidden_size=2048, intermediate_size=6144, num_hidden_layers=30, num_attention_heads=16, patch_size=14, image_size=1540, hidden_act="silu", attn_implementation="sdpa")
half = lambda w: w.reshape(16, 64, 2, 2048).transpose(1, 2).reshape(2048, 2048)  # the file keeps the two values that turn together side by side, the code half a head apart
with torch.device("meta"): m = PixtralVisionModel(c); p = q.Mistral3MultiModalProjector(SimpleNamespace(vision_config=c, text_config=SimpleNamespace(rms_norm_eps=1e-5, hidden_size=3072), spatial_merge_size=2, vision_feature_layer=-1, multimodal_projector_bias=False, projector_hidden_act="gelu"))
WHERE = {"attention_norm": "ln1", "ffn_norm": "ln2", "q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_out", "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}


class Block(nn.Module):
    """One block in memory at a time."""
    def __init__(self, i, layer): super().__init__(); self.i, self.kind, self.keys = i, type(layer), list(layer.state_dict())
    def forward(self, *a, **k):
        with torch.device("meta"): layer = self.kind(c)
        w = {}
        for n in self.keys: b = next(b for a_, b in WHERE.items() if a_ in n); x = T(f"v.blk.{self.i}.{b}.weight"); w[n] = half(x) if b in ("attn_q", "attn_k") else x
        layer.load_state_dict(w, strict=True, assign=True); return layer(*a, **k)


layers = m.transformer.layers; m.transformer.layers = nn.ModuleList([Block(i, x) for i, x in enumerate(layers)])
print(m.load_state_dict({"patch_conv.weight": T("v.patch_embd.weight"), "ln_pre.weight": T("v.pre_ln.weight")}, strict=True, assign=True), p.load_state_dict({"norm.weight": T("mm.input_norm.weight"), "patch_merger.merging_layer.weight": T("mm.patch_merger.weight"), "linear_1.weight": T("mm.1.weight"), "linear_2.weight": T("mm.2.weight")}, strict=True, assign=True))
for k, x in list(m.named_children()):
    if "rotary" in type(x).__name__.lower(): setattr(m, k, type(x)(c))  # it holds no weight, only its frequencies
x = torch.from_numpy(np.fromfile(pixels, np.float32).reshape(H, W, 3)).permute(2, 0, 1)[None]; t = time.time()
with torch.no_grad(): y = p(m(x, image_sizes=torch.tensor([[H, W]])).last_hidden_state.squeeze(0), torch.tensor([[H, W]])).numpy()
y.astype(np.float32).tofile(out); print(y.shape, f"{time.time() - t:.0f} s")
if len(sys.argv) > 6:
    z = np.fromfile(sys.argv[6], np.float32).reshape(y.shape); same = (y * z).sum(1) / np.linalg.norm(y, axis=1) / np.linalg.norm(z, axis=1); print(f"same direction: {same.mean():.6f} on average, {same.min():.6f} at worst; error {np.linalg.norm(y - z) / np.linalg.norm(y):.5f}")
