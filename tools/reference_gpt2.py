# Author: UnusMundusWave
#
# Halo — reference_gpt2: what transformers finds with GPT-2, in 32 bits. Writes <out>.json and <out>.f32, read by `halo-mistral match`.
# For each text: tokens, ten likeliest words, attention of block 5, 24 words written without chance, and the state of the last token after every write, as the head would read it.
#   python tools/reference_gpt2.py <folder or name of the model> <out>
import json, sys
import numpy as np, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

TEXTS = ("The queen of France", "The capital of Japan is", "Once upon a time, there was a little girl who lived in a house near the", "def add(a, b):\n    return", "L'été dernier, nous étions à Paris 😀 et")
torch.set_grad_enabled(False); model = GPT2LMHeadModel.from_pretrained(sys.argv[1], attn_implementation="eager").eval(); words = GPT2TokenizerFast.from_pretrained(sys.argv[1]); result, states = [], []
for text in TEXTS:
    kept = []; first = lambda o: o[0] if isinstance(o, tuple) else o
    hooks = [h for b in model.transformer.h for h in (b.ln_2.register_forward_pre_hook(lambda _, i: kept.append(i[0][0, -1].clone())), b.register_forward_hook(lambda _, i, o: kept.append(first(o)[0, -1].clone())))]
    ids = words(text)["input_ids"]; r = model(torch.tensor([ids]), output_attentions=True)
    for h in hooks: h.remove()
    top = r.logits[0, -1].log_softmax(-1).topk(10); states.append(torch.stack([model.transformer.ln_f(k) for k in kept]).numpy())
    said = model.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False, pad_token_id=words.eos_token_id)[0, len(ids):].tolist()
    result.append({"text": text, "ids": ids, "top": top.indices.tolist(), "log": [round(v, 5) for v in top.values.tolist()], "greedy": said, "attention": [[round(v, 5) for v in h] for h in r.attentions[5][0, :, -1].tolist()]})
    print(len(ids), repr(text[:30]), repr(words.decode(said)[:60]))
json.dump(result, open(sys.argv[2] + ".json", "w")); np.stack(states).astype("<f4").tofile(sys.argv[2] + ".f32")
