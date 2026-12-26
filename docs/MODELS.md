# Models

Halo computes three architectures, and eight more are planned. Each one has its own code; the session, the API and the views only know what they have in common (`src/core/Model.cppm`).

| Model | Architecture in the file | Blocks | Width | Writes | Points read | State |
|---|---|---|---|---|---|---|
| GPT-2 (2019) | `gpt2` | 12 | 768 | 24 | 25 | runs |
| Mistral 7B v0.3 (2024) | `llama` | 32 | 4,096 | 64 | 65 | planned |
| DeepSeek-Coder-V2-Lite (2024) | `deepseek2` | 27 | 2,048 | 54 | 55 | planned |
| Gemma 2 2B (2024) | `gemma2` | 26 | 2,304 | 52 | 53 | planned |
| Llama 3.1 8B (2024) | `llama` | 32 | 4,096 | 64 | 65 | planned |
| gpt-oss-20b (2025) | `gpt-oss` | 24 | 2,880 | 48 | 49 | planned |
| Nemotron 3 Nano 30B (2025) | to be read in the file | 52 | 2,688 | 52 | 53 | planned |
| Gemma 4 26B-A4B (2026) | to be read in the file | 30 | 2,816 | 60 | 61 | planned |
| Qwen4 35B-A3B (2026) | `qwen4exp` | 40 | 2,048 | 80 | 81 | planned |
| Qwen3.8 Flash Next (2026) | `qwen4exp` | 48 | 2,560 | 97 | 98 | runs |
| NemoChonk Nano 95B (2026) | `nemochonk` | 40 | 3,072 | 72 | 73 | runs |

Qwen4 35B-A3B has the architecture of Qwen3.8 with other sizes, and some of its weights are joined in one tensor. The code only takes the sizes of Qwen3.8 for now, and refuses the others.

`halo-mistral plan --model file.gguf` prints the plan of a model that runs: its blocks, what each one writes, and the number of points to read.

## Files

| Model | File | Size | SHA-256 |
|---|---|---|---|
| GPT-2 | [model.safetensors](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors) | 0.5 GB | `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707` |
| Qwen3.8 Flash Next, 1 of 4 | [Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-00001-of-00004.gguf](https://huggingface.co/root4k/Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-GGUF/resolve/ce564e5eb8525fcb441e80b8c34f15d07e12cf27/Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-00001-of-00004.gguf) | 0.01 GB | `4448186216b3af4cc558bbce2c3213f01608f8f8b2e5267a9767971dd3ec8082` |
| Qwen3.8 Flash Next, 2 of 4 | [Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-00002-of-00004.gguf](https://huggingface.co/root4k/Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-GGUF/resolve/ce564e5eb8525fcb441e80b8c34f15d07e12cf27/Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-00002-of-00004.gguf) | 49.7 GB | `6fe6142c4474ae55b8635856a20afc12504ae2d50a1c37a876beb444b8034b9f` |
| Qwen3.8 Flash Next, 3 of 4 | [Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-00003-of-00004.gguf](https://huggingface.co/root4k/Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-GGUF/resolve/ce564e5eb8525fcb441e80b8c34f15d07e12cf27/Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-00003-of-00004.gguf) | 32.8 GB | `4b9ab17aaafd407a817af234c46ccc5b7a018460ed55f4da0cd85086c086f266` |
| Qwen3.8 Flash Next, 4 of 4 | [Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-00004-of-00004.gguf](https://huggingface.co/root4k/Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-GGUF/resolve/ce564e5eb8525fcb441e80b8c34f15d07e12cf27/Qwen3.8-Flash-Next-Huihui-v2-UD3.1-Q4_K_XL-00004-of-00004.gguf) | 28.8 GB | `5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36` |
| NemoChonk Nano 95B | [NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/5b23cecc099385045e5a93341377e3996b42a536/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf) | 59.9 GB | `52fdf74c8b99e85edf99ba063331668c2001119cc6b1c3d505ac723499928115` |

These are the files Halo was tested with; each link points to that exact version. To check one: `certutil -hashfile <file> SHA256`.

- GPT-2 also needs `config.json`, `vocab.json` and `merges.txt` from the same page, then `python tools/gpt2_gguf.py <folder> gpt2.gguf`.
- Qwen3.8: keep the four parts in one folder, and give the first one to `--model`. This version was edited so that it does not refuse.
- NemoChonk Nano: the page now offers a later version, in two files. It was not tested.
- Each model has its own licence: read it on its page.

## Where the probes go

A block does not mean the same thing from one model to the next. A block of GPT-2 writes twice in the state, a block of Nemotron once, and block 1 of Qwen3.8 three times. So Halo counts **writes**: each time a part adds something to the state.

The rule is the same for all of them:

1. one point at the entry, before the first block;
2. one point after every write;
3. at each point, the state is read as the head would read it at the end: same mixture of the streams, same normalisation.

Two points that follow each other then differ by what one part wrote, and nothing else.

| Part | What it does | GPT-2 | Qwen3.8 | Nano |
|---|---|---|---|---|
| attention | reads words that came before | every block | blocks 3, 7, 11 … 47 | 8 blocks |
| memory | keeps a summary, updated at each word | – | the 36 other blocks | 32 blocks |
| dense network | works on one word alone | every block | – | 4 blocks |
| experts | 10 small networks chosen out of 512 | – | every block | 28 blocks |
| table | adds what it holds for the last two or three words | – | block 1 | – |

## How a model enters

1. **Read the file.** Its architecture, sizes, formats, tokenizer and chat template. Nothing is taken from the name of the model.
2. **Write the plan.** The `Plan` lists the writes in order. It also says which probes the model can feed.
3. **Write the reference.** A `tools/reference_*.py` runs the code published with the architecture, on the weights of the same file. It does not use anything from Halo.
4. **Compute.** A class that derives from `Model`, and one line in `src/core/Models.cppm`.
5. **Compare.** `halo-mistral match --ref <reference>` must pass before anything else is done with the model:
   - the same tokens for each text;
   - the same state after every write, within a bound relative to its size;
   - the same shares of attention;
   - the ten likeliest words, with the same probabilities;
   - the same words written without chance.
6. **Open the page.** Sizes and views come from the plan. `halo-mistral ui --demo gpt2` and `--demo qwen4exp` show it on simulated data, and the page tests run on each shape.

With experts, a tie can go either way: two experts have nearly the same score, and rounding decides. Halo writes the experts it chose (`match --ref texts.json --experts out.json`). The reference follows them **only** when the two scores are within 0.002, and counts every other disagreement. `match` fails if there is one.

    python tools/gpt2_gguf.py path/to/gpt2 gpt2.gguf
    python tools/reference_gpt2.py path/to/gpt2 ref
    halo-mistral match --model gpt2.gguf --ref ref

## What is proved

**GPT-2**, against transformers in 32 bits, on 5 texts: same tokens, same ten likeliest words, 24 words out of 24 written alike for each text. The states after the 24 writes are within 0.000002 of the reference, relative to their size.

**Qwen3.8 Flash Next**, against the code published with the architecture, on the weights of the same file. Halo keeps the keys and values of the attention in half precision, so there are two references: one in 32 bits, and one that rounds these values as Halo does (`HALF=1`).

| | 32 bits | rounded as in Halo |
|---|---|---|
| 7 short texts: words written alike | 119 of 119 | 119 of 119 |
| the six longest of them: states after the 97 writes, largest gap | 0.0008 | 0.0001 |
| all seven: experts, disagreements other than ties | 0 | 0 |
| a text of 2,400 tokens: next word alike, on the last 64 | 64 | 64 |
| the same: states, largest gap | 0.0003 | 0.0002 |
| the same: experts, disagreements other than ties, of 115,200 choices | 1 | 0 |

The one that remains is 0.0021 apart; a tie is 0.002 at most. This model is sensitive: a small difference in the attention changes some choices of experts further on. A long text is therefore compared with the second reference.

**NemoChonk Nano** writes the same text as the version before the other models came in.

## What each model shows

| | GPT-2 | Qwen3.8 | Nano |
|---|---|---|---|
| Norms, Activations, Engine, Latent space, Comet, Tapestry, Well, Race, Duel, Crossroads | yes | yes | yes |
| Routes | no experts | yes | yes |
| Memory and indexer, in Activations | – | not yet | yes |
| Drafts | – | not yet | yes |
| Galaxy, Compass, Steering, Districts | not yet | not yet | yes |

A view that a model cannot fill is not offered.

## Known limits

- **GPT-2** is computed on the processor, the two others on the GPU. It has no chat template: it continues the text it is given. It was not trained to answer questions.
- **Qwen3.8** keeps the keys and values of its attention in half precision, where the published code keeps 32 bits. Compare it with `--loose 0.005`, and a long text with a reference made with `HALF=1`.
- **Qwen3.8**, letters with accents typed as two characters (a letter, then its accent) are not joined before the text is cut into tokens, as the official code does. Most keyboards and files write a single character.
- **Qwen3.8**, calls to tools come out as plain text; the API does not turn them into `tool_calls`.
- **Qwen3.8**, in block 1, the first push shown by the views holds the write of the table and that of the memory. `match` compares the two apart.
