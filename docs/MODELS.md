# Models

Halo computes four architectures, and eight more are planned. Each one has its own code; the session, the API and the views only know what they have in common (`src/core/Model.cppm`).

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
| Muse Glimmer 1.5 30B (2026) | `muse-glimmer` | 52 | 6,656 | 104 | 105 | runs |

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
| Qwen3.8 Flash Next, smaller, 1 of 2 | [Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/resolve/ce215a14b122365549de2d69c5ea480ff32233d6/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf) | 55.1 GB | `40f369eca301ec6ea318dbb671b3132c26a2f0b89aa5458a7051b33215ee296c` |
| Qwen3.8 Flash Next, smaller, 2 of 2 | [Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/resolve/ce215a14b122365549de2d69c5ea480ff32233d6/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf) | 28.8 GB | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| Its draft layer | [mtp-q2_0.gguf](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/resolve/ce215a14b122365549de2d69c5ea480ff32233d6/mtp-q2_0.gguf) | 0.9 GB | `a22206a4d74eafbf31063a84610292535fb3b49af9a339963817fd04aed81e4d` |
| Its image part | [mmproj-Qwen3.8-Flash-Next-BF16.gguf](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/resolve/9f47b00b7e93105076cd26ec6bb67c5c2db96d04/mmproj-Qwen3.8-Flash-Next-BF16.gguf) | 0.9 GB | `b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0` |
| NemoChonk Nano 95B | [NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/5b23cecc099385045e5a93341377e3996b42a536/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf) | 59.9 GB | `52fdf74c8b99e85edf99ba063331668c2001119cc6b1c3d505ac723499928115` |
| Its image part | [mmproj-NemoChonk-Nano-95B-A7B-Uncensored-BF16.gguf](https://huggingface.co/Orion-zhen/NemoChonk-Nano-95B-A7B-Uncensored-Gufo-GGUF/resolve/9e0c3af65bbdef2b973b422236d6d710804a6099/mmproj-NemoChonk-Nano-95B-A7B-Uncensored-BF16.gguf) | 3.4 GB | `8974004dca37ee3948073432eaa17d0f8881b3b2d22122b78ead9b067f5c9ee6` |
| Muse Glimmer 1.5 30B | [Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF/resolve/403793ef54824fbda7f3ce8475eb22c67bbea2c0/Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf) | 15.7 GB | `84a4226172ec421ce4cfe0ae982df59ca85b0378e6aef58868a2a19adda8e04d` |
| Its draft model | [dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF/resolve/403793ef54824fbda7f3ce8475eb22c67bbea2c0/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) | 1.9 GB | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| Its image part | [mmproj-Muse-Glimmer-1.5-30B-INT4.gguf](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF/resolve/403793ef54824fbda7f3ce8475eb22c67bbea2c0/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf) | 1.7 GB | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |

These are the files Halo was tested with; each link points to that exact version. To check one: `certutil -hashfile <file> SHA256`.

- GPT-2 also needs `config.json`, `vocab.json` and `merges.txt` from the same page, then `python tools/gpt2_gguf.py <folder> gpt2.gguf`.
- Qwen3.8: keep the parts of one version in one folder, and give the first one to `--model`. Both versions were edited so that they do not refuse. The smaller one takes about 57 GB of the memory of the GPU.
- Qwen3.8 can write with drafts: its draft layer is a file of its own, given with `--draft layer.gguf`. `--mtp n` sets how many drafts it may write per step (0 to 4). The first answer of a conversation is the same with and without them; [the next ones can differ](RESULTS.md#do-drafts-change-the-words).
- Qwen3.8 and NemoChonk Nano read images with their image part, a file of its own given with `--mmproj`: see [the API](API.md). It takes about 1.2 GB more for Qwen3.8 and 3.7 GB for Nano. `halo-mistral image --mmproj file.gguf --file photo.jpg` tries it alone.
- NemoChonk Nano: the page now offers a later version, in two files. It was not tested.
- Muse Glimmer: this version was edited so that it does not refuse. Its weights were trained for this format, four bits, and are read as they are. Its draft model is given with `--draft`, and `--mtp n` sets how many drafts it may write per step (0 to 15); the text is the same with and without them. Its image part is given with `--mmproj`.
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
4. **Compute.** A class that derives from `Model`, in a module of its own, with its kernels in a folder of their own (`src/core/Nano.cppm` and `shaders/nano/`, `src/core/Qwen.cppm` and `shaders/qwen/`), and one line in `src/core/Models.cppm`.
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
| 7 short texts: next words alike | 118 of 118 | 118 of 118 |
| the same: states after the 97 writes, largest gap | 0.0004 | 0.0001 |
| the same: experts, disagreements other than ties | 0 | 0 |
| a text of 2,400 tokens: next word alike, on the last 64 | 64 | 64 |
| the same: states after the last token, largest gap | 0.04 | 0.04 |
| the same: experts, disagreements other than ties, of 115,200 choices | 42 | 0 |

A tie is 0.002 at most. This model is sensitive: a small difference in rounding changes some choices of experts further on, and the states then move apart. A long text is therefore compared with the second reference. Even so, `match --loose 0.005` reports the long text as different: its words and its choices agree, but its last states are 0.04 apart and the log-probabilities 0.1.

One word of the short texts is left out: in the reference, its two likeliest candidates are too close to call.

On the version for Strix Halo (28 December 2026, same file, `--mode exact`, references rounded as in Halo, which follow the experts this version chose when two scores tie): 118 words of 118 on the short texts, with states within 0.0001. On the long text, 63 words of 63, a 64th being too close to call in the reference; states after the last token within 0.01; no disagreement other than ties among the 115,200 choices of experts.

These numbers replace those published before 27 December 2026. Halo then read the values of the word table (block 1) in the wrong order, and so did the tool that makes the reference: they agreed, and both were wrong. Each format is now also compared with the Python package of ggml.

This table is for the four-part file, with `--mode exact`. In the default mode, the 118 words are the same, but `match --loose 0.005` reports five of the seven short texts as different: the largest gap is about 0.2 on the states, and 0.4 on the log-probabilities of the ten likeliest words.

The smaller file rounds its weights much more, and small differences grow faster in it. Against the same published code, on 8 texts of 4 to 2,400 tokens, every next word that was compared is the same in both modes. The experts chosen are not always:

| Smaller file: experts that differ from the reference | default mode | `--mode exact` |
|---|---|---|
| 7 short texts, 119 tokens | 1.5 % | 0.1 % |
| a text of 2,400 tokens | 3.1 % | 1.5 % |

The default mode reads a prompt faster and rounds more. `--mode exact` reads it as it writes, a few tokens at a time.

**Muse Glimmer 1.5**, against the code published with the architecture, on the weights of the same file, 4 texts: every next word is the same, 284 of 284. On the two shorter texts the states are within 0.001 of the reference and the log-probabilities of the ten likeliest words within 0.005. On the two longer ones the gaps are larger: up to 0.01 on the states and 0.06 on the log-probabilities, so `match --loose 0.01` reports them as different. The text is the same with no draft and with 15.

**NemoChonk Nano** writes the same text as the version before the other models came in.

## What each model shows

| | GPT-2 | Qwen3.8 | Nano |
|---|---|---|---|
| Norms, Activations, Engine, Latent space, Comet, Tapestry, Well, Race, Duel, Crossroads | yes | yes | yes |
| Routes | no experts | yes | yes |
| Memory and indexer, in Activations | – | yes | yes |
| Drafts | – | yes | yes |
| Galaxy, Compass, Steering, Districts | not yet | yes | yes |

A view that a model cannot fill is not offered.

## Known limits

- **GPT-2** is computed on the processor, the others on the GPU. It has no chat template: it continues the text it is given. It was not trained to answer questions.
- **Qwen3.8** keeps the keys and values of its attention in half precision, where the published code keeps 32 bits. Compare it with `--mode exact --loose 0.005`, and a long text with a reference made with `HALF=1`.
- **Qwen3.8**, letters with accents typed as two characters (a letter, then its accent) are not joined before the text is cut into tokens, as the official code does. Most keyboards and files write a single character.
- **Qwen3.8**, calls to tools come out as plain text; the API does not turn them into `tool_calls`.
- **Qwen3.8**, in block 1, the first push shown by the views holds the write of the table and that of the memory. `match` compares the two apart.
