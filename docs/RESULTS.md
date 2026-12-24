# Results

Measured on 24 December 2026, on one machine: Radeon 8060S (Strix Halo), 128 GB, 96 GB of it given to the GPU, Windows 11. Full model, NemoChonk-Nano-95B-A7B-Preview, MXFP4 file, INT8 head. "Original" is the private Rust engine this project was ported from.

## Correctness

| Point | Result against the original |
|---|---|
| Generated tokens: 6 texts × 0 to 3 drafts × 200 | 4,800 out of 4,800 identical |
| Logits, whole head, 1,200 positions | equal, bit for bit |
| Accepted drafts | identical |
| Bytes of the weights, 1,075 tensors | identical |
| GPU commands, 4 layers | 1,863 lines identical |
| Tokenizer and chat template | identical on the test texts and on 18 conversations |

`halo-mistral truth` checks the probes against the engine on a short prompt.

## Speed

Tokens per second, median of 5 passes, original and C++ in turn (minimum to maximum). Nothing else ran on the GPU.

| Measure | Original (Rust) | Halo (C++) |
|---|---|---|
| Reading 512 tokens | 1,067 (1,029 to 1,113) | 1,066 (1,021 to 1,114) |
| Reading 4,096 tokens | 1,401 (1,384 to 1,428) | 1,401 (1,392 to 1,417) |
| Writing, short prompt, no draft | 39.43 (38.10 to 39.86) | 40.03 (39.50 to 40.19) |
| Writing, short prompt, 1 draft | 53.80 (53.46 to 54.12) | 54.42 (53.89 to 54.48) |
| Writing, short prompt, 2 drafts | 53.89 (53.49 to 54.15) | 54.15 (53.96 to 54.38) |
| Writing, short prompt, 3 drafts | 47.80 (47.24 to 47.88) | 47.85 (47.62 to 48.03) |
| Writing after 4,096 tokens, no draft | 38.04 (37.39 to 38.30) | 38.25 (37.94 to 38.64) |
| Writing after 4,096 tokens, 2 drafts | 61.58 (59.46 to 62.12) | 62.25 (62.16 to 62.48) |
| Writing after 4,096 tokens, 3 drafts | 62.26 (61.87 to 62.75) | 62.76 (62.73 to 63.33) |

The gain of the drafts depends on the text: the more predictable it is, the more guesses are accepted. The long prompt is made of 4,096 random tokens, so what follows it is not ordinary text: its speeds with drafts do not predict those of a conversation. The short prompt asks why the sky is blue.

The head is filtered: a cheap product finds the few rows that can win, and only these are computed exactly. 2.06 ms per token instead of 3.66 ms, same tokens (`halo-mistral head --n 60 --passes 5`).

## Against llama.cpp

`tools/compare_llama.py`, 24 December 2026. Same model file (MXFP4), same machine, nothing else on the GPU. llama.cpp is the official build of that day, b13681, in its two versions: Vulkan and ROCm 10.0. For each line, the figure kept for llama.cpp is its best one, over the two versions and the settings below. Tokens per second.

| Measure | llama.cpp, Vulkan | llama.cpp, ROCm | Halo | Halo against the best |
|---|---|---|---|---|
| Reading 512 tokens | 419 | 805 | 1,075 | 1.3× |
| Reading 4,096 tokens | 597 | 935 | 1,401 | 1.5× |
| Writing, short prompt, no draft | 21.1 | 19.6 | 40.1 | 1.9× |
| Writing, short prompt, best number of drafts | 27.0 (1 draft) | 25.5 (2 drafts) | 54.4 (1 draft) | 2.0× |
| Writing after 4,096 tokens, best number of drafts | 28.9 (2 drafts) | 27.4 (2 drafts) | 62.9 (3 drafts) | 2.2× |

- Reading, and writing with no draft: `llama-bench`, `-ngl 99 -fa on`, mean of 3 passes, batches of 4,096 tokens (and 2,048 for ROCm). Drafts: `llama-server`, `--spec-type draft-mtp`, 1 and 2 drafts, median of 3 passes, 100 tokens.
- Halo: `halo-mistral parity`, median of 2 passes, 100 tokens, batches of 2,048 tokens.
- Same prompts for the lines with drafts. For reading, each engine reads its own random tokens. Given exactly the 4,096 tokens that Halo reads, `llama-server` reaches about 520 on Vulkan and 870 on ROCm, less than `llama-bench`: the table keeps the higher figure.
- With no draft, llama.cpp is measured on 100 tokens that follow nothing, Halo on 100 tokens that follow the short prompt.
- Three drafts were only tried on an earlier build of llama.cpp (b13465, 18 December, Vulkan): 18.5 on the short prompt, 30.0 after 4,096 tokens. That build was slower: 506 for 4,096 tokens read, 19.0 with no draft. llama.cpp moves fast, and these ratios will age.
- llama.cpp runs hundreds of models on many machines. Halo runs one model, and was written for this chip.

## Cost of the probes

2 drafts, 48 tokens, each level in turn with no probe, median of 5 passes (`halo-mistral probes --n 48 --passes 5`). The tokens are the same at every level.

| Level | Cost per token |
|---|---|
| `words`: ten words after each of the 40 blocks | 3.68 ms, 18.6 % |
| `choices`: ten words to follow each token | 2.15 ms, 10.9 % |
| `units`: the most active units of a block | 0.13 ms, 0.7 % |
| `timings` | 0.05 ms, 0.2 % |
| `routes`, `norms`, `state`, `latent`, `attention`, `path` | 0.01 ms or less, within the noise |

Without a probe, a token takes 19.7 ms on this text (50.8 tokens per second). `words` and `choices` use the same pass of the head when both are on: their costs do not add up, but the pair was not measured.

With the probes off, the commands sent to the GPU are the same as without any probe in the program.

## Words in space

`halo-mistral galaxy --blocks 12,16,20,24,28`. The model reads 4,864 words, one by one, after "The word:". The answers are looked for among all these words, except the three of the question.

| After block | 12 | 16 | 20 | 24 | 28 |
|---|---|---|---|---|---|
| The nearest word shares the theme (chance: 2.0 %) | 59.0 % | 75.0 % | **79.9 %** | 73.9 % | 64.4 % |
| Analogies, right word first, out of 50 | 29 | 35 | **43** | 42 | 34 |
| Analogies, right word in the first five | 40 | 45 | **48** | 44 | 41 |
| Country to capital, ends found out of 20 | 11 | **18** | 17 | 17 | 16 |
| Days: the nearest is the next or the previous, out of 7 | 6 | **7** | 6 | 5 | **7** |
| Months, out of 12 | 8 | **9** | 4 | 2 | 4 |
| Numbers from 0 to 99, out of 100 | **82** | 53 | 14 | 10 | 29 |

- There is no single best block. Numbers are in order early, themes and analogies are clearest in the middle.
- Two relations do not hold as a common shift: an animal to its young (3 out of 10 at best) and a word to its opposite (6 out of 12 at best).
- Three axes keep 13 % of the spread of the whole galaxy, and 63 to 74 % of that of the days.
- The interface reads the galaxy after the block where the most analogies hold among the words of the study.

### The study of the interface

`halo-mistral meaning`. 208 words and 32 sentences, read in 12.6 s. Here the right word is looked for among these words only.

- Analogies: 25 out of 50 after the first block, **44 out of 50** after block 19, the best one. Without the shift, the third word alone gives 18.
- Reliability of the four axes of the compass, at their best block: masculine / feminine 100 %, concrete / abstract 100 %, casual / formal 100 %, negative / positive 100 %. In the last blocks, masculine / feminine drops to 60 % and negative / positive to 55 %. Each word is judged by an axis built without it, on twenty words per axis.
- Steering, on one question about a forest: *Poetry* at strength 2 gives "Beneath its roots, a thousand secrets sleep, and every leaf remembers the rain". *Middle Ages* brings a few old words ("Beneath its boughs dwell hidden streams"). *Irony* does not show.

## Do experts specialise?

`halo-mistral districts`. Twelve short texts of six kinds, read in 3.5 s. The first six place the 14,336 experts, the other six check.

| Measure | Result | By chance |
|---|---|---|
| Experts that give more than half of their work to one kind of text | 35.2 % | |
| Share of their work that stays there, on the six other texts | 78.5 % | 16.7 % |
| Kinds of text recognised from the experts alone | 6 out of 6 | 1 out of 6 |

Specialised experts: Code 1,508, Mathematics 1,138, Law 829, French 595, Cooking 530, Poetry 449. They are rarer in the first layers (105 out of 512 in the first one) than in the middle ones (up to 222).

Two texts of each kind are few. "Kind of text" also means vocabulary and layout: this does not say that an expert *knows* law.

## Limits

- One model, one machine. Nothing was checked elsewhere.
- `indexer` and `streams` have no measured cost.
- The block used for the analogies is chosen on the same 50 analogies: the score is a little flattering.
- Steering was judged on two questions, by eye. It is an observation, not a measure.
