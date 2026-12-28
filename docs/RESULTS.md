# Results

Speeds and correctness measured on 25 December 2026, the rest on the 24th, on one machine: Radeon 8060S (Strix Halo), 128 GB, 96 GB of it given to the GPU, Windows 11. Full model, NemoChonk-Nano-95B-A7B-Preview, MXFP4 file, default mode. "Original" is the private Rust engine this project was ported from.

## Correctness

| Point | Result |
|---|---|
| Generated tokens against the original: 6 texts × 0 to 3 drafts × 200 | 4 texts out of 6 identical; the two others leave the original at tokens 72 and 101, where two words are nearly tied: the exact calculation agrees once with each version |
| Same tokens with 0, 1, 2 or 3 drafts | always |
| Best token against the exact calculation, done on the processor: 310 positions of 4 texts | 304 the same (98.1 %) |
| The same with `--mode exact` | 308 (99.4 %) |
| Tokenizer and chat template against the original | identical on the test texts and on 18 conversations |

The default mode rounds a little more than `--mode exact`; the speeds are those of the default mode. `halo-mistral truth` checks the probes against the engine on a short prompt.

## Speed

Tokens per second, median of 5 passes (minimum to maximum), 100 tokens written, 25 December 2026. Nothing else ran on the GPU. The prompt is read with `--ub 4096`; with the default setting, 4,096 tokens are read at 2,041.

| Measure | Halo |
|---|---|
| Reading 512 tokens | 1,579 (1,559 to 1,635) |
| Reading 4,096 tokens | 2,119 (2,039 to 2,164) |
| Writing, short prompt, no draft | 40.82 (40.71 to 41.20) |
| Writing, short prompt, 1 draft | 59.56 (58.19 to 60.10) |
| Writing, short prompt, 2 drafts | 64.58 (63.75 to 65.21) |
| Writing, short prompt, up to 3 drafts | 63.06 (61.27 to 63.26) |
| Writing after 4,096 tokens, no draft | 39.28 (38.90 to 39.61) |
| Writing after 4,096 tokens, 2 drafts | 58.04 (57.60 to 58.36) |
| Writing after 4,096 tokens, up to 3 drafts | 73.89 (53.17 to 75.17) |

What drafts bring depends on the text: the more predictable it is, the more guesses are accepted. The long prompt is made of 4,096 random tokens, so what follows it is not ordinary text: its speeds with drafts do not predict those of a conversation. The short prompt asks why the sky is blue.

## Against llama.cpp

`tools/compare_llama.py`, 25 December 2026. Same model file (MXFP4), same machine, nothing else on the GPU. llama.cpp is the official build of that day, b13710, in its two versions: Vulkan and ROCm 10.0. "The best" is the better of the two. Tokens per second.

| Measure | llama.cpp, Vulkan | llama.cpp, ROCm | Halo | Halo against the best |
|---|---|---|---|---|
| Reading 512 tokens | 413 | 807 | 1,579 | 2.0× |
| Reading 4,096 tokens | 599 | 934 | 2,119 | 2.3× |
| Writing, short prompt, no draft | 21.2 | 19.7 | 40.8 | 1.9× |
| Writing, short prompt, best number of drafts | 26.6 (1 draft) | 25.4 (2 drafts) | 64.6 (2 drafts) | 2.4× |
| Writing after 4,096 tokens, best number of drafts | 30.6 (2 drafts) | 26.9 (2 drafts) | 73.9 (chosen by the engine) | 2.4× |

- Reading, and writing with no draft: `llama-bench`, `-ngl 99 -fa on`, mean of 3 passes, batches of 4,096 tokens (and 2,048 for ROCm). Drafts: `llama-server`, `--spec-type draft-mtp`, 1 and 2 drafts, median of 3 passes, 100 tokens.
- Halo: `halo-mistral parity`, median of 5 passes, 100 tokens, batches of 4,096 tokens.
- Same prompts for the lines with drafts. For reading, each engine reads its own random tokens. Given exactly the 4,096 tokens that Halo reads, `llama-server` reaches about 520 on Vulkan and 870 on ROCm, less than `llama-bench`: the table keeps the higher figure.
- With no draft, llama.cpp is measured on 100 tokens that follow nothing, Halo on 100 tokens that follow the short prompt.
- Three drafts were not tried on this build of llama.cpp. llama.cpp moves fast, and these ratios will age.
- llama.cpp runs hundreds of models on many machines. Halo runs one model, and was written for this chip.

## Against Gufo

`tools/compare_llama.py`, 25 December 2026, same machine, nothing else on the GPU. [Gufo](https://github.com/gufo-org/gufo) 0.44.0 does not open the file used above, so both engines read another build of the same model: `NemoChonk-Nano-95B-A7B-Uncensored-Gufo-Q8_0-MXFP4.gguf`, with its draft layer in a file of its own. Tokens per second, median (minimum to maximum).

| Measure | Halo | Gufo | Halo against Gufo |
|---|---|---|---|
| Reading 512 tokens | 1,621 (1,612 to 1,632) | 1,792 (1,791 to 1,793) | -10 % |
| Reading 4,096 tokens | 2,142 (2,132 to 2,145) | 2,208 (2,207 to 2,209) | -3 % |
| Writing, no draft: why the sky is blue | 41.4 (41.2 to 41.5) | 39.3 (39.2 to 39.6) | +5 % |
| Writing, no draft: a numbered list | 41.3 (41.2 to 41.3) | 39.3 (39.3 to 39.5) | +5 % |
| Writing, no draft: a plain sentence | 41.0 (40.4 to 41.2) | 39.8 (39.8 to 39.9) | +3 % |
| Writing, no draft: a C++ header | 41.3 (41.2 to 41.3) | 39.4 (39.3 to 39.4) | +5 % |
| Writing, with drafts: why the sky is blue | 55.6 (55.3 to 55.7) | 52.8 (52.5 to 54.6) | +5 % |
| Writing, with drafts: a numbered list | 62.3 (60.2 to 62.6) | 77.1 (77.0 to 80.3) | -19 % |
| Writing, with drafts: a plain sentence | 61.0 (60.6 to 61.0) | 55.0 (54.8 to 55.3) | +11 % |
| Writing, with drafts: a C++ header | 81.8 (80.5 to 81.9) | 85.1 (85.0 to 85.7) | -4 % |

- Same prompts for the lines about writing, 100 tokens, 3 passes. Each engine is timed by its own clock. The plain sentence and the C++ header have one token less for Gufo, which does not add the mark that starts a text.
- Reading: each engine reads its own random tokens. Gufo: `gufo bench`, two runs, each one a mean of 3 passes.
- Drafts: 2 for Halo; Gufo with `--speculative mtp` and its own settings.
- `gufo bench` shows 170 to 177 tokens per second with drafts, on a text of its own that was not compared.

## Branch strix-qwen

28 December 2026, same machine, same files, same questions and same settings as in the next section, with the program built from this branch. The main branch was measured between two series of this one. Strata was not measured again: its figures are those of 27 December. The main branch gave higher figures than the day before, so a gap of a few percent with Strata says nothing. Tokens per second, median (minimum to maximum); 5 passes for this branch, 3 for the two others.

| | Branch strix-qwen | Main branch | Strata, the day before |
|---|---|---|---|
| Reading 622 to 695 tokens | 1,057 (872 to 1,073) | 981 (833 to 1,000) | 691 (627 to 701) |
| Reading 5,910 to 6,003 tokens | 1,239 (1,189 to 1,248) | 1,087 (1,054 to 1,100) | 1,456 (1,382 to 1,476) |
| Writing: why the sky is blue | 49.1 (47.7 to 49.8) | 46.8 (45.8 to 47.0) | 48.3 (47.3 to 49.3) |
| Writing: a list of numbers | 76.3 (76.0 to 77.7) | 72.0 (70.0 to 73.7) | 62.1 (61.3 to 62.8) |
| Writing: a C++ header | 75.4 (75.2 to 76.6) | 70.5 (69.4 to 71.3) | 77.7 (75.5 to 80.0) |
| Writing: a short story | 40.9 (40.3 to 41.6) | 36.4 (36.2 to 37.5) | 39.9 (39.8 to 42.3) |

Of the 20 answers written with the same question by both branches, 19 are the same word for word; one story takes another word halfway.

## Against Strata

27 December 2026, same machine, nothing else on the GPU. [Strata](https://github.com/Niko1221/Strata) 0.1.94 and Halo read the same files: Qwen3.8 Flash Next in its [smaller version](MODELS.md#files), and the same draft layer. Tokens per second, median (minimum to maximum).

| Measure | Halo | Strata | Halo against Strata |
|---|---|---|---|
| Reading 622 to 695 tokens | 819 (756 to 938) | 691 (627 to 701) | +19 % |
| Reading 5,910 to 6,003 tokens | 1,047 (952 to 1,058) | 1,456 (1,382 to 1,476) | -28 % |
| Writing: why the sky is blue | 43.1 (38.3 to 45.5) | 48.3 (47.3 to 49.3) | -11 % |
| Writing: a list | 68.0 (64.7 to 70.3) | 62.1 (61.3 to 62.8) | +9 % |
| Writing: code | 62.3 (61.1 to 69.0) | 77.7 (75.5 to 80.0) | -20 % |
| Writing: a story | 35.8 (32.4 to 37.7) | 39.9 (39.8 to 42.3) | -10 % |

- Same questions for both, sent to their server by the same program: temperature 0, no thinking, 200 tokens at most. That program times both: reading, from the request to the first token; writing, from the first token to the last.
- 5 passes for Halo, 3 for Strata. They were not measured in turn: Strata ran four hours earlier. From one run to the next, Halo moves by 5 to 15 %, so the small gaps mean little.
- Halo: context of 16,384 tokens, up to 4 drafts, default mode. Strata: the settings of its launcher, with a context of 262,144 tokens, room for 4 requests at a time, and up to 4 drafts.
- In its default mode, Halo rounds more when it reads a prompt: [what it changes](MODELS.md#what-is-proved).

## Cost of the probes

2 drafts, 48 tokens, each level in turn with no probe, median of 5 passes (`halo-mistral probes --n 48 --passes 5`). The tokens are the same at every level.

| Level | Cost per token |
|---|---|
| `words`: ten words after each of the 40 blocks | 3.68 ms, 18.6 % |
| `choices`: ten words to follow each token | 2.15 ms, 10.9 % |
| `units`: the most active units of a block | 0.13 ms, 0.7 % |
| `timings` | 0.05 ms, 0.2 % |
| `routes`, `norms`, `state`, `latent`, `attention`, `path` | 0.01 ms or less, within the noise |

Without a probe, a token takes 19.7 ms on this text (50.8 tokens per second). `words` and `choices` were not measured together.

With the probes off, the engine does nothing more than without them.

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

## What does each memory keep?

`halo-mistral lab`, 26 December 2026. NemoChonk Nano has two memories: that of its attention, and a recurrent one. The model reads a text ("The code is 4172. From now on, answer in French.") and a second one, with another code and another language. It is then given the attention memory of one and the recurrent memory of the other, and asked for the code. 12 pairs, no draft, always the likeliest word.

| Memories given | Code of the attention memory | Code of the recurrent memory | Language of the attention memory | Language of the recurrent memory |
|---|---|---|---|---|
| Attention of the first, recurrent of the second | 12 out of 12 | 0 | 2 | 10 |
| Attention of the second, recurrent of the first | 12 out of 12 | 0 | 3 | 9 |
| Attention of the first, recurrent left empty | 12 out of 12 | | 2 | |

- With both memories of the same text, the code and the language are right 12 times out of 12, for each of the two texts.
- The five answers whose language does not follow the recurrent memory are in English, in pairs where one of the texts asks for English. With no recurrent memory, the model always answers in English.
- Short texts, one kind of fact, one kind of instruction, one model: this does not say that every fact is in one memory and every instruction in the other.

## Do a few experts hold the model together?

`halo-mistral lab`, 26 December 2026. The 14,336 experts are listened to over 789 tokens, then some of them are silenced: the router takes the next ones instead. Mean surprise on other texts, in nats per token; lower is better.

| Silenced | The loudest | The most called | By chance, same layers, two draws |
|---|---|---|---|
| 0 | 1.437 | 1.437 | 1.437 |
| 3 | 1.437 | 1.451 | 1.437 and 1.437 |
| 10 | 1.437 | 1.467 | 1.443 and 1.443 |
| 30 | 1.444 | 1.519 | 1.434 and 1.441 |
| 100 | 1.459 | 1.591 | 1.448 and 1.439 |

No small group found this way: the text written afterwards stays correct in every trial. Silencing the most called costs more than chance, as expected, since they serve more often. "Loudest" is the largest value written; another choice could find other experts.

## Limits

- One model, one machine. Nothing was checked elsewhere.
- `indexer` and `streams` have no measured cost.
- The block used for the analogies is chosen on the same 50 analogies: the score is a little flattering.
- Steering was judged on two questions, by eye. It is an observation, not a measure.
