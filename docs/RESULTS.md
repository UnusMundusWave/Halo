# Results

Speeds of one conversation measured on 31 December 2026, with the version of the 30th (`464849a`). The comparisons with other engines date from 25 to 28 December, when each model had a branch of its own: the two branches are now one. The speeds of several agents were measured on the 30th. The views were measured on the 24th to 26th with the general version. One machine: Radeon 8060S (Strix Halo), 128 GB, 96 GB of it given to the GPU, Windows 11. Unless said otherwise: full model, NemoChonk-Nano-95B-A7B-Preview, MXFP4 file, default mode. The speeds of the general version are on [its branch](https://github.com/UnusMundusWave/Halo/blob/vulkan-generic/docs/RESULTS.md).

## Correctness

| Point | Result |
|---|---|
| Generated tokens against the original: 6 texts × 0 to 3 drafts × 200 | 4 texts out of 6 identical; the two others leave the original at token 101 |
| Same tokens with 0, 1, 2 or 3 drafts | always |
| Best token against the exact calculation, done on the processor: 310 positions of 4 texts | 304 the same (98.1 %) |
| The same with `--mode exact` | 308 (99.4 %) |
| Tokenizer and chat template against the original | identical on the test texts and on 18 conversations |

The first three lines were checked on 28 December 2026; the two others were checked with the general version. The default mode rounds a little more than `--mode exact`; the speeds are those of the default mode. `halo-mistral truth` checks the probes against the engine on a short prompt.

## Method

| Term | Definition |
|---|---|
| Context | tokens really in the prompt, counted by the server |
| Prefill (reading) | tokens of the prompt that were not reused / TTFT |
| TTFT | from the request to the first token, timed by the client |
| Decode (writing) | (tokens - 1) / (time of the last token - time of the first) |
| Total | from the request to the last token |
| Cold | no token reused: each prompt starts with a line of its own, and the server confirms it |
| Warm | next question of the same conversation; the tokens reused are given |
| MTP n | up to n drafts per step |
| MTP accepted | drafts kept / drafts proposed, over the 5 passes |

- Every comparison gives the same file to both engines.
- Qwen3.8 is timed with the smaller file, IQ3_S, only. How far its rounding goes: [the guide of the models](MODELS.md#what-is-proved). Its loss of quality against the larger file was not measured on tasks.

## Speed

31 December 2026.

| | |
|---|---|
| Machine | Ryzen AI Max+ 395, Radeon 8060S, 128 GB at 8,000 MT/s, 96 GB of it for the GPU |
| System | Windows 11 (10.0.26300), AMD driver 32.0.32031.5009, Vulkan |
| Engine | Halo `464849a`, `serve --seats 1 --ctx 81920`, default mode |
| Nano | NemoChonk-Nano-95B-A7B-Preview, MXFP4, 59.9 GB; `--mtp 3` or `0` |
| Qwen3.8 | Qwen3.8-Flash-Next-GSQ-RCO-abliterated, IQ3_S, 83.9 GB, draft layer mtp-q2_0; `--mtp 4` or `0` |
| Request | one at a time, temperature 0, no thinking, 200 tokens at most |
| Prompt | real source code, cache empty |
| Passes | 5, median |
| Load | nothing else computed on the GPU; the desktop was in use |
| Tool | first version of `tools/measure.py`: same questions, same timing |

Prefill and decode in tokens per second. Median (minimum to maximum).

### By context, cold

About 150 words asked on the code; 101 to 200 tokens written.

NemoChonk Nano:

| Context | TTFT, s | Prefill | Decode, no MTP | Decode, MTP 3 | MTP accepted | Total, s |
|---|---|---|---|---|---|---|
| 474 | 0.35 (0.35 to 0.36) | 1,337 (1,302 to 1,338) | 40.2 (36.9 to 40.6) | 62.1 (62.0 to 63.5) | 50 % | 3.3 (2.1 to 3.6) |
| 3,922 | 1.97 (1.96 to 2.24) | 1,986 (1,755 to 2,005) | 39.6 (37.4 to 40.1) | 62.1 (52.2 to 64.8) | 49 % | 5.1 (4.3 to 5.7) |
| 15,980 | 8.39 (8.29 to 9.49) | 1,905 (1,683 to 1,928) | 39.6 (37.0 to 39.9) | 52.2 (46.7 to 54.9) | 42 % | 11.8 (11.6 to 13.6) |
| 63,973 | 41.24 (39.29 to 43.13) | 1,551 (1,483 to 1,628) | 38.4 (35.6 to 39.0) | 47.3 (43.9 to 53.4) | 42 % | 43.9 (41.4 to 45.6) |

Qwen3.8 Flash Next:

| Context | TTFT, s | Prefill | Decode, no MTP | Decode, MTP 4 | MTP accepted | Total, s |
|---|---|---|---|---|---|---|
| 411 | 0.43 (0.42 to 0.45) | 960 (904 to 976) | 28.4 (28.2 to 28.7) | 43.0 (41.9 to 50.6) | 62 % | 4.8 (4.4 to 5.0) |
| 3,852 | 3.04 (3.02 to 3.06) | 1,267 (1,260 to 1,277) | 28.0 (27.2 to 28.1) | 42.7 (35.0 to 43.2) | 63 % | 7.1 (7.0 to 8.4) |
| 15,940 | 13.03 (12.99 to 13.14) | 1,223 (1,213 to 1,227) | 27.7 (25.7 to 27.9) | 45.5 (42.6 to 46.5) | 68 % | 17.3 (17.1 to 17.5) |
| 63,871 | 56.03 (55.84 to 59.29) | 1,140 (1,077 to 1,144) | 25.8 (25.5 to 26.0) | 41.5 (40.7 to 42.5) | 65 % | 60.8 (60.5 to 64.2) |

### Next question, warm

100 tokens at most.

NemoChonk Nano:

| Context | Reused | TTFT, s | Decode, MTP 3 | MTP accepted |
|---|---|---|---|---|
| 673 | 474 | 0.23 (0.19 to 0.24) | 59.6 (58.4 to 62.6) | 46 % |
| 4,138 | 3,922 | 0.25 (0.21 to 0.25) | 55.0 (52.9 to 56.8) | 44 % |
| 16,173 | 15,980 | 0.24 (0.23 to 0.29) | 58.4 (52.7 to 62.2) | 56 % |
| 64,108 | 63,973 | 0.24 (0.21 to 0.30) | 52.9 (48.9 to 62.0) | 53 % |

Qwen3.8 Flash Next:

| Context | Reused | TTFT, s | Decode, MTP 4 | MTP accepted |
|---|---|---|---|---|
| 633 | 606 | 0.11 (0.11 to 0.11) | 36.9 (33.4 to 38.7) | 47 % |
| 4,052 | 4,025 | 0.11 (0.11 to 0.11) | 35.5 (34.9 to 37.6) | 47 % |
| 16,155 | 16,128 | 0.11 (0.11 to 0.14) | 36.7 (34.2 to 40.6) | 54 % |
| 64,098 | 64,071 | 0.12 (0.12 to 0.13) | 38.3 (32.4 to 40.5) | 58 % |

### By kind of answer, cold

Prompts of 33 to 50 tokens.

NemoChonk Nano:

| Answer | Decode, no MTP | Decode, MTP 3 | MTP accepted |
|---|---|---|---|
| a C++ header | 41.3 (40.4 to 41.3) | 97.7 (96.9 to 98.8) | 88 % |
| a list of numbers | 41.0 (40.3 to 41.5) | 86.7 (82.8 to 92.3) | 77 % |
| why the sky is blue | 41.2 (40.6 to 41.5) | 61.2 (57.8 to 62.5) | 49 % |
| a short story | 40.2 (38.2 to 41.3) | 50.3 (47.9 to 54.3) | 34 % |

Qwen3.8 Flash Next:

| Answer | Decode, no MTP | Decode, MTP 4 | MTP accepted |
|---|---|---|---|
| a C++ header | 28.6 (28.5 to 29.0) | 76.3 (73.4 to 78.7) | 95 % |
| a list of numbers | 28.7 (28.5 to 28.9) | 78.1 (74.8 to 78.7) | 100 % |
| why the sky is blue | 28.6 (28.0 to 29.0) | 50.4 (48.4 to 51.1) | 64 % |
| a short story | 28.5 (26.8 to 28.9) | 43.6 (33.7 to 44.6) | 57 % |

### Do drafts change the words?

The same questions, asked with and without drafts:

| Answers alike, word for word | NemoChonk Nano | Qwen3.8 Flash Next |
|---|---|---|
| The first of a conversation | 40 of 40 | 40 of 40 |
| The next one, when the conversation was kept in memory | 20 of 20 | 12 of 20 |

On Qwen3.8, the 8 others part on one word ("failure mode", "failure point"), then go on in their own way. Drafts are not the only cause: with none, a conversation kept in memory and the same one read again from the start gave the same next answer 8 times out of 10 in the default mode, and 19 times out of 20 with `--mode exact`, drafts or not. Rounding is the likely reason; it is not proved.

### The engine alone, against the general version

NemoChonk Nano. Tokens per second, median (minimum to maximum) of 5 passes, 100 tokens written, 28 December 2026. The [general version](https://github.com/UnusMundusWave/Halo/tree/vulkan-generic) was measured the same day, 3 passes. Nothing else ran on the GPU. Timed inside the engine (`halo-mistral parity`), on random tokens, with nothing in the cache: these figures are higher than those of a real text asked through the server. The prompt is read with `--ub 4096`.

| Measure | Halo | General version |
|---|---|---|
| Reading 512 tokens | 1,563 (1,519 to 1,589) | 1,527 (1,469 to 1,560) |
| Reading 4,096 tokens | 2,155 (2,131 to 2,159) | 2,110 (2,096 to 2,113) |
| Writing, short prompt, no draft | 41.2 (40.7 to 41.6) | 40.6 (39.9 to 40.7) |
| Writing, short prompt, 1 draft | 58.3 (58.2 to 58.8) | 59.1 (57.6 to 59.4) |
| Writing, short prompt, 2 drafts | 60.2 (59.6 to 60.7) | 63.5 (62.8 to 64.6) |
| Writing, short prompt, up to 3 drafts | 62.1 (61.2 to 62.9) | 60.6 (59.5 to 61.2) |
| Writing after 4,096 tokens, no draft | 39.3 (39.0 to 39.4) | 39.0 (38.8 to 39.0) |
| Writing after 4,096 tokens, 2 drafts | 60.0 (59.5 to 60.7) | 57.4 (57.2 to 57.5) |
| Writing after 4,096 tokens, up to 3 drafts | 76.5 (75.6 to 77.4) | 73.5 (73.4 to 75.1) |

What drafts bring depends on the text: the more predictable it is, the more guesses are accepted. On the short prompt, the two versions do not write quite the same answer, so their speeds with drafts are not those of the same words. The long prompt is made of 4,096 random tokens, so what follows it is not ordinary text: its speeds with drafts do not predict those of a conversation. The short prompt asks why the sky is blue.

## Against llama.cpp

`tools/compare_llama.py`. Same model file (MXFP4), same machine, nothing else on the GPU. llama.cpp was measured on 25 December 2026, with the official build of that day, b13710, in its two versions: Vulkan and ROCm 10.0. Halo was measured on 28 December. "The best" is the better of the two. Tokens per second.

| Measure | llama.cpp, Vulkan | llama.cpp, ROCm | Halo | Halo against the best |
|---|---|---|---|---|
| Reading 512 tokens | 413 | 807 | 1,563 | 1.9× |
| Reading 4,096 tokens | 599 | 934 | 2,155 | 2.3× |
| Writing, short prompt, no draft | 21.2 | 19.7 | 41.2 | 1.9× |
| Writing, short prompt, best number of drafts | 26.6 (1 draft) | 25.4 (2 drafts) | 62.1 (up to 3 drafts) | 2.3× |
| Writing after 4,096 tokens, best number of drafts | 30.6 (2 drafts) | 26.9 (2 drafts) | 76.5 (up to 3 drafts) | 2.5× |

- Reading, and writing with no draft: `llama-bench`, `-ngl 99 -fa on`, mean of 3 passes, batches of 4,096 tokens (and 2,048 for ROCm). Drafts: `llama-server`, `--spec-type draft-mtp`, 1 and 2 drafts, median of 3 passes, 100 tokens.
- Halo: `halo-mistral parity`, median of 5 passes, 100 tokens, batches of 4,096 tokens.
- Nothing came from a cache, on either side. The short prompt has 39 tokens.
- Drafts accepted on the short prompt: with 1 draft, 71 % for llama.cpp on Vulkan, 70 % on ROCm, 68 % for Halo; with 2 drafts, 50 %, 59 % and 50 %; with up to 3 drafts, 56 % for Halo. Those of Halo were counted on 30 December, on the same prompt.
- Same prompts for the lines with drafts. For reading, each engine reads its own random tokens. Given exactly the 4,096 tokens that Halo reads, `llama-server` reaches about 520 on Vulkan and 870 on ROCm, less than `llama-bench`: the table keeps the higher figure.
- With no draft, llama.cpp is measured on 100 tokens that follow nothing, Halo on 100 tokens that follow the short prompt.
- Three drafts were not tried on this build of llama.cpp. llama.cpp moves fast, and these ratios will age.
- llama.cpp runs hundreds of models on many machines. Halo runs four, and this version was written for one chip.

## Against Gufo

`tools/compare_llama.py`, same machine, nothing else on the GPU: Gufo on 25 December 2026, Halo on the 28th. [Gufo](https://github.com/gufo-org/gufo) 0.44.0 does not open the file used above, so both engines read another build of the same model: `NemoChonk-Nano-95B-A7B-Uncensored-Gufo-Q8_0-MXFP4.gguf`, with its draft layer in a file of its own. Tokens per second, median (minimum to maximum).

| Measure | Halo | Gufo | Halo against Gufo |
|---|---|---|---|
| Reading 512 tokens | 1,564 (1,562 to 1,608) | 1,792 (1,791 to 1,793) | -13 % |
| Reading 4,096 tokens | 2,156 (2,143 to 2,169) | 2,208 (2,207 to 2,209) | -2 % |
| Writing, no draft: why the sky is blue | 40.7 (40.4 to 41.6) | 39.3 (39.2 to 39.6) | +4 % |
| Writing, no draft: a numbered list | 40.5 (40.5 to 40.6) | 39.3 (39.3 to 39.5) | +3 % |
| Writing, no draft: a plain sentence | 41.1 (40.9 to 41.6) | 39.8 (39.8 to 39.9) | +3 % |
| Writing, no draft: a C++ header | 40.4 (39.4 to 41.2) | 39.4 (39.3 to 39.4) | +3 % |
| Writing, with drafts: why the sky is blue | 59.2 (59.0 to 59.4) | 52.8 (52.5 to 54.6) | +12 % |
| Writing, with drafts: a numbered list | 65.4 (65.4 to 65.8) | 77.1 (77.0 to 80.3) | -15 % |
| Writing, with drafts: a plain sentence | 61.9 (61.7 to 62.1) | 55.0 (54.8 to 55.3) | +13 % |
| Writing, with drafts: a C++ header | 82.0 (80.9 to 82.8) | 85.1 (85.0 to 85.7) | -4 % |

- Same prompts for the lines about writing, 100 tokens, 3 passes. Each engine is timed by its own clock. The plain sentence and the C++ header have one token less for Gufo, which does not add the mark that starts a text.
- Reading: each engine reads its own random tokens. Gufo: `gufo bench`, two runs, each one a mean of 3 passes.
- Drafts: 2 for Halo; Gufo with `--speculative mtp` and its own settings. The share of drafts accepted was not recorded.
- On other questions, both were measured on 28 December through their servers, with answers of up to 300 tokens and thinking set to low. With drafts, Gufo 0.44.0 writes 3 to 5 % faster over the four texts together (68.6 against 65.3 and 66.3); without drafts, Halo writes 6 % faster (41.3 against 38.9).
- Gufo 0.45.0 was not compared. On this machine it runs into two bugs, already fixed in its main branch ([2510](https://github.com/gufo-org/gufo/issues/2510), [2528](https://github.com/gufo-org/gufo/issues/2528)): the version that follows may well be faster than the one of this table.
- `gufo bench` shows 170 to 177 tokens per second with drafts, on a text of its own that was not compared.

## Against Strata

Qwen3.8 Flash Next, against [Strata](https://github.com/Niko1221/Strata) 0.1.94, 28 December 2026, same machine, nothing else on the GPU. Both read the same files: the [smaller version](MODELS.md#files) of the model, and the same draft layer. The general version was measured between two series of this one. Strata was not measured again: its figures are those of 27 December. The general version gave higher figures than the day before, so a gap of a few percent with Strata says nothing. Tokens per second, median (minimum to maximum); 5 passes for Halo, 3 for the two others.

| | Halo | General version | Strata, the day before |
|---|---|---|---|
| Reading 622 to 695 tokens | 1,057 (872 to 1,073) | 981 (833 to 1,000) | 691 (627 to 701) |
| Reading 5,910 to 6,003 tokens | 1,239 (1,189 to 1,248) | 1,087 (1,054 to 1,100) | 1,456 (1,382 to 1,476) |
| Writing: why the sky is blue | 49.1 (47.7 to 49.8) | 46.8 (45.8 to 47.0) | 48.3 (47.3 to 49.3) |
| Writing: a list of numbers | 76.3 (76.0 to 77.7) | 72.0 (70.0 to 73.7) | 62.1 (61.3 to 62.8) |
| Writing: a C++ header | 75.4 (75.2 to 76.6) | 70.5 (69.4 to 71.3) | 77.7 (75.5 to 80.0) |
| Writing: a short story | 40.9 (40.3 to 41.6) | 36.4 (36.2 to 37.5) | 39.9 (39.8 to 42.3) |

Of the 20 answers written with the same question by both versions, 19 are the same word for word; one story takes another word halfway.

- Same questions for both, sent to their server by the same program: temperature 0, no thinking, 200 tokens at most. That program times both: reading, from the request to the first token; writing, from the first token to the last.
- Nothing came from a cache: each prompt starts with a line of its own. The four texts are written after about 40 tokens. The share of drafts accepted was not recorded that day; for Halo, it is given above for the same four questions.
- Halo: context of 16,384 tokens, up to 4 drafts, default mode. Strata: the settings of its launcher, with a context of 262,144 tokens, room for 4 requests at a time, and up to 4 drafts.
- In its default mode, Halo rounds more when it reads a prompt: [what it changes](MODELS.md#what-is-proved).

## Several agents at once

30 December 2026, same machine, nothing else on the GPU. Each agent sends three requests in a row: a file of about 12,000 tokens with a question, then two more questions. The requests are the same for both engines, character for character, and go through their servers with 4 seats. The engines take turns (A, B, B, A) and are loaded again each time: two passes, mean, with the gap between the two passes. Tokens written per second, all agents together, the time spent reading included.

| Agents | NemoChonk Nano: Halo | Gufo 0.44.0 | Qwen3.8 Flash Next: Halo | Strata 0.1.94 |
|---|---|---|---|---|
| 1 | 42.7 (3 %) | 40.4 (3 %) | 29.9 (16 %) | 33.6 (10 %) |
| 2 | 59.6 (0 %) | 47.6 (1 %) | not measured | not measured |
| 4 | 78.8 (2 %) | 58.8 (0 %) | 48.0 (1 %) | 48.1 (3 %) |

- The first request of an agent finds an empty cache; the two others reuse what the conversation already holds. The share of drafts accepted was not recorded.
- On NemoChonk Nano, Halo is 6 % ahead of Gufo with one agent, 25 % with two and 34 % with four. On Qwen3.8 Flash Next, there is no clear gap with Strata.
- NemoChonk Nano is the build of the comparison with Gufo above, Qwen3.8 the smaller file. Every answer has 500 tokens, reasoning included; temperature 0.7.
- On the first request of 4 agents, Qwen3.8 gives its first word after 24 s with Halo and 18 s with Strata, which reads long texts faster. On the next ones, after 0.7 s and 1.0 s.
- These speeds do not say whether an answer is good.

Computed together, are the words the same as alone? Four conversations written together with drafts, each compared with itself alone:

| Model | Words alike |
|---|---|
| NemoChonk Nano | 316 of 316 |
| Qwen3.8 Flash Next | 312 of 313 |

The other word is a near tie: its two candidates have 47.5 % and 45.7 %.

## Tasks solved

Speed does not say whether an answer is right. 71 exercises, 30 and 31 December 2026, one attempt each.

| | |
|---|---|
| Engine | Halo `464849a`, `serve --seats 4 --ctx 32768`, 4 requests at a time |
| Nano | NemoChonk-Nano-95B-A7B-Uncensored-Gufo, Q8_0-MXFP4; `--mtp 3` |
| Qwen3.8 | Qwen3.8-Flash-Next-GSQ-RCO-abliterated, IQ3_S, draft layer mtp-q2_0; `--mtp 4` |
| Request | effort low, 8,000 tokens of thinking at most, temperature 0.3, min_p 0.05, top_p 1 |
| Judge | a program: the code is run, the facts and quotes are compared with the text; no model judges |

| Task | Nano: solved | Seconds per solved task | Qwen3.8: solved | Seconds per solved task |
|---|---|---|---|---|
| Write a Python function | 24 of 27 | 178 | 22 of 27 | 314 |
| Change a small project with tools | 11 of 12 | 139 | 12 of 12 | 360 |
| Find facts in a text, with quotes | 11 of 12 | 54 | 12 of 12 | 137 |
| Answer a question on a text | 15 of 16 | 12 | 16 of 16 | 28 |
| Write a summary with sources | 4 of 4 | 169 | 3 of 4 | 277 |
| All | 65 of 71 | 111 | 65 of 71 | 218 |

- Seconds per solved task: time of all the attempts, failed ones included, divided by the tasks solved. Each request shares the GPU with three others.
- The exercises were written for this test, 27 of them to be hard. They are short, and are not in the repository.
- These settings were chosen among five, on these same exercises: on others, expect a little less. With one attempt each, a gap of a few tasks means nothing.
- No other engine was tried on them.

## Cost of the probes

NemoChonk Nano, 2 drafts, 48 tokens, each level in turn with no probe, median of 5 passes (`halo-mistral probes --n 48 --passes 5`). The tokens are the same at every level.

| Level | Cost per token |
|---|---|
| `words`: ten words after each of the 40 blocks | 3.68 ms, 18.6 % |
| `choices`: ten words to follow each token | 2.15 ms, 10.9 % |
| `units`: the most active units of a block | 0.13 ms, 0.7 % |
| `timings` | 0.05 ms, 0.2 % |
| `routes`, `norms`, `state`, `latent`, `attention`, `path` | 0.01 ms or less, within the noise |

Without a probe, a token takes 19.7 ms on this text (50.8 tokens per second). `words` and `choices` were not measured together.

On Qwen3.8 Flash Next, with up to 4 drafts, median of 3 passes on 29 December 2026: `words` costs 11.8 ms per token, 51 %, `choices` 1.6 ms, 7 %, and each of the others 0.6 ms or less, 3 % at most. The same comparison with no probe on either side already gives 0.8 %. The tokens are the same at every level.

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

- One machine. Nothing was checked elsewhere.
- `indexer` and `streams` have no measured cost.
- The block used for the analogies is chosen on the same 50 analogies: the score is a little flattering.
- Steering was judged on two questions, by eye. It is an observation, not a measure.
