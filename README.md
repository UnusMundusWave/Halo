# Halo

[![CI](https://github.com/UnusMundusWave/Halo/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/UnusMundusWave/Halo/actions/workflows/ci.yml)

> **Halo is developed for Strix Halo (Radeon 8060S), on Windows.** The large models do not start on another GPU. The [general version](https://github.com/UnusMundusWave/Halo/tree/vulkan-generic), for other AMD GPUs and for the work on Linux, is on the branch `vulkan-generic`: it is maintained through pull requests.

**Watch a 95-billion-parameter language model think, live, on one integrated GPU.**

**The aim of Halo is to make the latent space of a language model visible.** That takes an engine that can be read from the inside, at any block and for any word, without changing the answer. So the engine was written from scratch, in C++23 and Vulkan compute, to carry probes. [WebFront](https://github.com/BareNative/WebFront) brings what they read to a page, live.

The engine turned out to be very fast: on the machine it was written for, it reads and writes about twice as fast as llama.cpp ([speed](#speed)). Speeds from other machines are welcome: [issue #4](https://github.com/UnusMundusWave/Halo/issues/4).

Halo runs [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), the open-weight mixture-of-experts model by Mistral AI and NVIDIA, on the integrated GPU of an AMD Strix Halo chip. While the model answers, nineteen live views show what it computes: which experts wake up, which words compete, how the meaning moves through the layers.

Halo also computes GPT-2, Qwen3.8 Flash Next and Muse Glimmer 1.5, with a probe after every write in the state: [how a model enters](docs/MODELS.md).

Every point, line and colour comes from values the model computed, for that answer or for the lists of words and texts it reads once.

The text and the picture tell the same story. In every view, each word of the answer, and each word of the live ribbon under it, takes the colour of what the view measured for it. A thread joins the word to its place in the picture, and both appear at the same moment.

## Qwen3.8 Flash Next, from the inside

The pictures below come from one recording of the real model, with this version. It is the abliterated IQ3_S build, whose files are listed in [docs/MODELS.md](docs/MODELS.md).

| | |
|---|---|
| ![Well](docs/images/qwen-well.webp) **Well.** "In what year was the fictional astrophysicist Henri Delacroix-Vaneau born?" It answered 1982. For the third digit, the 8 fell in at 31 %, with 7 and 6 close behind. | ![Race](docs/images/qwen-race.webp) **Race.** "The capital of the US state containing Dallas is": the words race through the 48 blocks, and Austin finishes at 99 %. |
| ![Strands](docs/images/qwen-strands.webp) **Strands.** It looks for a rhyme to "He saw a carrot and had to grab it". Each line is a word of the answer: how far it is ahead of its best rival, block after block. | ![Districts](docs/images/qwen-districts.webp) **Districts.** 24,576 experts, drawn towards the kind of text that uses them most. It writes a poem, in pink, then Python, in blue. |
| ![Accordion](docs/images/qwen-accordion.webp) **Accordion.** One page per block, 512 experts on each. The path goes through those that work on the current word. | ![Drafts](docs/images/qwen-drafts.webp) **Drafts.** On code, the first guesses are often right: here, four words out of four in one go. |

As films: [Well](docs/videos/qwen-well.mp4) · [Race](docs/videos/qwen-race.mp4) · [Strands](docs/videos/qwen-strands.mp4) · [Districts](docs/videos/qwen-districts.mp4) · [Accordion](docs/videos/qwen-accordion.mp4) · [Drafts](docs/videos/qwen-drafts.mp4).

## NemoChonk Nano, from the inside

![Galaxy](docs/images/galaxy.webp)

**Galaxy.** 4,864 words, where the model puts them halfway through its 40 blocks. Each day of the week, and each pair of country and capital, has the same colour in the answer and in the picture.

| | |
|---|---|
| ![Crossroads](docs/images/crossroads.webp) **Crossroads.** The answer is a road. It climbs where the model hesitated, and the words turn from blue to orange. Click a side road: the model goes on from there, and the other text is written in pink over the first. | ![Race](docs/images/race.webp) **Race.** Candidate words race through the 40 blocks. The winner flies to its place in the text. |
| ![Districts](docs/images/districts.webp) **Districts.** 14,336 experts, drawn towards the kind of text that uses them most. Code turns the words blue, a poem pink, a recipe orange. | ![Comet](docs/images/comet.webp) **Comet.** One token crosses the model, pushed by every half-block. A word has the colour of what pushed it harder than usual. |
| ![Duel](docs/images/duel.webp) **Duel.** Two words want to be next. Each beam is a half-block pushing for one or the other. A pink word won easily, a grey one nearly lost. | ![Drafts](docs/images/drafts.webp) **Drafts.** The model guesses the next words, then checks them all at once. Blue words were computed, green ones guessed, red ones refused. |

Films, on the real model: [Galaxy](docs/videos/galaxy.mp4) · [Comet](docs/videos/comet.mp4) · [Compass](docs/videos/compass.mp4) · [Steering](docs/videos/steering.mp4) · [Tapestry](docs/videos/tapestry.mp4) · [Latent space](docs/videos/latent-space.mp4) · [Crossroads](docs/videos/crossroads.mp4) · [Race](docs/videos/race.mp4) · [Duel](docs/videos/duel.mp4) · [Well](docs/videos/well.mp4) · [Routes](docs/videos/routes.mp4) · [Districts](docs/videos/districts.mp4) · [Drafts](docs/videos/drafts.mp4) · [Engine](docs/videos/engine.mp4) · [Norms](docs/videos/norms.mp4) · [Activations](docs/videos/activations.mp4). After a clone, `docs/videos/index.html` shows them all on one page.

## Try it without the model

The interface runs on simulated data, without the model and without a GPU. The page says so in yellow.

    halo-mistral ui --demo 1

`--demo gpt2` and `--demo qwen4exp` take the shape of the two other models.

## Run the model

You need:

- Windows 11, and a Strix Halo chip (Radeon 8060S). Tested on one machine only, with 128 GB, 96 GB of it given to the GPU.
- The model file `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (about 60 GB): [link and checksum](docs/MODELS.md#files), with those of the other models. The model has its own licence: read it on its page.

Then:

    halo-mistral ui --model path\to\NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf

The window opens. An API that speaks the OpenAI and Anthropic formats answers on `http://127.0.0.1:8090/v1`: [what it accepts](docs/API.md). To avoid typing the path, set `HALO_MODEL`, or write the path in a file named `model.txt` in the current folder.

| Command | What it does |
|---|---|
| `halo-mistral ui` | the window and the API |
| `halo-mistral serve --port 8090` | the API alone |
| `halo-mistral gen --text "Hello"` | an answer in the terminal |
| `halo-mistral bench --prompt 512 --n 128` | speeds |
| `halo-mistral truth` | do the probes agree with the engine? |
| `halo-mistral plan` | what each block writes, and where the probes read |
| `halo-mistral match --ref file` | does Halo compute the model as its published code does? |
| `halo-mistral galaxy`, `districts`, `meaning` | the figures behind the views |
| `halo-mistral lab` | two experiments: mix two memories, silence experts |

## Build

Visual Studio 2022 (MSVC 14.44), CMake 3.31 or later, Ninja and the Vulkan SDK.

    build.bat
    ctest --test-dir build\win

The program is `build\win\halo-mistral.exe`. The interface uses [WebFront](https://github.com/BareNative/WebFront), which is downloaded during the build. The tests need neither the model nor a GPU.

The engine core and its tests also build on Linux with Clang and `HALO_UI=OFF` (no interface yet): see [docs/BUILD_LINUX.md](docs/BUILD_LINUX.md). `main` is only checked on Windows; the work on Linux takes place on [`vulkan-generic`](https://github.com/UnusMundusWave/Halo/tree/vulkan-generic).

## The views

**The meaning of the words**

- **Galaxy**: the real states of about 5,000 words after one block. Themes gather, the days of the week form a loop, and the shift from *France* to *Paris* also leads from *Japan* to *Tokyo*. During an answer, a white trail shows where the model is.
- **Comet**: the path of one token through the 80 half-blocks.
- **Compass**: the state read along four axes, each one with its measured reliability.
- **Steering**: push the state towards a style, ask again, and compare.
- **Tapestry**: the words each attention head reads again, and what they bring.
- **Latent space**: the cloud of the last tokens.

**The choice of the words**

- **Crossroads**: where the model hesitated, and what it would have written with another word.
- **Race** and **Well**: the ten likeliest words after each block.
- **Strands**: each word of the answer as a line that crosses zero where the word takes the lead for good.
- **Two roads**: the model writes twice from the same place, after two different words. Do the two texts part inside it, more than by chance?
- **Duel**: the two best words, and which half-blocks pushed for one or the other.

**The machine at work**

- **Routes**: the ten experts chosen out of 512 in each of the 28 layers.
- **Districts**: do experts specialise by kind of text? The view measures it, and checks it on other texts.
- **Accordion**: the blocks as pages, and on each page the neurons or the experts lit by the word.
- **Drafts**: speculative decoding, guess by guess.
- **Engine**, **Norms**, **Activations**: time of each stage, size of each addition, most active units.

What each view measures, and what it does not say: [docs/PROBES.md](docs/PROBES.md).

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

| Model | Context | TTFT | Decode, no MTP | Decode, MTP | MTP accepted |
|---|---|---|---|---|---|
| Nano | 474 | 0.4 s | 40.2 | 62.1 | 50 % |
| Nano | 3,922 | 2.0 s | 39.6 | 62.1 | 49 % |
| Nano | 15,980 | 8.4 s | 39.6 | 52.2 | 42 % |
| Nano | 63,973 | 41.2 s | 38.4 | 47.3 | 42 % |
| Qwen3.8 | 411 | 0.4 s | 28.4 | 43.0 | 62 % |
| Qwen3.8 | 3,852 | 3.0 s | 28.0 | 42.7 | 63 % |
| Qwen3.8 | 15,940 | 13.0 s | 27.7 | 45.5 | 68 % |
| Qwen3.8 | 63,871 | 56.0 s | 25.8 | 41.5 | 65 % |

Context: tokens really in the prompt. Decode: tokens per second, prefill excluded. Next question of the same conversation, cache warm: TTFT 0.2 to 0.3 s for Nano, 0.1 s for Qwen3.8, at every length. IQ3_S rounds a lot: its loss of quality against the larger file was not measured. [Prefill, totals, minimums, maximums and method](docs/RESULTS.md#method).

### Against other engines

Same machine, same file for both engines. Tokens per second. Prefill: cache empty. Agents: each reads about 12,000 tokens, then asks two more questions that reuse them.

| Model file | Test | Halo | Other engine |
|---|---|---|---|
| Nano Preview MXFP4 | | | **llama.cpp b13710**, the better of Vulkan and ROCm |
| | Prefill, 4,096 tokens | 2,155 | 934 |
| | Decode, no MTP | 41.2 | 21.2 |
| | Decode, MTP 1 / 2 | 58.3 / 60.2 | 26.6 / 25.4 |
| Nano Uncensored Q8_0-MXFP4 | | | **[Gufo](https://github.com/gufo-org/gufo) 0.44.0** |
| | Prefill, 512 / 4,096 tokens | 1,564 / 2,156 | 1,792 / 2,208 |
| | Decode, no MTP: sky / list / sentence / code | 40.7 / 40.5 / 41.1 / 40.4 | 39.3 / 39.3 / 39.8 / 39.4 |
| | Decode, MTP (Halo 2, Gufo its own setting): sky / list / sentence / code | 59.2 / 65.4 / 61.9 / 82.0 | 52.8 / 77.1 / 55.0 / 85.1 |
| | 1 / 2 / 4 agents, prefill included | 42.7 / 59.6 / 78.8 | 40.4 / 47.6 / 58.8 |
| Qwen3.8 IQ3_S | | | **[Strata](https://github.com/Niko1221/Strata) 0.1.94** |
| | Prefill, about 650 / 6,000 tokens | 1,057 / 1,239 | 691 / 1,456 |
| | Decode, MTP 4: sky / list / code / story | 49.1 / 76.3 / 75.4 / 40.9 | 48.3 / 62.1 / 77.7 / 39.9 |
| | 1 / 4 agents, prefill included | 29.9 / 48.0 | 33.6 / 48.1 |

Measured from 25 to 30 December 2026; for the agents, both engines on the same day. A gap of a few percent means nothing. MTP accepted: recorded for llama.cpp, not for Gufo nor Strata. [Settings, dates and gaps between passes](docs/RESULTS.md#against-llamacpp).

### Tasks solved

71 exercises: Python functions, small projects changed with tools, facts to find with quotes, questions, summaries. Judged by a program. 4 requests at a time, effort low, 8,000 tokens of thinking at most, temperature 0.3.

| Model file | Solved | Seconds per solved task |
|---|---|---|
| Nano Uncensored Q8_0-MXFP4 | 65 of 71 | 111 |
| Qwen3.8 IQ3_S | 65 of 71 | 218 |

One attempt each, settings chosen on these same exercises. [By task, and limits](docs/RESULTS.md#tasks-solved).

### Cost of the probes

On NemoChonk Nano, the probes cost less than 1 % each, except two: reading the likeliest words after all the 40 blocks costs 19 %, and the likeliest next words of every token 11 %. On Qwen3.8 Flash Next, these two cost 51 % and 7 %, and each of the others 3 % at most. They only run when a view that needs them is open.

## Is it right?

Halo is the port of a Rust engine by the same author. Its best token is that of the exact calculation, done on the processor, at 98 % of the 310 positions checked: [docs/RESULTS.md](docs/RESULTS.md#correctness). Every probe is checked against the engine, and the tokens are the same with the probes on or off.

## Contributing

Issues and pull requests are welcome: [CONTRIBUTING.md](CONTRIBUTING.md).

## Limits

- Four architectures, one machine, Windows only. Some views only exist for NemoChonk Nano.
- It writes text only. Qwen3.8, Nano and Muse Glimmer also read images, through the API.
- Projections lose most of the information. Each view says how much it keeps.
- The lists of words and texts behind the axes, the styles and the kinds of text are short, and were written for this project.

## Privacy

Everything stays on the machine. Hidden states can be turned back into text: they stay in memory, and nothing is written to disk unless you ask for it.

## Thanks

To [@ambroise-leclerc](https://github.com/ambroise-leclerc) and the contributors of [WebFront](https://github.com/BareNative/WebFront). It opens the window, carries the measurements from the C++ engine to the page, and runs the tests of the page.

To the contributors of [Gufo](https://github.com/gufo-org/gufo) (MIT licence): their open code was a help and a point of comparison, and several parts of Halo are adapted from it ([NOTICE](NOTICE)).

## Licence

[Apache-2.0](LICENSE) or [CeCILL-B](LICENSE-CECILL-B), at your option: the same choice as [WebFront](https://github.com/BareNative/WebFront), which draws the window. Third-party components: [NOTICE](NOTICE). The model is not included and has its own licence.

This project is not affiliated with Mistral AI, NVIDIA or AMD.
