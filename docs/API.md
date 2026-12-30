# The API

`halo-mistral serve` and the window answer on `http://127.0.0.1:8090`, to programs of this machine only. One generation runs at a time and the others wait their turn, unless `serve` is started with `--seats n`: up to 8 conversations then keep a place each, and NemoChonk Nano and Qwen3.8 compute up to 4 of them together. Muse Glimmer takes them in turn. More places take more memory on the card.

| Path | What it does |
|---|---|
| `POST /v1/chat/completions` | a conversation, in the OpenAI format |
| `POST /v1/messages` | a conversation, in the Anthropic format |
| `POST /v1/messages/count_tokens` | how many tokens this conversation would read |
| `GET /v1/models` | the model and its context |
| `GET /props` | the state of the server |
| `GET /health` | `ok`, or `loading` (code 503) while the model is read, or `error` |

Any model name is accepted. Fields that are not listed here are ignored.

## What a request can say

| | OpenAI | Anthropic | Default |
|---|---|---|---|
| No reasoning | `reasoning_effort`: `none` or `off`; `reasoning_budget`: 0 | `thinking.type`: `disabled` | `--think` |
| Level of reasoning | `reasoning_effort` | `output_config.effort` | `high` |
| Tokens of reasoning, at most | `reasoning_budget` (below 0: no limit) | `thinking.budget_tokens` | no limit |
| Texts that stop the answer | `stop`: a text or a list | `stop_sequences` | none |
| Length of the answer | `max_completion_tokens` or `max_tokens` | `max_tokens`, required | up to the end of the context |
| Temperature | `temperature` | `temperature` | `--temp`, 0.7 |
| Best tokens kept | `top_k` (0: no limit) | `top_k` | `--top-k`, 0 |
| Share of probability kept | `top_p` | `top_p` | `--top-p`, 0.95 |
| Least probability, relative to the best token | `min_p` | `min_p` | `--min-p`, 0 |
| Same draw each time | `seed` | `seed` | `--seed`, or a new one each time |
| Penalties | `repeat_penalty` (1: none), `presence_penalty`, `frequency_penalty` (0: none) | the same names | none |

- **Length.** A prompt that does not fit is refused with the code 400: `prompt is too long: N tokens > M maximum`.
- **Levels.** NemoChonk Nano knows three: `low`, `high` and `max`. `minimal` becomes `low`, `medium` becomes `high` and `xhigh` becomes `max`. Another word is refused. Qwen3.8 gets `xhigh` in place of `max`. Muse Glimmer knows `low`, `medium`, `high` and `xhigh`, and gets `xhigh` in place of `max`. GPT-2 has no reasoning.
- **Budget.** When it is spent, the end of the reasoning is imposed and the model answers with what it has. The budget is part of the length of the answer.
- **Stop texts.** They are looked for in the answer, not in the reasoning nor in the arguments of a tool. The text found is not sent. The Anthropic format gives it back in `stop_sequence`, with `stop_reason` at `stop_sequence`.
- **Penalties.** They look at what the answer has said, reasoning included, and not at the prompt: `repeat_penalty` at the last 64 tokens, the two others at all of them.
- **Reasoning.** The OpenAI format gives it in `reasoning_content`. The Anthropic format gives it in `thinking` blocks, with an empty `signature`, when the request has `thinking.type` at `enabled` or `adaptive`. Otherwise it is not sent, but it still counts in `max_tokens`.
- **Tools.** The arguments of a call come in one piece, at the end of the stream. `tool_choice` is only read in the Anthropic format, and only `none` has an effect.
- **Images.** Qwen3.8, Nano and Muse Glimmer read PNG and JPEG images when the server is started with `--mmproj images.gguf`, the file of its image part. They come in the request itself, in base64: `image_url` with a `data:` address in the OpenAI format, `image` blocks in the Anthropic one, results of tools included. An address on the network is refused. With Qwen3.8 an image takes a token per square of 32 by 32 pixels, 2,048 at most; with Nano, one per square of 28 by 28 and one per row, for 1,540 pixels at most along its longest side; with Muse Glimmer, one per square of 28 by 28. A larger image is made smaller, and `--image-tokens` sets another limit. What cannot be read, or an image sent to a server that does not read them, is refused with the code 400 in the OpenAI format; in the Anthropic format a note takes its place, so that the conversation can go on.
- **While the model loads**, the API of the window answers with the code 503; `serve` opens its port once the model is loaded.
- **A client that leaves** stops its answer, streamed or not.

## The state of the server

`GET /props` gives:

- `state`: `loading`, `idle`, `busy` or `error`; `waiting`: requests that wait their turn;
- `model`, `context` and `defaults`; `images`: whether the model reads them;
- `request`: the generation under way, or `null`: `prompt_tokens`, `generated_tokens`, `seconds`;
- `last`: the last generation, with `cached_tokens` and the speeds `prompt_per_second` and `generated_per_second`;
- `total`: `requests`, `failures`, `prompt_tokens`, `cached_tokens` and `generated_tokens` since the start.

`request`, `last` and `total` count the requests to the API, not the questions asked in the window.
