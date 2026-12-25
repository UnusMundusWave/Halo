# Decisions

"Original" is the Rust engine this project was ported from. It is not published.

| # | Decision | Why | Difference from the original |
|---|---|---|---|
| 1 | C++23 modules for the engine, headers for the interface | MSVC 14.44 handles them; WebFront is compiled without | none on the computation |
| 2 | The port is proved by three equalities: bytes of the weights, trace of the GPU commands, digests of the states | Same kernels, same commands and same bytes give the same bits, without loading the full model at each try | none |
| 3 | Static C runtime (`/MT`), no FMA contraction | The same mathematical functions as the original | none |
| 4 | A small Jinja interpreter, written here | The chat template uses a small part of Jinja; no dependency | same output on 18 conversations; a richer template may be refused |
| 5 | An HTTP server written here, one thread per connection | `/health` and `/v1/models` answer during a generation | the original answers one request at a time |
| 6 | The engine has its own thread; the server and the interface hand it generations | A slow page never holds the computation back | new |
| 7 | The logit lens goes through the whole INT8 head, 40 blocks in one product | The weights of the head are read once instead of forty times | measured: 3.7 ms per token, 19 %; it only runs when an open view needs it |
| 8 | The study of meaning makes the model read each word after "The word:" | More analogies hold than for a word read alone; many words are cut into pieces, and the model expects a sentence | new |
| 9 | Steering adds a vector after a block, in a kernel of its own (`steer.comp`) | At zero, no command is recorded: the equality with the original holds | new |
| 10 | A strength of 1 is four tenths of the size of the state at block 18, for every style; the vectors come from pairs of texts | Tries on the full model: vectors taken from instructions were too weak, and block 22 acts less than block 18 | new |
| 11 | Steering only touches the page, never the API | A client of the API must not get a distorted answer without knowing it | new |
| 12 | Three locks in `Feed`: messages, data, word vectors | The engine thread only takes the first one, held for a few microseconds | new |
| 13 | The server refuses a request without a message (error 400) | Without a message, the model answers at random | the original answers |
| 14 | `/health` answers 503 while the model is loading | The interface opens the API before the end of the loading; a client believed the engine was ready | the original opens the port once ready |
| 15 | The likeliest next words of each token go through the head with the states of the lens | One product instead of two when both are watched | new |
| 16 | Districts: six kinds of text, two texts of each; the first places the experts, the second checks | A placement that is not checked on other texts proves nothing | new |
| 17 | The galaxy shows three axes taken from the data, and says how much they keep | A picture in three dimensions of 3,072 always loses most of the information; the view must say so | new |
| 18 | One interface for every architecture (`Model`), one place that chooses (`Models.cppm`) | The session, the API and the views must not know which model runs | new |
| 19 | Points are counted by writes, not by blocks | A block writes once, twice or three times depending on the model | new |
| 20 | A model enters when it agrees with the code published with its architecture, on the same weights | A reference written here would repeat the same mistakes | new |
| 21 | At a tie between two experts, the reference follows Halo; every other disagreement is counted | Rounding decides a tie, and one other expert changes all that follows | new |
