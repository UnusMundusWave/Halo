// Author: UnusMundusWave
//
// The interface behind a plain header: WebFront is built without modules, the engine with them.
#pragma once
#include <cstddef>
#include <optional>
#include <string>

namespace app {
struct Options { std::string model; bool exact = false; std::size_t ctx = 32768, ub = 2048, layers = ~std::size_t{0}, drafts = 2; std::string draft, eyes; std::size_t squares = 0; unsigned short port = 8090, uiPort = 0; bool window = true, demo = false; double pace = 1; std::string shape, root;
    float temp = 0.7f, topP = 0.95f, minP = 0; std::size_t topK = 0; std::optional<unsigned long long> seed; bool think = true; }; // the last line: what a request to the API gets when it does not say
/// Opens the interface and returns when it is closed. `demo`: made-up data, without a model or a GPU; `pace`: its speed; `shape`: the architecture it copies (see shapeOf); `root`: pages read from this folder.
int run(const Options& o);
}
