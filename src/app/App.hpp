// Author: UnusMundusWave
//
// The interface behind a plain header: WebFront is built without modules, the engine with them.
#pragma once
#include <cstddef>
#include <string>

namespace app {
struct Options { std::string model; bool exact = false; std::size_t ctx = 32768, ub = 2048, layers = ~std::size_t{0}, drafts = 2; unsigned short port = 8090, uiPort = 0; bool window = true, demo = false; double pace = 1; std::string root; };
/// Opens the interface and returns when it is closed. `demo`: made-up data, without a model or a GPU; `pace`: its speed; `root`: pages read from this folder.
int run(const Options& o);
}
