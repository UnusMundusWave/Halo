// Author: UnusMundusWave
//
// The application on simulated data, with the hooks of the page tests.
#include "App.hpp"
#include <exception>
#include <cstdio>
int main() { try { return app::run({.uiPort = 0, .window = true, .demo = true, .pace = 0.6}); } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 2; } }
