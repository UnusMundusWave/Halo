// Author: UnusMundusWave
//
// The window (WebView2) or the local server alone, and the functions that join the page to the application.
#include "Window.hpp"
#include <Files.hpp>
#include <webfront/WebFront.hpp>
#ifdef WEBFRONT_JASMINE_TESTING
#include <webfront/testing/Jasmine.hpp>
#endif
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <memory>
#include <span>
#include <string_view>
#include <thread>

namespace {
struct NoWindow {
    static constexpr webfront::frontend::Action action = webfront::frontend::Action::keepServerRunning;
    static void initialize() {}
    static void open(std::string_view, std::string_view) {}
    static void launch(std::string_view, std::string_view, std::string_view) {}
};
template <typename Frontend> using App = webfront::BasicWF<webfront::NetProvider, webfront::fs::DocumentRootFirstFSWith<halo_ui::Files>, webfront::http::DefaultBuffersPolicy, Frontend>;
std::atomic<bool> interrupted{false};

template <typename A> app::Pages join(A& a, const app::Calls& c) {
    a.cppFunction("halo.status", [c] { return c.status(); });
    a.cppFunction("halo.send", [c](const std::string& request) { return c.send(request); });
    a.cppFunction("halo.stop", [c] { c.stop(); });
    a.cppFunction("halo.look", [c](const std::string& levels) { return c.look(levels); });
    a.cppFunction("halo.drafts", [c](std::uint32_t n) { c.drafts(n); });
    a.cppFunction("halo.freeze", [c](bool on) { c.freeze(on); });
    a.cppFunction("halo.words", [c](const std::vector<std::uint32_t>& ids) { return c.words(ids); });
    a.cppFunction("halo.study", [c] { return c.study(); });
    a.cppFunction("halo.sense", [c] { return c.sense(); });
    a.cppFunction("halo.sky", [c] { return c.sky(); });
    a.cppFunction("halo.places", [c](const std::vector<std::uint32_t>& ids) { return c.places(ids); });
    a.cppFunction("halo.stars", [c](std::uint32_t block) { return c.stars(block); });
    a.cppFunction("halo.domains", [c] { return c.domains(); });
    a.cppFunction("halo.districts", [c] { return c.districts(); });
    a.cppFunction("halo.shares", [c] { return c.shares(); });
    a.cppFunction("halo.branch", [c](std::uint32_t run, std::uint32_t position, std::uint32_t word, std::uint32_t count) { return c.branch(run, position, word, count); });
    a.cppFunction("halo.roads", [c](std::uint32_t run, std::uint32_t position, const std::vector<std::uint32_t>& words, std::uint32_t count) { return c.roads(run, position, words, count); });
    a.cppFunction("halo.parting", [c] { return c.parting(); });
    a.cppFunction("halo.maps", [c] { return c.maps(); });
    a.cppFunction("halo.galaxy", [c] { return c.galaxy(); });
    a.cppFunction("halo.shot", [c](std::uint32_t kind, std::uint32_t index) { return c.shot(kind, index); });
    a.cppFunction("halo.steer", [c](const std::vector<float>& strengths) { return c.steer(strengths); });
    a.cppFunction("halo.record", [c](bool on) { return c.record(on); });
    // Measurements: a page that reads slowly skips messages, sees the gap in their numbers and says so. Text and events are never skipped.
    const auto latest = webfront::BroadcastOptions{.maxPendingWrites = 2}; app::Pages p;
    p.status = [f = a.broadcast("haloPage.onStatus")](const std::string& s) { f(s); };
    p.event = [f = a.broadcast("haloPage.onEvent")](const std::string& s) { f(s); };
    p.text = [f = a.broadcast("haloPage.onText")](const app::Text& t) { f(t.run, t.positions, t.kinds, t.pieces); };
    p.steps = [f = a.broadcast("haloPage.onSteps", latest)](const app::Steps& s) { f(s.head, s.tokens, s.steps, s.experts, s.weights, s.norms, s.stages, s.times, s.unitIds, s.unitValues, s.expertUnitIds, s.expertUnitValues, s.gdp, s.kept, s.choiceTokens, s.choiceIds, s.choiceValues, s.refused, s.lensTokens, s.lensIds, s.lensValues, s.pushTokens, s.pushIds, s.pushValues); };
    p.cloud = [f = a.broadcast("haloPage.onCloud", latest)](const app::Cloud& s) { f(s.head, s.tokens, s.points, s.shares); };
    p.paths = [f = a.broadcast("haloPage.onPaths", latest)](const app::Paths& s) { f(s.head, s.tokens, s.jumps, s.comet, s.own, s.share, s.goals, s.places, s.pulls, s.needles, s.field, s.threadTokens, s.sources, s.threads); };
    p.thoughts = [f = a.broadcast("haloPage.onThoughts", latest)](const app::Thoughts& s) { f(s.head, s.points, s.nearest, s.closeness); };
    return p;
}
}

int app::show(const Calls& calls, const WindowOptions& options, const std::function<void(const Pages&)>& opened, const std::function<void()>& closing) {
    webfront::WebFrontConfig config{.window = {.title = "Halo", .width = 1560, .height = 980}}; config.port = std::to_string(options.port); if (!options.root.empty()) config.documentRoot = options.root;
    if (options.window) try {
        App<webfront::frontend::NativeWebViewFrontend> a{config}; const auto pages = join(a, calls);
#ifdef WEBFRONT_JASMINE_TESTING
        webfront::testing::JasmineTest tests{a};
#endif
        opened(pages); try { a.show(); } catch (...) { closing(); a.shutdown(); throw; } closing(); a.shutdown();
#ifdef WEBFRONT_JASMINE_TESTING
        return tests.exitCode();
#else
        return 0;
#endif
    } catch (const std::exception& e) { std::fprintf(stderr, "the window does not open: %s\n", e.what()); return 1; }
    App<NoWindow> a{config}; const auto pages = join(a, calls); a.start(); opened(pages); const auto port = a.port();
    std::printf("interface on http://127.0.0.1:%.*s/ (Ctrl+C to stop)\n", static_cast<int>(port.size()), port.data()); std::fflush(stdout);
    std::signal(SIGINT, [](int) { interrupted = true; }); std::signal(SIGTERM, [](int) { interrupted = true; }); while (!interrupted) std::this_thread::sleep_for(std::chrono::milliseconds(100)); closing(); a.shutdown(); return 0;
}
