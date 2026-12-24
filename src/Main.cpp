// Author: UnusMundusWave
//
// halo-mistral: NemoChonk-Nano-95B on an AMD GPU through Vulkan. Same sub-commands, same options and same output as the Rust engine.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <format>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <io.h>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <vector>
#include <windows.h>
#include "app/App.hpp"
import halo.util;
import halo.gguf;
import halo.json;
import halo.tokenizer;
import halo.chat;
import halo.engine;
import halo.session;
import halo.reference;
import halo.parity;
import halo.bench;
import halo.server;
import halo.source;
import halo.watch;

using namespace halo;
namespace {
/// The model file when `--model` is absent: the variable HALO_MODEL, else the first line of model.txt in the current folder.
std::string usualModel() {
    if (const char* v = std::getenv("HALO_MODEL"); v && *v) return v;
    std::string s; if (std::ifstream f("model.txt"); f) std::getline(f, s); while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back(); return s;
}
constexpr usize D = Engine::D, VOCAB = Engine::VOCAB, ALL = ~usize{0};
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Args {
    std::string cmd; std::map<std::string, std::string> kv;
    Args(int c, char** v) { if (c > 1) cmd = v[1]; for (int i = 2; i < c; i += 2) { const std::string k = v[i]; ensure(k.starts_with("--"), "unexpected argument: {}", k); ensure(i + 1 < c, "{} needs a value", k); kv[k.substr(2)] = v[i + 1]; } }
    std::string s(const std::string& k, const std::string& d = "") const { const auto i = kv.find(k); return i == kv.end() ? d : i->second; }
    usize n(const std::string& k, usize d) const { const auto i = kv.find(k); if (i == kv.end()) return d; usize e = 0; usize x = 0; try { x = std::stoull(i->second, &e); } catch (const std::exception&) { e = 0; } ensure(e > 0 && e == i->second.size(), "--{} {}", k, i->second); return x; }
    float f(const std::string& k, float d) const { const auto i = kv.find(k); if (i == kv.end()) return d; try { return std::stof(i->second); } catch (const std::exception&) { fail("--{} {}", k, i->second); } }
};
/// As Rust prints it: 1.23e-4.
std::string sci(double x) { auto s = std::format("{:.2e}", x); const auto e = s.find('e'); if (e == s.npos) return s; return s.substr(0, e + 1) + std::to_string(std::stoi(s.substr(e + 1))); }
std::string quoted(const std::string& s) { std::string o; quoteTo(o, s); return o; }
std::vector<u32> prompt(const Tokenizer& t, const std::string& s, bool special) { std::vector<u32> v{t.bos}; const auto e = t.encode(s, special); v.insert(v.end(), e.begin(), e.end()); return v; }
std::string one(const Tokenizer& t, u32 i) { return quoted(t.text({&i, 1})); }
double gap(std::span<const float> x, std::span<const float> y) { double d = 0, s = 0; for (usize i = 0; i < x.size(); ++i) { const double e = static_cast<double>(x[i] - y[i]); d += e * e; s += static_cast<double>(y[i]) * static_cast<double>(y[i]); } return std::sqrt(d / s); }
void sorted(const Profile& p, const std::function<void(std::string_view, double)>& f) { std::vector<std::pair<std::string_view, double>> v(p.begin(), p.end()); std::ranges::sort(v, std::greater{}, &std::pair<std::string_view, double>::second); for (const auto& [k, u] : v) f(k, u); }

struct Loader {
    const Args& a; std::string model; Mode mode; bool head, mtp;
    std::unique_ptr<Engine> operator()(usize ctx, usize ub, usize layers) const {
        const auto t = Clock::now(); Opts o; o.ctx = ctx; o.ub = ub; o.mode = mode; o.layers = layers; o.head = head; o.mtp = mtp; auto e = std::make_unique<Engine>(Gguf::open(model), o, [](usize i, usize n) { std::print(stderr, "\rloading {}/{}   ", i, n); });
        std::println(stderr, "\r{}: {:.1f} GiB in {:.1f} s; dense: {}", e->gpu.name, static_cast<double>(e->gpu.used) / (1ull << 30), since(t), e->formats()); return e;
    }
};

/// Compares the residual streams of the GPU with those of the CPU, whole batch then token by token.
void check(const Args& a, const Gguf& g, const Loader& load) {
    const usize n = a.n("layers", 4), longer = a.n("long", 0), ub = a.n("ub", 64); const bool head = a.n("head", 1) == 1; const Tokenizer t(g); auto ids = prompt(t, a.s("text", "The capital of France is Paris, and the capital of Italy is"), false);
    if (longer > 0) { u32 r = 12345; while (ids.size() < longer) { r = r * 1664525u + 1013904223u; ids.push_back(1000 + (r >> 8) % 100000); } } // random text: the indexer really has to sort
    const auto t0 = Clock::now(); const auto r = reference::streams(g, ids, n); std::println(stderr, "CPU reference: {} tokens, {} layers, {:.1f} s", ids.size(), n, since(t0)); const auto cl = head ? reference::logits(g, r) : std::vector<float>{}; const auto e = load(4096, ub, n); const usize k = ids.size(); const std::span<const u32> v(ids);
    if (k > 64) { // batches of 64, then 1 to 4 tokens: both paths of the indexer and of the attention
        usize p = 0, i = 0; while (p < k) { const usize c = p < 2080 ? std::min({ub, k - p, p < 2048 && ub <= 64 ? 2048 - p : std::max<usize>(ub, 32)}) : std::min(1 + ++i % 4, k - p); e->step(v.subspan(p, c), 0); const auto s = e->streams(c); const auto w = gap(s, std::span(r).subspan(p * 3 * D, s.size())); p += c; if (p % 512 == 0 || p >= 2048) std::println("batch of {}, up to {}: {}", c, p, sci(w)); } return;
    }
    const auto l = e->step(v, 1); const std::vector<float> lg(l.begin(), l.end()); std::println("batch of {}: relative gap of the streams {}", k, sci(gap(e->streams(k), r)));
    if (!cl.empty()) std::println("logits: gap {}, best on GPU {} on CPU {}", sci(gap(lg, cl)), one(t, argmax(lg)), one(t, argmax(cl)));
    if (a.n("dump", 0) == 1) { e->reset(); e->step(v.first(1), 0); std::print("{}", e->dump(1)); }
    e->reset(); for (usize i = 0; i < k; ++i) { e->step(v.subspan(i, 1), 1); const auto w = gap(e->streams(1), std::span(r).subspan(i * 3 * D, 3 * D)); if (i % 4 == 0 || i + 1 == k) std::println("token {} alone: {}", i, sci(w)); }
    e->reset(); e->step(v.first(k - 4), 0); const u32 wrong[] = {ids[k - 4], ids[k - 3], 7, 9}; e->step(wrong, 0); e->rollback(4, 2); e->step(v.subspan(k - 2), 0); std::println("after a rollback: {}", sci(gap(e->streams(2), std::span(r).subspan((k - 2) * 3 * D))));
}

/// The filter must give exactly the logits of the whole head, for every row within reach of the best.
void sieveCheck(const Args& a, const Loader& load) {
    std::vector<float> x; for (const auto& f : split(a.s("states"), ",")) { const auto b = readFile(f); const usize o = x.size(); x.resize(o + b.size() / 4); std::memcpy(&x[o], b.data(), b.size() / 4 * 4); } const usize n = x.size() / D; const auto e = load(4096, 64, 1); const auto part = [&](usize q, usize i) { return std::span<const float>(x).subspan(i * q * D, q * D); };
    for (usize q = 1; q <= 4; ++q) { double us = 0; for (usize i = 0; i < n / q; ++i) for (const double u : e->headOn(part(q, i))) us += u; std::println("whole head, {} token(s): {:.2f} ms", q, us / 1e3 / static_cast<double>(n / q)); }
    for (const float m : {0.f, 1.6f, 3.f, 5.3f}) for (usize q = 1; q <= 4; ++q) {
        e->margin = m; usize wrong = 0, over = 0; std::vector<usize> c; std::vector<double> us(4);
        for (usize i = 0; i < n / q; ++i) {
            const auto u = e->headOn(part(q, i)); for (usize j = 0; j < 4; ++j) us[j] += u[j]; std::vector<std::optional<std::vector<std::pair<u32, float>>>> v; for (usize j = 0; j < q; ++j) v.push_back(e->candidates(j));
            for (usize j = 0; j < q; ++j) { const auto l = e->logitsAt(j); const float mx = l[argmax(l)]; std::vector<std::pair<u32, float>> w; for (u32 k = 0; k < VOCAB; ++k) if (l[k] >= mx - m) w.emplace_back(k, l[k]); if (!v[j]) { ++over; continue; } c.push_back(v[j]->size()); std::erase_if(*v[j], [&](const auto& y) { return y.second < mx - m; }); wrong += *v[j] != w; }
        }
        std::ranges::sort(c); const double k = static_cast<double>(n / q) * 1e3; std::println("margin {}, {} token(s): {:.2f} ms (4 bits {:.2f}, threshold {:.2f}, sort {:.2f}, exact {:.2f}); {} positions, {} different, {} overflows; rows median {}, max {}", m, q, std::accumulate(us.begin(), us.end(), 0.) / k, us[0] / k, us[1] / k, us[2] / k, us[3] / k, c.size() + over, wrong, over, c.empty() ? 0 : c[c.size() / 2], c.empty() ? 0 : c.back());
    }
}

/// Prediction of the CPU reference alone, without a GPU.
void referenceOnly(const Args& a, const Gguf& g) {
    const Tokenizer t(g); const auto ids = prompt(t, a.s("text", "The capital of France is"), false); const auto t0 = Clock::now(); const auto l = reference::logits(g, reference::streams(g, ids, a.n("layers", 40))); std::vector<u32> o(VOCAB); std::iota(o.begin(), o.end(), 0u); std::ranges::stable_sort(o, [&](u32 x, u32 y) { return l[x] > l[y]; });
    std::println("{:.1f} s", since(t0)); for (usize i = 0; i < 6; ++i) std::println("  {} {:.2f}", one(t, o[i]), l[o[i]]); const auto r = [](u64 x, u64 y) { return 100. * static_cast<double>(x) / static_cast<double>(std::max<u64>(y, 1)); }; const char* names[] = {"shared", "dense", "routed"}; const auto& s = reference::activity;
    for (usize i = 0; i < 3; ++i) std::println("  activation {:8} non-zero {:.1f} %, useful pairs {:.1f} %, useful blocks of 32 {:.1f} %", names[i], r(s[i][0], s[i][1]), r(s[i][2], s[i][3]), r(s[i][4], s[i][5])); std::println("  experts shared with the previous token: {:.1f} % ({} tokens)", r(s[3][0], s[3][1]), ids.size());
}

void generate(const Args& a, const Gguf& g, const Loader& load) {
    const Tokenizer t(g); const auto e = load(a.n("ctx", 32768), a.n("ub", 2048), a.n("layers", ALL)); Session s(*e, std::min<usize>(a.n("mtp", 2), 3)); auto ids = prompt(t, a.s("text", "The capital of France is"), true); const usize n = a.n("n", 128); const bool bench = a.cmd == "bench";
    if (bench) { const usize p = a.n("prompt", 512); while (ids.size() < p) { const std::vector<u32> again(ids.begin() + 1, ids.end()); ids.insert(ids.end(), again.begin(), again.end()); } ids.resize(p); }
    if (bench && a.n("reading", 0) == 1) { // detail of the reading, batch by batch
        const auto varied = randomTokens(ids.size()); std::copy(varied.begin(), varied.end() - 1, ids.begin() + 1);
        for (const auto& x : split(a.s("batches", std::to_string(e->o.ub)), ",")) {
            const usize ub = std::stoull(x); e->reset(); Profile h; const auto t0 = Clock::now(); for (usize i = 0; i < ids.size(); i += ub) e->step(std::span(ids).subspan(i, std::min(ub, ids.size() - i)), 0, &h); const double w = since(t0), us = std::accumulate(h.begin(), h.end(), 0., [](double y, const auto& z) { return y + z.second; });
            std::println("read {} tokens in batches of {}: {:.0f} t/s; GPU {:.1f} ms out of {:.1f}", ids.size(), ub, static_cast<double>(ids.size()) / w, us / 1e3, w * 1e3); sorted(h, [](std::string_view k, double u) { std::println("  {:<20} {:>7.2f} ms", k, u / 1e3); }); const auto [tiles, experts, pairs] = e->expertTiles();
            std::println("  last expert batch: {} tiles, {} distinct experts, {} pairs; {:.0f} MB read each way", tiles, experts, pairs, static_cast<double>(tiles) * 4096. * 768. * 17. / 32. / 1e6);
        }
        return;
    }
    Profile prof; Sampling sp; sp.temp = a.f("temp", 0); sp.topP = 0.95f; sp.minP = a.f("min_p", 0); sp.seed = a.n("seed", 1);
    const auto st = s.run(ids, n, sp, t.eos, a.n("prof", 0) == 1 ? &prof : nullptr, [&](u32 i) { if (!bench) { const auto p = t.piece(i); std::fwrite(p.data(), 1, p.size(), stdout); std::fflush(stdout); } return true; });
    std::println("\nfiltered head: {} positions, computed again in full: {}", s.filtered[0], s.filtered[1]); std::println("\nprompt {} tokens: {:.1f} t/s; generation {} tokens: {:.2f} t/s; drafts accepted {}/{}", st.prompt, static_cast<double>(st.prompt) / st.promptS, st.gen, static_cast<double>(st.gen) / st.genS, st.accepted, st.drafted);
    sorted(prof, [&](std::string_view k, double u) { std::println("  {:<12} {:.2f} ms/token", k, u / 1000. / static_cast<double>(st.gen)); });
}

/// Whole trial in one load: accuracy (CPU reference), speculation, prefix reuse, speeds.
void suite(const Args& a, const Gguf& g, const Loader& load) {
    const Tokenizer t(g); const usize layers = a.n("layers", 40); const auto ids = prompt(t, "The capital of France is", false); const auto rl = reference::logits(g, reference::streams(g, ids, layers)); const auto e = load(8192, 2048, a.n("layers", ALL)); Session s(*e, 0); const auto first = e->step(ids, 1); const std::vector<float> l(first.begin(), first.end()); e->reset();
    std::println("1. logits GPU/CPU: gap {}; {} / {}", sci(gap(l, rl)), one(t, argmax(l)), one(t, argmax(rl)));
    const auto q = t.encode("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Explique en cinq phrases pourquoi le ciel est bleu, puis écris une fonction Rust qui calcule la suite de Fibonacci.[/INST]", true); const auto tps = [](const Stats& st) { return static_cast<double>(st.gen) / st.genS; };
    const auto run = [&](std::span<const u32> p, usize n, u32 eos, Profile* pr, std::vector<u32>& o) { o.clear(); return s.run(p, n, {}, eos, pr, [&](u32 i) { o.push_back(i); return true; }); };
    // reference of the text: the whole head; then everything else with the filtered head
    std::vector<u32> whole, base, o; s.sieve = false; auto st = run(q, 200, t.eos, nullptr, whole); std::println("2. whole head, no draft: {:.2f} t/s", tps(st)); s.sieve = true;
    for (usize nd = 0; nd <= 3; ++nd) { s.drafts = nd; e->reset(); st = run(q, 200, t.eos, nullptr, o); if (nd == 0) { std::println("{}\n2. filtered head, same text as the whole head: {}", t.text(o), o == whole); base = o; } const auto same = std::ranges::mismatch(o, base).in1 - o.begin(); std::println("2. drafts {}: {:.2f} t/s, accepted {}/{}, same as plain generation on {}/{} tokens", nd, tps(st), st.accepted, st.drafted, same, base.size()); }
    st = run(q, 60, t.eos, nullptr, o); std::println("   filtered head: {} positions, computed again in full: {}", s.filtered[0], s.filtered[1]); std::println("3. reuse: {} tokens reused out of {}, same continuation: {}", st.reused, st.prompt, std::ranges::equal(o, std::span(base).first(std::min(o.size(), base.size()))));
    for (const usize n : {usize{512}, usize{4096}}) { const auto p = randomTokens(n); s.drafts = 0; Profile pr; st = run(p, 48, ~0u, &pr, o); std::println("4. context {}: reading {:.0f} t/s, plain generation {:.2f} t/s", n, static_cast<double>(n) / st.promptS, tps(st)); sorted(pr, [&](std::string_view k, double u) { std::println("     {:<12} {:.2f} ms", k, u / 1000. / static_cast<double>(st.gen - 1)); }); }
}

/// Levels given as "routes,norms,timings,words,units=8,state=0,indexer=3,latent=20".
int run(int argc, char** argv) {
    const Args a(argc, argv); const auto& c = a.cmd; if (c == "experts") return bench::experts(), 0; if (c == "gemm") return bench::gemm(a.n("rows", 21504), a.n("cols", 3072)), 0; if (c == "micro") return bench::dense(a.n("rows", 21504), a.n("cols", 3072)), 0;
    const std::string usage = "halo-mistral <ui|serve|gen|bench|suite|chat|tokens|check|ref|truth|probes|meaning|galaxy|districts|head|parity|...> [--model f.gguf] [--mode exact|q8] [--ctx n] [--ub n] [--layers n]\n             [--text ...] [--prompt n] [--n n] [--mtp 0..3] [--prof 1] [--reading 1] [--temp x] [--min_p x] [--seed n] [--port 8090]"; const std::string known[] = {"check", "ref", "gen", "bench", "serve", "suite", "chat", "sieve", "filter", "tokens", "ui", "digests", "texts", "template", "streams", "parity", "truth", "probes", "meaning", "galaxy", "districts", "head"};
    if (!std::ranges::contains(known, c)) { std::println("{}", usage); return 0; }
    const Loader load{a, a.s("model", usualModel()), a.s("mode", "q8") == "exact" ? Mode::Exact : Mode::Q8, c != "check" || a.n("head", 1) == 1, a.n("mtp", c != "check") > 0};
    ensure(!load.model.empty() || (c == "ui" && a.n("demo", 0) == 1), "no model: give --model file.gguf, or set HALO_MODEL");
    if (c == "ui") return app::run({.model = load.model, .exact = load.mode == Mode::Exact, .ctx = a.n("ctx", 32768), .ub = a.n("ub", 2048), .layers = a.n("layers", ALL), .drafts = std::min<usize>(a.n("mtp", 2), 3), .port = static_cast<unsigned short>(a.n("port", 8090)), .uiPort = static_cast<unsigned short>(a.n("ui_port", 0)), .window = a.n("window", 1) == 1, .demo = a.n("demo", 0) == 1, .root = a.s("pages")});
    const auto g = Gguf::open(load.model); const auto tokenizer = [&] { return Tokenizer(g); };
    if (c == "tokens") { const auto t = tokenizer(); const auto v = t.encode(a.s("text", "L'été 2026 : 1234567 €, naïve façade !\n\n  fn main() {}"), true); std::println("{}\n{}", listOf(v), quoted(t.text(v))); }
    else if (c == "check") check(a, g, load); else if (c == "filter") sieveCheck(a, load); else if (c == "sieve") bench::sieveStudy(g, a.s("states")); else if (c == "ref") referenceOnly(a, g); else if (c == "suite") suite(a, g, load); else if (c == "gen" || c == "bench") generate(a, g, load);
    else if (c == "chat") { const auto t = tokenizer(); const Chat ch(g, t); const auto r = ch.render(parseJson(a.s("json", R"({"messages":[{"role":"user","content":"Bonjour"}],"tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object"}}}]})"))); std::println("{}\n{}", r, listOf(t.encode(r, true))); }
    else if (c == "serve") { const auto t = tokenizer(); const Chat ch(g, t); Host host([&] { return load(a.n("ctx", 32768), a.n("ub", 2048), a.n("layers", ALL)); }, std::min<usize>(a.n("mtp", 2), 3)); host.ready(); serve(host, t, ch, static_cast<u16>(a.n("port", 8090))); }
    else if (c == "digests") digestsCommand(g, a.s("filter")); else if (c == "texts") textsCommand(tokenizer(), a.s("file")); else if (c == "template") { const auto t = tokenizer(); templateCommand(t, Chat(g, t), a.s("file")); }
    else if (c == "streams") {
        const auto t = tokenizer(); const auto all = controlTexts(t); const auto name = a.s("name", "capitale"); const auto i = std::ranges::find(all, name, &Control::name); ensure(i != all.end(), "unknown text: {}", name); auto ids = i->ids; ids.resize(std::min(ids.size(), a.n("n", ALL))); std::vector<usize> lots; for (const auto& x : split(a.s("batches", "2048"), ",")) lots.push_back(std::stoull(x));
        const auto e = load(a.n("ctx", 8192), a.n("ub", 2048), a.n("layers", ALL)); e->look(levelsOf(a.s("probes"))); streamsCommand(*e, ids, lots, a.s("out"));
    } else if (c == "districts") { const auto t = tokenizer(); const auto e = load(4096, 2048, a.n("layers", ALL)); districtsCommand(*e, t);
    } else if (c == "galaxy") { const auto t = tokenizer(); const auto e = load(4096, 2048, a.n("layers", ALL)); std::vector<usize> blocks; for (const auto& x : split(a.s("blocks"), ",")) if (!x.empty()) blocks.push_back(std::stoull(x)); galaxyCommand(*e, t, blocks, a.n("dust", 4096));
    } else if (c == "parity") { const auto t = tokenizer(); const auto e = load(a.n("ctx", 8192), a.n("ub", 2048), a.n("layers", ALL)); Session s(*e, a.n("mtp", 1) > 0 ? 3 : 0); e->look(levelsOf(a.s("probes"))); std::optional<Control> more;
        if (const auto f = a.s("file"); !f.empty()) { const auto b = readFile(f); const usize from = a.n("from", 0), many = std::min(a.n("count", ALL), b.size() / 4 - std::min(from, b.size() / 4)); ensure(many > 0, "no token in {}", f); std::vector<u32> ids(many); std::memcpy(ids.data(), b.data() + from * 4, many * 4); more = Control{"file", ids, ~0u}; }
        parityCommand(s, t, a.s("out", "parity.json"), a.s("only"), a.n("n", 200), a.n("max", ALL), more); }
    else if (c == "truth") { const auto t = tokenizer(); const auto e = load(4096, 2048, a.n("layers", ALL)); truthCommand(*e, t); }
    else if (c == "probes") { const auto t = tokenizer(); const auto e = load(a.n("ctx", 8192), 2048, a.n("layers", ALL)); Session s(*e, std::min<usize>(a.n("mtp", 2), 3)); probesCommand(s, t, a.n("n", 64), a.n("passes", 5)); }
    else if (c == "head") { const auto t = tokenizer(); const auto e = load(4096, 2048, a.n("layers", ALL)); Session s(*e, 0); headCommand(s, t, a.n("n", 60), a.n("passes", 5)); }
    else if (c == "meaning") {
        const auto t = tokenizer(); const auto e = load(4096, 2048, a.n("layers", ALL)); std::vector<usize> blocks; for (const auto& x : split(a.s("blocks", "18"), ",")) blocks.push_back(std::stoull(x)); std::vector<float> k; for (const auto& x : split(a.s("strengths", "1,2"), ",")) k.push_back(std::stof(x)); senseCommand(*e, t, split(a.s("before", "The word: "), "|"), blocks, k, a.n("n", 60), a.s("question", "Describe a forest in two sentences."));
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8); _setmode(_fileno(stdout), _O_BINARY); _setmode(_fileno(stderr), _O_BINARY);
    try { return run(argc, argv); } catch (const std::exception& e) { std::fflush(stdout); std::println(stderr, "Error: {}", e.what()); return 1; }
}
