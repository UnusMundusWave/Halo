// Author: UnusMundusWave
//
// halo-mistral: NemoChonk-Nano-95B on an AMD GPU through Vulkan. Same sub-commands, same options and same output as the Rust engine.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <cstdlib>
#include <fstream>
#include <functional>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#endif
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <vector>
#include "app/App.hpp"
import halo.util;
import halo.gguf;
import halo.json;
import halo.tokenizer;
import halo.chat;
import halo.nano;
import halo.models;
import halo.muse;
import halo.picture;
import halo.sight;
import halo.vk;
import halo.match;
import halo.session;
import halo.reference;
import halo.parity;
import halo.bench;
import halo.crowd;
import halo.server;
import halo.source;
import halo.watch;
import halo.lab;

using namespace halo;
namespace {
/// The model file when `--model` is absent: the variable HALO_MODEL, else the first line of model.txt in the current folder.
std::string usualModel() {
    if (const char* v = std::getenv("HALO_MODEL"); v && *v) return v;
    std::string s; if (std::ifstream f("model.txt"); f) std::getline(f, s); while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back(); return s;
}
constexpr usize D = Nano::D, VOCAB = Nano::VOCAB, ALL = ~usize{0};
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Args {
    std::string cmd; std::map<std::string, std::string> kv;
    Args(int c, char** v) { if (c > 1) cmd = v[1]; for (int i = 2; i < c; i += 2) { const std::string k = v[i]; ensure(k.starts_with("--"), "unexpected argument: {}", k); ensure(i + 1 < c, "{} needs a value", k); auto name = k.substr(2); std::ranges::replace(name, '-', '_'); kv[name] = v[i + 1]; } }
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

usize few(const Args& a, const std::string& architecture = {}) { const bool block = architecture == "muse-glimmer"; return std::min<usize>(a.n("mtp", block ? 15 : a.s("draft").empty() ? 2 : 4), block ? 15 : 4); }
struct Loader {
    const Args& a; std::string model; Mode mode; bool head, mtp;
    std::unique_ptr<Nano> operator()(usize ctx, usize ub, usize layers) const {
        const auto t = Clock::now(); Opts o; o.ctx = ctx; o.ub = ub; o.mode = mode; o.layers = layers; o.head = head; o.mtp = mtp; o.eyes = a.s("mmproj"); o.squares = a.n("image_tokens", 0); o.seats = a.n("seats", a.cmd == "places" ? 2 : 1); auto e = std::make_unique<Nano>(Gguf::open(model), o, [](usize i, usize n) { std::print(stderr, "\rloading {}/{}   ", i, n); });
        std::println(stderr, "\r{}: {:.1f} GiB in {:.1f} s; dense: {}", e->gpu.name, static_cast<double>(e->gpu.used) / (1ull << 30), since(t), e->formats()); return e;
    }
};

/// check --each 1 --ids <file>: every block alone, on the exact streams that enter it, whole batch then token by token. Finds the block that goes wrong, with little memory.
void checkEach(const Args& a, const Gguf& g, const Loader& load) {
    std::vector<u32> ids; { std::ifstream in(a.s("ids")); for (u32 v; in >> v;) ids.push_back(v); } if (const usize n = a.n("n", 0); n > 0 && n < ids.size()) ids.resize(n); const usize k = ids.size(); const std::span<const u32> v(ids);
    auto st = reference::streams(g, ids, 0); for (usize il = 0; il < a.n("layers", 40); ++il) {
        const auto next = reference::blocks(g, st, il, il + 1); const auto was = std::span<const float>(st), good = std::span<const float>(next); Opts o; o.ctx = 4096; o.ub = 512; o.mode = load.mode; o.first = il; o.layers = 1; o.head = false; o.mtp = false;
        Nano e(Gguf::open(load.model), o, [](usize, usize) {}); e.raw = true; e.place(was); e.step(v, 0); const auto s = e.streams(k); usize bad = 0; double worst = 0; for (usize i = 0; i < k; ++i) if (const double w = gap(std::span(s).subspan(i * 3 * D, 3 * D), good.subspan(i * 3 * D, 3 * D)); w > worst) { worst = w; bad = i; }
        e.reset(); double alone = 0; usize where = 0; for (usize i = 0; i < k; ++i) { e.place(was.subspan(i * 3 * D, 3 * D)); e.step(v.subspan(i, 1), 0); if (const double w = gap(e.streams(1), good.subspan(i * 3 * D, 3 * D)); w > alone) { alone = w; where = i; } }
        std::println("block {:2}: batch {}, worst token {} ({}); token by token {} (token {})", il, sci(gap(s, next)), sci(worst), bad, sci(alone), where); std::fflush(stdout); st = next;
    }
}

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

/// The 64 best logits of one position, on one line.
void writeBest(std::ofstream& o, const float* v) {
    std::vector<u32> r(VOCAB); std::iota(r.begin(), r.end(), 0u); std::ranges::partial_sort(r, r.begin() + 64, [&](u32 x, u32 y) { return v[x] > v[y] || (v[x] == v[y] && x < y); }); for (usize k = 0; k < 64; ++k) o << r[k] << ':' << std::format("{:.6f}", v[r[k]]) << ' '; o << '\n';
}

/// ref --gpu 1 --ids <file>:<k>,...: the scores of the engine on given texts, read up to token k, then one token at a time as in generation. Writes <file>.<mode>.top, to compare with the CPU reference.
void engineScores(const Args& a, const Loader& load) {
    const auto e = load(4096, 512, a.n("layers", ALL)); for (const auto& x : split(a.s("ids"), ",")) {
        const usize c = x.rfind(':'); ensure(c != x.npos, "--ids needs <file>:<first position>"); const auto file = x.substr(0, c); std::ifstream in(file); std::vector<u32> ids; for (u32 v; in >> v;) ids.push_back(v); const usize from = std::stoul(x.substr(c + 1)); ensure(from < ids.size(), "{}: the first position is past the end", file);
        std::ofstream o(file + (load.mode == Mode::Exact ? ".exact.top" : ".q8.top")); e->reset(); const std::span<const u32> v(ids); writeBest(o, e->step(v.first(from + 1), 1).data()); for (usize i = from + 1; i < ids.size(); ++i) writeBest(o, e->step(v.subspan(i, 1), 1).data()); std::println("{}: {} tokens, {} positions", file, ids.size(), ids.size() - from);
    }
}

/// Prediction of the CPU reference alone, without a GPU.
/// With --ids <file of tokens> --from <k> --top <file>: the 64 best exact logits of every position from k on, one line per position, to judge two versions of the engine.
void referenceOnly(const Args& a, const Gguf& g) {
    if (const auto f = a.s("ids", ""); !f.empty()) {
        std::ifstream in(f); std::vector<u32> ids; for (u32 x; in >> x;) ids.push_back(x); const usize from = a.n("from", 0); ensure(from < ids.size(), "--from is past the end"); const auto t0 = Clock::now(); const auto l = reference::logitsFrom(g, reference::streams(g, ids, a.n("layers", 40)), from);
        std::ofstream o(a.s("top", "reference.txt")); for (usize i = 0; i < ids.size() - from; ++i) writeBest(o, l.data() + i * VOCAB);
        std::println("{} tokens, {} positions, {:.1f} s", ids.size(), ids.size() - from, since(t0)); return;
    }
    const Tokenizer t(g); const auto ids = prompt(t, a.s("text", "The capital of France is"), false); const auto t0 = Clock::now(); const auto l = reference::logits(g, reference::streams(g, ids, a.n("layers", 40))); std::vector<u32> o(VOCAB); std::iota(o.begin(), o.end(), 0u); std::ranges::stable_sort(o, [&](u32 x, u32 y) { return l[x] > l[y]; });
    std::println("{:.1f} s", since(t0)); for (usize i = 0; i < 6; ++i) std::println("  {} {:.2f}", one(t, o[i]), l[o[i]]); const auto r = [](u64 x, u64 y) { return 100. * static_cast<double>(x) / static_cast<double>(std::max<u64>(y, 1)); }; const char* names[] = {"shared", "dense", "routed"}; const auto& s = reference::activity;
    for (usize i = 0; i < 3; ++i) std::println("  activation {:8} non-zero {:.1f} %, useful pairs {:.1f} %, useful blocks of 32 {:.1f} %", names[i], r(s[i][0], s[i][1]), r(s[i][2], s[i][3]), r(s[i][4], s[i][5])); std::println("  experts shared with the previous token: {:.1f} % ({} tokens)", r(s[3][0], s[3][1]), ids.size());
}

/// Any model, with its progress on the error output. The first engine tells more about itself.
std::unique_ptr<Model> open(const Args& a, const Loader& load, usize ctx = 8192, usize seats = 1) {
    auto g = Gguf::open(load.model); if (g.text("general.architecture") == "nemochonk") return load(a.n("ctx", ctx), a.n("ub", 2048), a.n("layers", ALL)); const auto t = Clock::now();
    auto m = openModel(std::move(g), {.context = a.n("ctx", ctx), .batch = a.n("ub", 2048), .layers = a.n("layers", ALL), .exact = load.mode == Mode::Exact, .drafts = a.n("mtp", 2) > 0, .draft = a.s("draft"), .seats = a.n("seats", seats), .eyes = a.s("mmproj"), .squares = a.n("image_tokens", 0), .sureness = a.f("sureness", 0.4f)}, [](usize i, usize n) { std::print(stderr, "\rloading {}/{}   ", i, n); }); std::println(stderr, "\r{}: {}, {:.1f} GiB in {:.1f} s", m->plan().title, m->device(), m->gib(), since(t)); return m;
}

void generate(const Args& a, const Gguf& g, const Loader& load) {
    const Tokenizer t(g); const auto m = open(a, load, 32768); auto* e = dynamic_cast<Nano*>(m.get()); Session s(*m, few(a, m->plan().architecture)); auto ids = e ? prompt(t, a.s("text", "The capital of France is"), true) : t.encode(a.s("text", "The capital of France is"), true); const usize n = a.n("n", 128); const bool bench = a.cmd == "bench";
    if (bench) { const usize p = a.n("prompt", 512); while (ids.size() < p) { const std::vector<u32> again(ids.begin() + 1, ids.end()); ids.insert(ids.end(), again.begin(), again.end()); } ids.resize(p); }
    if (const auto sizes = a.s("crowd"); bench && !sizes.empty()) {
        const auto all = t.encode(readFile(a.s("file")), false); std::vector<std::vector<u32>> texts; usize from = 0; for (const auto& x : split(sizes, ",")) { const usize k = std::stoull(x); ensure(from + k <= all.size(), "--file is too short"); const auto at = all.begin() + static_cast<std::ptrdiff_t>(from); texts.emplace_back(at, at + static_cast<std::ptrdiff_t>(k)); from += k; }
        const auto seed = static_cast<u32>(a.n("seed", 1)); const bool same = crowdCommand(*m, texts, n, seed); if (const usize w = a.n("words", 0); w > 0) crowdSpeed(*m, texts, w, {.temp = a.f("temp", 0.7f), .topP = 0.95f, .seed = seed}, t.eos, a.n("prof", 0) == 1); ensure(same, "the shared steps give other words"); return;
    }
    if (!e && bench && a.n("reading", 0) == 1) for (const auto& x : split(a.s("batches", std::to_string(m->batch())), ",")) {
        if (const auto f = a.s("file", ""); !f.empty()) { const auto y = t.encode(readFile(f), false); for (usize i = 1; i < ids.size(); ++i) ids[i] = y[(i - 1) % y.size()]; }
        const usize ub = std::min<usize>(std::stoull(x), m->batch()); const usize warm = a.n("warm", 0), ub0 = m->batch(); const std::span<const u32> all(ids); m->reset(); m->expect(all); for (usize i = 0; i < warm; i += ub0) m->step(all.subspan(i, std::min(ub0, warm - i)), 0); const auto rest = all.subspan(warm); const bool alone = a.n("heads", 0) == 1; Profile h; const auto t0 = Clock::now(); for (usize i = 0; i < rest.size(); i += ub) { const usize k = std::min(ub, rest.size() - i); m->step(rest.subspan(i, k), alone ? std::min<usize>(k, 4) : 0, &h); } const double w = since(t0), us = std::accumulate(h.begin(), h.end(), 0., [](double y, const auto& z) { return y + z.second; }), steps = static_cast<double>(ceilDiv(rest.size(), ub));
        if (alone) { std::println("{} steps of {} tokens: {:.2f} ms each, GPU {:.2f}", steps, ub, w * 1e3 / steps, us / 1e3 / steps); sorted(h, [&](std::string_view k, double u) { std::println("  {:<34} {:>7.3f} ms", k, u / 1e3 / steps); }); continue; }
        std::println("read {} tokens in batches of {}: {:.0f} t/s; GPU {:.1f} ms out of {:.1f}", ids.size(), ub, static_cast<double>(ids.size()) / w, us / 1e3, w * 1e3); sorted(h, [](std::string_view k, double u) { std::println("  {:<20} {:>7.2f} ms", k, u / 1e3); });
    }
    if (e && bench && a.n("reading", 0) == 1) { // detail of the reading, batch by batch
        const auto varied = randomTokens(ids.size()); std::copy(varied.begin(), varied.end() - 1, ids.begin() + 1); if (const auto f = a.s("file", ""); !f.empty()) { const auto x = t.encode(readFile(f), false); for (usize i = 1; i < ids.size(); ++i) ids[i] = x[(i - 1) % x.size()]; }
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

void cycles(const Args& a, const Gguf& g, const Loader& load) {
    const Tokenizer t(g); const auto ids = t.encode(readFile(a.s("file", "README.md")), false); const usize n = a.n("n", 60), from = a.n("prompt", 512), passes = a.n("passes", 3); ensure(ids.size() > from + n + 1, "text too short"); const auto e = load(4096, 512, a.n("layers", 5));
    std::array<std::vector<double>, 4> whole; std::array<std::map<std::string_view, std::vector<double>>, 4> parts; std::array<u64, 4> digest{}; std::array<std::vector<u32>, 4> given;
    for (usize k = 0; k < passes * 4; ++k) {
        const usize nd = k / 4 % 2 ? 3 - k % 4 : k % 4; e->reset(); e->margin.reset(); for (usize i = 0; i < from; i += 512) e->step(std::span(ids).subspan(i, std::min<usize>(512, from - i)), 0); e->margin = 0.f; u64 h = 1469598103934665603ull; const auto add = [&](u32 x) { h = (h ^ x) * 1099511628211ull; }; given[nd].clear();
        for (usize i = 0; i < n; ++i) {
            Profile p; std::vector<u32> d; if (nd) { d = e->spec(ids[from + i], nd, &p); } else e->step(std::span(ids).subspan(from + i, 1), 1, &p); for (const u32 x : d) { add(x); given[nd].push_back(x); }
            for (usize q = 0; q <= nd; ++q) if (const auto c = e->candidates(q)) for (const auto& [row, x] : *c) { add(row); add(std::bit_cast<u32>(x)); } else if (k < 8) { const auto l = e->logitsAt(q); u32 y = 0; for (const float x : l) y = y * 31 + std::bit_cast<u32>(x); add(y); } if (nd) e->accept(d, 0);
            double us = 0; for (const auto& [name, x] : p) { us += x; if (i >= 5) parts[nd][name].push_back(x); } if (i >= 5) whole[nd].push_back(us);
        }
        ensure(digest[nd] == 0 || k >= 8 || digest[nd] == h, "{} drafts: results change from one pass to the next", nd); if (k < 8) digest[nd] = h;
    }
    const auto med = [](std::vector<double> v) { std::ranges::nth_element(v, v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2)); return v[v.size() / 2]; };
    for (usize nd = 0; nd < 4; ++nd) { std::print("{} drafts  {:7.0f} us  digest {:016x} ", nd, med(whole[nd]), digest[nd]); for (const auto& [name, v] : parts[nd]) if (const double m = med(v); m >= 30) std::print(" {}={:.0f}", name, m); std::println(""); }
    if (const auto o = a.s("out", ""); !o.empty()) { std::ofstream w(o); for (const auto& v : given) { for (const u32 x : v) w << x << ' '; w << '\n'; } }
}

struct Cycle { std::vector<u32> drafts; usize accepted = 0; u32 next = 0; u64 scores = 0; bool operator==(const Cycle&) const = default; };
struct Line {
    std::span<const u32> text; usize drafts = 0, cut = 0, at = 0; std::vector<Cycle> told = {};
    void go(Nano& e) {
        Cycle c; e.margin = 0.f; const auto best = [&](usize i) { if (const auto v = e.candidates(i)) for (const auto& [id, x] : *v) c.scores = mix64(c.scores, (static_cast<u64>(id) << 32) | std::bit_cast<u32>(x)); const auto l = e.logitsAt(i); c.scores = mix64(c.scores, hash64(bytesOf(l))); return argmax(l); };
        if (at < text.size()) { const usize to = at < cut ? cut : text.size(), n = std::min(e.batch(), to - at); at += n; const bool end = at == text.size(); e.step(text.subspan(at - n, n), end ? 1 : 0); if (!end) return; c.next = best(0); }
        else if (const u32 last = told.back().next; drafts == 0) { e.step({&last, 1}, 1); c.next = best(0); }
        else { c.drafts = e.spec(last, drafts); std::array<u32, 4> words{}; for (usize i = 0; i <= c.drafts.size(); ++i) words[i] = best(i); while (c.accepted < c.drafts.size() && words[c.accepted] == c.drafts[c.accepted]) ++c.accepted; e.accept(c.drafts, c.accepted); c.next = words[c.accepted]; }
        told.push_back(std::move(c));
    }
    void upTo(Nano& e, usize cycles) { while (told.size() <= cycles) go(e); }
};

int places(const Args& a, const Gguf& g, const Loader& load) {
    const auto engine = load(a.n("ctx", 16384), a.n("ub", 2048), a.n("layers", ALL)); Nano& e = *engine; const usize S = e.seats(), n = a.n("n", 40), top = std::min(few(a), e.drafts()), some = std::min<usize>(n, 5); ensure(S > 1, "places: --seats 2 to 8 expected"); e.forgetful = a.n("forget", 0) == 1;
    const Tokenizer t(g); const auto file = t.encode(readFile(a.s("file", "README.md")), false); ensure(!file.empty(), "empty text"); const auto text = [&](usize from, usize size) { std::vector<u32> v{t.bos}; while (v.size() < size) v.push_back(file[(from + v.size()) % file.size()]); return v; };
    usize bad = 0, empty = 0, proposed = 0, accepted = 0; const auto tell = [&](const std::string& what, usize words, usize given, usize taken, bool drafting, const std::string& gap) {
        const bool hollow = words == 0 || (drafting && given == 0); bad += !gap.empty(); empty += hollow; proposed += given; accepted += taken; std::println("  {} {}: {} words, drafts accepted {}/{}{}{}", !gap.empty() ? "DIFFERENT" : hollow ? "EMPTY    " : "same     ", what, words, taken, given, gap.empty() ? "" : ", ", gap); std::fflush(stdout); };
    const auto judge = [&](const std::string& what, const Line& x, const Line& good) {
        usize words = 0, given = 0, taken = 0; for (usize i = 1; i < x.told.size(); ++i) { words += 1 + x.told[i].accepted; given += x.told[i].drafts.size(); taken += x.told[i].accepted; }
        std::string gap; if (const auto i = static_cast<usize>(std::ranges::mismatch(x.told, good.told).in1 - x.told.begin()); i < x.told.size() && i < good.told.size()) { const auto &p = x.told[i], &q = good.told[i]; gap = std::format("cycle {}: {}", i, p.drafts != q.drafts ? "other drafts" : p.next != q.next || p.accepted != q.accepted ? "another word" : "other scores"); } else if (x.told.size() != good.told.size()) gap = "another length"; tell(what, words, given, taken, good.drafts > 0, gap); };
    const auto fresh = [&](usize place, const Line& x) { e.seat(place); e.reset(); return x; }; const auto turns = [&](std::vector<Line>& v) { for (bool on = true; on;) { on = false; for (usize k = 0; k < v.size(); ++k) if (v[k].told.size() <= n) { e.seat(k); v[k].go(e); on = true; } } };

    constexpr std::array<usize, 4> LENGTHS{700, 2030, 8180, 8700}; std::vector<std::vector<u32>> texts; for (usize i = 0; i < roundUp(LENGTHS.size(), S); ++i) texts.push_back(text(997 * i, LENGTHS[i % LENGTHS.size()])); std::vector<std::vector<Line>> alone(top + 1);
    for (usize nd = 0; nd <= top; ++nd) {
        std::println("{} drafts, {} conversations in turn", nd, S); for (const auto& x : texts) { auto l = fresh(0, {x, nd}); l.upTo(e, n); alone[nd].push_back(std::move(l)); }
        for (usize i = 0; i < texts.size(); i += S) { std::vector<Line> v; for (usize k = 0; k < S; ++k) v.push_back(fresh(k, {texts[i + k], nd})); turns(v); for (usize k = 0; k < S; ++k) judge(std::format("place {}, {} tokens", k, texts[i + k].size()), v[k], alone[nd][i + k]); }
    }
    {
        Session s(e, std::min<usize>(top, 2)); std::println("through the session, {} drafts", s.drafts); std::vector<std::vector<u32>> asked, one(S), said(S); std::vector<Stats> was; for (usize k = 0; k < S; ++k) asked.push_back(text(500 + 311 * k, 300 + 40 * k)); const auto ask = [&](usize k, std::vector<u32>& to) { to.clear(); return s.begin(asked[k], n, {}, ~0u, nullptr, [&to](u32 w) { to.push_back(w); return true; }); };
        for (usize k = 0; k < S; ++k) { s.forget(); const auto x = ask(k, one[k]); while (s.go(*x)) {} was.push_back(x->stats); }
        for (usize round = 0; round < 3; ++round) {
            if (round != 1) s.forget(); std::vector<std::unique_ptr<Session::Turn>> v; for (usize k = 0; k < S; ++k) v.push_back(ask(k, said[k])); usize i = 0; for (bool on = true; on; ++i) { on = false; for (const auto& x : v) on |= s.go(*x); if (round == 2 && i == 4) s.drop(*v.back()); }
            for (usize k = 0; k < (round == 2 ? S - 1 : S); ++k) { const auto& st = v[k]->stats; tell(std::format("{}, conversation {}", round == 0 ? "together" : round == 1 ? "asked again" : "another one dropped", k), said[k].size(), st.drafted, st.accepted, s.drafts > 0, said[k] != one[k] ? "other words" : st.drafted != was[k].drafted || st.accepted != was[k].accepted ? "other drafts" : ""); }
        }
    }
    {
        std::println("{} drafts, a neighbour that reads", top); const auto noise = randomTokens(4096); auto x = fresh(0, {texts[1], top}); for (usize i = 0; x.told.size() <= n; ++i) { e.seat(0); x.go(e); if (i % 10 == 1) { e.seat(1); e.reset(); for (usize p = 0; p < noise.size(); p += e.batch()) e.step(std::span(noise).subspan(p, std::min(e.batch(), noise.size() - p)), 0); } } judge("place 0", x, alone[top][1]);
    }
    for (const usize common : {usize{1501}, usize{5003}, usize{8300}}) {
        std::println("{} drafts, {} tokens in common", top, common); std::vector<std::vector<u32>> asked; for (usize k = 0; k < S; ++k) { auto x = text(0, common); const auto more = text(1500 + 700 * k, 60 + 9 * k); x.insert(x.end(), more.begin() + 1, more.end()); asked.push_back(std::move(x)); }
        const auto opened = [&] { auto x = fresh(0, {asked[0], top, common}); while (x.at < common) x.go(e); e.snapshot(0, {}); return x; }; const auto after = [&](usize k) { e.snapshot(0, common); return Line{asked[k], top, common, common}; };
        std::vector<Line> good, v; good.push_back(opened()); good[0].upTo(e, n); for (usize k = 1; k < S; ++k) { good.push_back(after(k)); good[k].upTo(e, n); }
        v.push_back(opened()); v[0].upTo(e, some); for (usize k = 1; k < S; ++k) { e.seat(k); e.adopt(k - 1, 0, common); v.push_back(after(k)); v[k].upTo(e, some); } turns(v); for (usize k = 0; k < S; ++k) judge(std::format("place {}", k), v[k], good[k]);
    }
    {
        std::println("{} drafts, a new start and a way back", top); const auto &p = texts[0], &q = texts[1]; const auto opened = [&] { auto x = fresh(0, {p, top}); while (x.at < p.size()) x.go(e); e.snapshot(1, {}); return x; }; const auto back = [&](const Line& x) { e.seat(0); e.snapshot(1, p.size()); return Line{p, top, 0, p.size(), {x.told.front()}}; };
        auto x = opened(); x.upTo(e, n); auto good = back(x); good.upTo(e, n); auto y = opened(); y.upTo(e, some); auto z = fresh(1, {q, top}); z.upTo(e, some); z = fresh(1, {q, top}); e.seat(0); y.upTo(e, n); judge("place 0, another one starts again", y, x);
        e.seat(1); z.upTo(e, some); auto w = back(y); w.upTo(e, some); e.seat(1); z.upTo(e, n); e.seat(0); w.upTo(e, n); judge("place 0, back to its snapshot", w, good); judge("place 1, started again", z, alone[top][1]);
    }
    if (bad > 0 && !e.forgetful) { std::println("{} cases differ", bad); return 1; }
    if (empty > 0 || (few(a) > 0 && accepted == 0)) { std::println("nothing can be concluded: {} empty cases, {} drafts proposed, {} accepted", empty, proposed, accepted); return 2; }
    if (e.forgetful) { std::println("{}", bad > 0 ? std::format("the fault put in `seat` is seen: {} cases differ", bad) : "the fault put in `seat` is NOT seen: this trial proves nothing"); return bad > 0 ? 1 : 2; }
    std::println("every conversation gives what it gives alone"); return 0;
}

/// Whole trial in one load: accuracy (CPU reference), speculation, prefix reuse, speeds.
void suite(const Args& a, const Gguf& g, const Loader& load) {
    const Tokenizer t(g); const usize layers = a.n("layers", 40); const auto ids = prompt(t, "The capital of France is", false); const auto rl = reference::logits(g, reference::streams(g, ids, layers)); const auto e = load(8192, 2048, a.n("layers", ALL)); Session s(*e, 0); const auto first = e->step(ids, 1); const std::vector<float> l(first.begin(), first.end()); e->reset();
    std::println("1. logits GPU/CPU: gap {}; {} / {}", sci(gap(l, rl)), one(t, argmax(l)), one(t, argmax(rl)));
    const auto q = t.encode("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Explique en cinq phrases pourquoi le ciel est bleu, puis écris une fonction Rust qui calcule la suite de Fibonacci.[/INST]", true); const auto tps = [](const Stats& st) { return static_cast<double>(st.gen) / st.genS; };
    const auto run = [&](std::span<const u32> p, usize n, u32 eos, Profile* pr, std::vector<u32>& o) { o.clear(); return s.run(p, n, {}, eos, pr, [&](u32 i) { o.push_back(i); return true; }); };
    std::vector<u32> whole, base, o; s.sieve = false; auto st = run(q, 200, t.eos, nullptr, whole); std::println("2. whole head, no draft: {:.2f} t/s", tps(st)); s.sieve = true;
    for (usize nd = 0; nd <= 3; ++nd) { s.drafts = nd; e->reset(); st = run(q, 200, t.eos, nullptr, o); if (nd == 0) { std::println("{}\n2. filtered head, same text as the whole head: {}", t.text(o), o == whole); base = o; } const auto same = std::ranges::mismatch(o, base).in1 - o.begin(); std::println("2. drafts {}: {:.2f} t/s, accepted {}/{}, same as plain generation on {}/{} tokens", nd, tps(st), st.accepted, st.drafted, same, base.size()); }
    st = run(q, 60, t.eos, nullptr, o); std::println("   filtered head: {} positions, computed again in full: {}", s.filtered[0], s.filtered[1]); std::println("3. reuse: {} tokens reused out of {}, same continuation: {}", st.reused, st.prompt, std::ranges::equal(o, std::span(base).first(std::min(o.size(), base.size()))));
    for (const usize n : {usize{512}, usize{4096}}) { const auto p = randomTokens(n); s.drafts = 0; Profile pr; st = run(p, 48, ~0u, &pr, o); std::println("4. context {}: reading {:.0f} t/s, plain generation {:.2f} t/s", n, static_cast<double>(n) / st.promptS, tps(st)); sorted(pr, [&](std::string_view k, double u) { std::println("     {:<12} {:.2f} ms", k, u / 1000. / static_cast<double>(st.gen - 1)); }); }
}

/// Levels given as "routes,norms,timings,words,units=8,state=0,indexer=3,latent=20".
int run(int argc, char** argv) {
    const Args a(argc, argv); const auto& c = a.cmd; if (c == "experts") return bench::experts(), 0; if (c == "gemm") return bench::gemm(a.n("rows", 21504), a.n("cols", 3072)), 0; if (c == "micro") return bench::dense(a.n("rows", 21504), a.n("cols", 3072)), 0;
    const std::string usage = "halo-mistral <ui|serve|gen|bench|suite|chat|tokens|check|ref|truth|probes|meaning|galaxy|districts|memories|pillars|lab|head|parity|batch-parity|batch-rate|plan|match|...> [--model f.gguf] [--mode exact|q8] [--ctx n] [--ub n] [--layers n]\n             [--text ...] [--prompt n] [--n n] [--mtp 0..4, 0..15 with Muse Glimmer] [--draft layer.gguf] [--sureness x] [--prof 1] [--reading 1] [--temp x] [--min-p x] [--seed n]\n             serve: [--seats 1..8]\n             places: [--seats 2..8] [--mtp 0..3] [--n cycles] [--file text] [--forget 1]\n             serve and ui, with Qwen3.8, Nano or Muse Glimmer: [--mmproj images.gguf] [--image-tokens 256..4096]\n             image: --mmproj images.gguf --file image.png [--out seen.f32] [--pixels read.rgb]\n             serve and ui: [--port 8090] [--temp x] [--top-p x] [--top-k n] [--min-p x] [--seed n] [--think on|off]"; const std::string known[] = {"check", "ref", "gen", "bench", "serve", "suite", "chat", "sieve", "filter", "tokens", "ui", "digests", "texts", "template", "drafts", "streams", "parity", "batch-parity", "batch-rate", "truth", "plan", "match", "probes", "meaning", "galaxy", "districts", "memories", "pillars", "lab", "head", "cycles", "places", "image"};
    if (!std::ranges::contains(known, c)) { std::println("{}", usage); return 0; }
    const Loader load{a, a.s("model", usualModel()), a.s("mode", "q8") == "exact" ? Mode::Exact : Mode::Q8, c != "check" || a.n("head", 1) == 1, a.n("mtp", c != "check") > 0};
    if (c == "image") {
        const usize most = a.n("image_tokens", 0); Gpu gpu; const auto t0 = Clock::now(); const auto sight = openSight(gpu, a.s("mmproj"), Gguf::open(a.s("mmproj")).num("clip.vision.projection_dim"), most); Album album(sight->reading(0)); std::println(stderr, "{}: {:.2f} GiB in {:.1f} s", gpu.name, static_cast<double>(gpu.used) / (1ull << 30), since(t0));
        const auto file = readFile(a.s("file")); const auto b = bytesOf(std::span<const char>(file)); const auto p = album.open(b); double best = 1e9; for (usize i = 0; i < std::max<usize>(a.n("passes", 1), 1); ++i) { const auto t = Clock::now(); sight->look(*p); best = std::min(best, since(t)); }
        const auto save = [](const std::string& f, std::span<const u8> x) { if (!f.empty()) std::ofstream(f, std::ios::binary).write(reinterpret_cast<const char*>(x.data()), static_cast<std::streamsize>(x.size())); }; save(a.s("out"), bytesOf(p->seen)); save(a.s("pixels"), sight->pixels(b));
        std::println("{} rows of {} squares, {} tokens, seen in {:.3f} s", p->rows, p->cols, p->tokens.size(), best); return 0;
    }
    const auto demo = a.s("demo") == "0" ? std::string() : a.s("demo"); // 1, or the architecture it copies
    ensure(!load.model.empty() || (c == "ui" && !demo.empty()), "no model: give --model file.gguf, or set HALO_MODEL");
    const auto think = a.s("think", "on"); ensure(think == "on" || think == "off", "--think {}: on or off expected", think); // what a request to the API gets when it does not say
    struct { std::string architecture; float temp = 0.7f, topP = 0.95f; usize topK = 0; } own;
    if (!load.model.empty()) { const auto g = Gguf::open(load.model); own.architecture = g.text("general.architecture"); if (own.architecture == "muse-glimmer") { const auto said = [&](const char* k, double x) { const auto n = std::format("general.sampling.{}", k); return g.get(n) ? g.real(n) : x; }; own.temp = static_cast<float>(said("temp", own.temp)); own.topP = static_cast<float>(said("top_p", own.topP)); own.topK = static_cast<usize>(said("top_k", 0)); } }
    const Defaults d{.sampling = {a.f("temp", own.temp), a.f("top_p", own.topP), a.f("min_p", 0), 0, a.n("top_k", own.topK)}, .seed = a.s("seed").empty() ? std::nullopt : std::optional<u64>(a.n("seed", 0)), .think = think == "on", .model = std::filesystem::path(load.model).filename().string()};
    if (c == "ui") return app::run({.model = load.model, .exact = load.mode == Mode::Exact, .ctx = a.n("ctx", 32768), .ub = a.n("ub", 2048), .layers = a.n("layers", ALL), .drafts = few(a, own.architecture), .draft = a.s("draft"), .eyes = a.s("mmproj"), .squares = a.n("image_tokens", 0), .port = static_cast<unsigned short>(a.n("port", 8090)), .uiPort = static_cast<unsigned short>(a.n("ui_port", 0)), .window = a.n("window", 1) == 1, .demo = !demo.empty(), .shape = demo == "1" ? "" : demo, .root = a.s("pages"), .temp = d.sampling.temp, .topP = d.sampling.topP, .minP = d.sampling.minP, .topK = d.sampling.topK, .seed = d.seed, .think = d.think});
    const auto g = Gguf::open(load.model); const auto tokenizer = [&] { return Tokenizer(g); };
    if (c == "tokens") { const auto t = tokenizer(); const auto v = t.encode(a.s("text", "L'été 2026 : 1234567 €, naïve façade !\n\n  fn main() {}"), true); std::println("{}\n{}", listOf(v), quoted(t.text(v))); }
    else if (c == "check") { if (a.n("each", 0) == 1) checkEach(a, g, load); else check(a, g, load); } else if (c == "filter") sieveCheck(a, load); else if (c == "sieve") bench::sieveStudy(g, a.s("states")); else if (c == "ref") { if (a.n("gpu", 0) == 1) engineScores(a, load); else referenceOnly(a, g); } else if (c == "suite") suite(a, g, load); else if (c == "gen" || c == "bench") generate(a, g, load); else if (c == "cycles") cycles(a, g, load); else if (c == "places") return places(a, g, load);
    else if (c == "chat") { const auto t = tokenizer(); const Chat ch(g, t); const auto r = ch.render(parseJson(a.s("json", R"({"messages":[{"role":"user","content":"Bonjour"}],"tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object"}}}]})"))); std::println("{}\n{}", r, listOf(t.encode(r, true))); }
    else if (c == "serve") { const auto t = tokenizer(); const Chat ch(g, t); Host host([&] { return open(a, load, 32768); }, few(a, g.text("general.architecture"))); host.ready(); auto own = d; own.id = idOf(g); serve(host, t, ch, static_cast<u16>(a.n("port", 8090)), own); }
    else if (c == "digests") digestsCommand(g, a.s("filter")); else if (c == "texts") textsCommand(tokenizer(), a.s("file")); else if (c == "template") { const auto t = tokenizer(); templateCommand(t, Chat(g, t), a.s("file")); }
    else if (c == "streams") {
        const auto t = tokenizer(); const auto all = controlTexts(t); const auto name = a.s("name", "capitale"); const auto i = std::ranges::find(all, name, &Control::name); ensure(i != all.end(), "unknown text: {}", name); auto ids = i->ids; ids.resize(std::min(ids.size(), a.n("n", ALL))); std::vector<usize> lots; for (const auto& x : split(a.s("batches", "2048"), ",")) lots.push_back(std::stoull(x));
        const auto e = load(a.n("ctx", 8192), a.n("ub", 2048), a.n("layers", ALL)); e->look(levelsOf(a.s("probes"))); streamsCommand(*e, ids, lots, a.s("out"));
    } else if (c == "districts") { const auto t = tokenizer(); const auto e = open(a, load, 4096); districtsCommand(*e, t);
    } else if (c == "memories" || c == "pillars" || c == "lab") { const auto t = tokenizer(); const Chat ch(g, t); const auto e = load(4096, 2048, a.n("layers", ALL)); const auto save = [&](const char* what) { return [&, what](const std::string& s) { std::fflush(stdout); if (const auto to = a.s("out"); !to.empty()) std::ofstream(to + "-" + what + ".json", std::ios::binary) << s; }; }; if (c != "pillars") memoriesCommand(*e, t, ch, save("memories")); if (c != "memories") pillarsCommand(*e, t, ch, save("pillars"));
    } else if (c == "galaxy") { const auto t = tokenizer(); const auto e = open(a, load, 4096); std::vector<usize> blocks; for (const auto& x : split(a.s("blocks"), ",")) if (!x.empty()) blocks.push_back(std::stoull(x)); galaxyCommand(*e, t, blocks, a.n("dust", 4096));
    } else if (c == "parity") { const auto t = tokenizer(); const auto e = load(a.n("ctx", 8192), a.n("ub", 2048), a.n("layers", ALL)); Session s(*e, a.n("mtp", 1) > 0 ? 3 : 0); e->look(levelsOf(a.s("probes"))); std::optional<Control> more;
        if (const auto f = a.s("file"); !f.empty()) { const auto b = readFile(f); const usize from = a.n("from", 0), many = std::min(a.n("count", ALL), b.size() / 4 - std::min(from, b.size() / 4)); ensure(many > 0, "no token in {}", f); std::vector<u32> ids(many); std::memcpy(ids.data(), b.data() + from * 4, many * 4); more = Control{"file", ids, ~0u}; }
        parityCommand(s, t, a.s("out", "parity.json"), a.s("only"), a.n("n", 200), a.n("max", ALL), more); }
    else if (c == "batch-rate") { const auto t = tokenizer(); const auto m = open(a, load, 16384, 4); batchRateCommand(*m, t, a.n("n", 96), a.n("prompt", 0), few(a), readFile(a.s("file", "README.md"))); }
    else if (c == "batch-parity") { const auto t = tokenizer(); const auto m = open(a, load, 8192, 4); if (auto* x = dynamic_cast<Nano*>(m.get())) x->forgetful = a.n("forget", 0) == 1; batchParityCommand(*m, t, a.n("n", 16), m->drafts() > 0); }
    else if (c == "drafts") { const auto m = open(a, load); auto* e = dynamic_cast<Muse*>(m.get()); ensure(e != nullptr && e->drafts() > 0, "drafts: Muse Glimmer and its --draft expected"); draftsCommand(*e, a.s("ref"), a.s("seen"), a.s("out", "drafts.json"), a.n("every", 16)); }
    else if (c == "plan") planCommand(open(a, load)->plan());
    else if (c == "match") { const auto t = tokenizer(); const auto m = open(a, load); if (const auto to = a.s("experts"); !to.empty()) choicesCommand(*m, a.s("ref"), to); else matchCommand(*m, t, a.s("ref"), a.f("loose", 0.001f), a.n("detail", 0) == 1); }
    else if (c == "truth") { const auto t = tokenizer(); const auto e = load(4096, 2048, a.n("layers", ALL)); truthCommand(*e, t); }
    else if (c == "probes") { const auto t = tokenizer(); const auto e = open(a, load, 8192); Session s(*e, few(a, e->plan().architecture)); probesCommand(s, t, a.n("n", 64), a.n("passes", 5)); }
    else if (c == "head") { const auto t = tokenizer(); const auto e = load(4096, 2048, a.n("layers", ALL)); Session s(*e, 0); headCommand(s, t, a.n("n", 60), a.n("passes", 5)); }
    else if (c == "meaning") {
        const auto t = tokenizer(); const auto e = open(a, load, 4096); std::vector<usize> blocks; for (const auto& x : split(a.s("blocks", "18"), ",")) blocks.push_back(std::stoull(x)); std::vector<float> k; for (const auto& x : split(a.s("strengths", "1,2"), ",")) k.push_back(std::stof(x)); senseCommand(*e, t, split(a.s("before", "The word: "), "|"), blocks, k, a.n("n", 60), a.s("question", "Describe a forest in two sentences."));
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8); _setmode(_fileno(stdout), _O_BINARY); _setmode(_fileno(stderr), _O_BINARY);
#endif
    try { return run(argc, argv); } catch (const std::exception& e) { std::fflush(stdout); std::println(stderr, "Error: {}", e.what()); return 1; }
}
