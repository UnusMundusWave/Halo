// Author: UnusMundusWave
//
// Halo — parity: prints tokens, scores and digests in the same form as the original engine, so that two files can be compared byte for byte.
module;
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <numeric>
#include <print>
#include <span>
#include <string>
#include <utility>
#include <vector>
export module halo.parity;
import halo.util;
import halo.gguf;
import halo.quant;
import halo.json;
import halo.tokenizer;
import halo.chat;
import halo.engine;
import halo.session;

export namespace halo {

inline std::string readFile(const std::string& f) { std::ifstream i(f, std::ios::binary); ensure(static_cast<bool>(i), "cannot read the file: {}", f); return {std::istreambuf_iterator<char>(i), {}}; }
inline std::string listOf(std::span<const u32> v, const char* sep = ", ") { std::string s = "["; for (usize i = 0; i < v.size(); ++i) { if (i) s += sep; s += std::to_string(v[i]); } return s + "]"; }
inline std::vector<std::string> split(const std::string& s, const std::string& sep) { std::vector<std::string> v; usize i = 0; for (usize e; (e = s.find(sep, i)) != s.npos; i = e + sep.size()) v.push_back(s.substr(i, e - i)); v.push_back(s.substr(i)); return v; }
/// Varied tokens: a repeated text only touches a few experts.
inline std::vector<u32> randomTokens(usize n) { u32 r = 7; std::vector<u32> v(n); for (auto& x : v) { r = r * 1664525u + 1013904223u; x = 1000 + (r >> 8) % 100000; } return v; }

inline void textsCommand(const Tokenizer& t, const std::string& file) { for (const auto& l : split(readFile(file), "\n%%\n")) std::println("{} {}", listOf(t.encode(l, false)), listOf(t.encode(l, true))); }
inline void templateCommand(const Tokenizer& t, const Chat& c, const std::string& file) { for (const auto& l : split(readFile(file), "\n")) if (!l.empty()) { const auto j = parseJson(l); std::string r; try { r = c.render(j); } catch (const Error&) { std::println("ERREUR"); continue; } std::println("{}\n{}", dump(r), listOf(t.encode(r, true))); } }

/// One line per tensor: where it is, then the hash of its bytes in every layout that the engine can use.
inline void digestsCommand(const Gguf& g, const std::string& filter) {
    std::vector<std::string> names; for (const auto& [n, _] : g.tensors) names.push_back(n); std::ranges::sort(names);
    const auto h = [](const Tile& p) { return mix64(hash64(p.w), hash64(p.s)); }; const auto fold = [](const std::vector<u64>& v) { return std::accumulate(v.begin(), v.end(), u64{0}, mix64); };
    for (const auto& n : names) {
        const auto& t = g.t(n); if (!n.contains(filter)) continue; const usize c = t.cols(), r = t.rows(); std::string ne; for (const u64 x : t.ne) ne += (ne.empty() ? "" : ", ") + std::to_string(x); auto l = std::format("{} {} [{}] {} {}", n, name(t.ty), ne, t.off, t.file);
        if (t.ty == Ty::Mxfp4) {
            const usize rows = t.ne[1], count = t.ne.size() > 2 ? t.ne[2] : 1; std::vector<u64> a(count), b(count);
            parallelFor(count, [&](usize e) { std::vector<u8> x(rows * t.rowBytes()); g.readAt(t, e * x.size(), x); a[e] = h(packMxfp4(x, c)); b[e] = h(packMxfp4Col(x, c)); }); l += std::format(" mxfp4={:016x} mxfp4_col={:016x}", fold(a), fold(b));
        } else if (c % 256 == 0 && r > 1) {
            for (const Fmt f : {Fmt::Bf16, Fmt::Fp8, Fmt::I8}) { std::vector<u64> a(ceilDiv(r, 64)); std::vector<u8> ok(a.size()); parallelFor(a.size(), [&](usize i) { const auto p = packTile(g.rows(t, i * 64, std::min<usize>(64, r - i * 64)), c, f); a[i] = h(p.first); ok[i] = p.second; }); l += std::format(" {}={:016x}/{}", name(f), fold(a), std::ranges::all_of(ok, [](u8 x) { return x != 0; }) ? 1 : 0); }
            if (c % 512 == 0 && r % 256 == 0) { std::vector<u64> a(r / 256); parallelFor(a.size(), [&](usize i) { a[i] = h(packI8Col(g.rows(t, i * 256, 256), c)); }); l += std::format(" i8_col={:016x}", fold(a)); }
            if (n == "output.weight") { std::vector<u64> a(r / 64); parallelFor(a.size(), [&](usize i) { const auto q = packI4(g.rows(t, i * 64, 64), c); a[i] = mix64(h(q.first), hash64({reinterpret_cast<const u8*>(q.second.data()), q.second.size() * 8})); }); l += std::format(" i4={:016x} mxfp4_f32={:016x}", fold(a), h(packTile(g.rows(t, 0, 64), c, Fmt::Mxfp4).first)); }
        } else l += std::format(" f32={:016x}", hash64(bytesOf(g.all(n))));
        std::println("{}", l);
    }
}

struct Control { std::string name; std::vector<u32> ids; u32 eos; };
/// The six control texts: those of `suite`, then a code and a long list.
inline std::vector<Control> controlTexts(const Tokenizer& t) {
    const auto bos = [&](const std::string& s, bool special) { std::vector<u32> v{t.bos}; const auto e = t.encode(s, special); v.insert(v.end(), e.begin(), e.end()); return v; };
    const auto inst = [&](const std::string& s) { return t.encode("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]" + s + "[/INST]", true); };
    return {{"capitale", bos("The capital of France is", false), t.eos}, {"ciel", inst("Explique en cinq phrases pourquoi le ciel est bleu, puis écris une fonction Rust qui calcule la suite de Fibonacci."), t.eos},
        {"code", bos("// A small LRU cache in C++23, header only.\n#pragma once\n#include <list>\n#include <unordered_map>\n#include <optional>\n\ntemplate <typename Key, typename Value>\nclass LruCache {\npublic:\n    explicit LruCache(std::size_t capacity) : capacity_(capacity) {}\n", true), t.eos},
        {"liste", inst("Donne la liste numérotée des 60 premières planètes, lunes et astéroïdes du système solaire par taille décroissante, un par ligne, avec le diamètre en kilomètres."), t.eos}, {"hasard512", randomTokens(512), ~0u}, {"hasard4096", randomTokens(4096), ~0u}};
}

/// Residual streams after the last loaded block and logits, one line of hashes per step. `watch` is called before each step.
inline void streamsCommand(Engine& e, std::span<const u32> ids, std::span<const usize> lots, const std::string& out) {
    e.reset(); usize p = 0, k = 0; std::ofstream f; if (!out.empty()) f.open(out, std::ios::binary);
    while (p < ids.size()) {
        const usize c = std::min(lots[std::min(k++, lots.size() - 1)], ids.size() - p); const auto l = e.step(ids.subspan(p, c), 1); const auto s = e.streams(c);
        std::println("{} {} streams={:016x} logits={:016x}", p, c, hash64(bytesOf(s)), hash64(bytesOf(l))); if (f.is_open()) f.write(reinterpret_cast<const char*>(s.data()), static_cast<std::streamsize>(s.size() * 4)); p += c;
    }
}

/// Greedy tokens of each text with 0 to 3 drafts, then the best logits of each position read by the whole head.
/// `more`: another text, given by its tokens.
inline void parityCommand(Session& s, const Tokenizer& t, const std::string& out, const std::string& only, usize n, usize max, const std::optional<Control>& more = {}) {
    std::ofstream f(out, std::ios::binary); f << "[\n"; bool first = true; const auto names = split(only, ","); const usize top = s.drafts > 0 ? 3 : 0; auto& e = s.e;
    auto texts = controlTexts(t); if (more) texts.push_back(*more); for (auto& [name, ids, eos] : texts) {
        if (!only.empty() && !std::ranges::contains(names, name)) continue; if (ids.size() > max) ids.resize(max); if (!first) f << ",\n"; first = false; f << std::format("{{\"nom\":\"{}\",\"prompt\":{}", name, listOf(ids, ",")); std::vector<u32> base;
        for (usize nd = 0; nd <= top; ++nd) {
            s.drafts = nd; s.forget(); e.reset(); s.filtered = {}; std::vector<u32> o; const auto st = s.run(ids, n, {}, eos, nullptr, [&](u32 i) { o.push_back(i); return true; }); const double lt = static_cast<double>(ids.size()) / st.promptS, gt = static_cast<double>(st.gen) / st.genS;
            f << std::format(",\n \"nd{}\":{{\"tokens\":{},\"proposes\":{},\"acceptes\":{},\"lecture_ts\":{:.2f},\"generation_ts\":{:.3f},\"filtre\":[{},{}]}}", nd, listOf(o, ","), st.drafted, st.accepted, lt, gt, s.filtered[0], s.filtered[1]);
            std::println("{} nd={}: {} tokens, {:.2f} t/s, reading {:.0f} t/s, accepted {}/{}, same as nd=0: {}", name, nd, o.size(), gt, lt, st.accepted, st.drafted, nd == 0 || o == base); std::fflush(stdout); if (nd == 0) base = o;
        }
        s.drafts = top; s.forget(); e.reset(); e.margin.reset(); const usize lim = ids.size() - 1; for (usize i = 0; i < lim; i += e.batch()) e.step(std::span(ids).subspan(i, std::min(e.batch(), lim - i)), 0); std::string l;
        for (usize i = 0; i < base.size(); ++i) {
            const u32 x = i == 0 ? ids[lim] : base[i - 1]; const auto v = e.step({&x, 1}, 1); std::vector<u32> o(Engine::VOCAB); std::iota(o.begin(), o.end(), 0u); const auto better = [&](u32 a, u32 b) { return v[a] > v[b] || (v[a] == v[b] && a < b); }; std::ranges::partial_sort(o, o.begin() + 8, better); o.resize(8);
            std::string z; for (const u32 j : o) z += (z.empty() ? "" : ",") + std::format("{:.6f}", v[j]); l += std::format("{}[\"{:016x}\",{},[{}]]", i ? "," : "", hash64(bytesOf(v.first(Engine::VOCAB))), listOf(o, ","), z); ensure(argmax(v) == o[0], "argmax");
        }
        f << ",\n \"logits\":[" << l << "]}" << std::flush;
    }
    f << "\n]\n";
}

} // namespace halo
