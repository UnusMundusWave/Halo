// Author: UnusMundusWave
//
// Halo — parity: prints tokens, scores and digests in the same form as the original engine, so that two files can be compared byte for byte.
module;
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module halo.parity;
import halo.util;
import halo.gguf;
import halo.quant;
import halo.json;
import halo.tokenizer;
import halo.chat;
import halo.model;
import halo.nano;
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
inline void streamsCommand(Nano& e, std::span<const u32> ids, std::span<const usize> lots, const std::string& out) {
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
            const u32 x = i == 0 ? ids[lim] : base[i - 1]; const auto v = e.step({&x, 1}, 1); std::vector<u32> o(Nano::VOCAB); std::iota(o.begin(), o.end(), 0u); const auto better = [&](u32 a, u32 b) { return v[a] > v[b] || (v[a] == v[b] && a < b); }; std::ranges::partial_sort(o, o.begin() + 8, better); o.resize(8);
            std::string z; for (const u32 j : o) z += (z.empty() ? "" : ",") + std::format("{:.6f}", v[j]); l += std::format("{}[\"{:016x}\",{},[{}]]", i ? "," : "", hash64(bytesOf(v.first(Nano::VOCAB))), listOf(o, ","), z); ensure(argmax(v) == o[0], "argmax");
        }
        f << ",\n \"logits\":[" << l << "]}" << std::flush;
    }
    f << "\n]\n";
}

inline void batchParityCommand(Model& e, const Tokenizer& t, usize n, bool withDraft) {
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };
    ensure(e.batchSeats() >= 4, "model needs at least 4 batched seats (got {})", e.batchSeats());
    const usize vocab = e.plan().words, steps = std::max<usize>(n, withDraft ? 12 : 1);
    const std::vector<std::vector<u32>> prompts{
        t.encode("The capital of France is", true),
        randomTokens(2100),
        t.encode("Write a short C++23 function that reverses a vector in place.", true),
        randomTokens(e.context() > 8300 + steps + 32 ? 8300 : 128),
    };
    for (usize k = 0; k < 4; ++k) ensure(!prompts[k].empty() && prompts[k].size() + steps + 16 < e.context(), "prompt {} does not fit context {}", k, e.context());
    const auto prefill = [&](usize seatId, const std::vector<u32>& p) {
        e.seat(seatId); e.reset(); e.margin.reset();
        for (usize i = 0; i < p.size(); i += e.batch()) {
            const usize c = std::min(e.batch(), p.size() - i);
            e.step(std::span(p).subspan(i, c), i + c == p.size() ? 1 : 0);
        }
    };
    std::vector<std::vector<u32>> refTok(4);
    std::vector<std::vector<std::vector<float>>> refLog(4);
    const auto logOf = [](std::span<const float> v) { const float high = std::ranges::max(v); double z = 0; for (const float a : v) z += std::exp(static_cast<double>(a) - high); const auto less = static_cast<float>(high + std::log(z)); std::vector<float> o(v.begin(), v.end()); for (auto& a : o) a -= less; return o; };
    const auto gapOf = [&](std::span<const float> v, const std::vector<float>& ref) { const auto a = logOf(v); const float low = std::ranges::max(ref) - 10; double g = 0; for (usize i = 0; i < ref.size(); ++i) if (ref[i] > low || a[i] > low) g = std::max(g, static_cast<double>(std::abs(a[i] - ref[i]))); return g; };
    for (usize k = 0; k < 4; ++k) {
        prefill(0, prompts[k]);
        const auto lg0 = e.logitsOf(0).first(vocab);
        refLog[k].push_back(logOf(lg0));
        refTok[k].push_back(argmax(lg0));
        for (usize s = 0; s < steps; ++s) {
            const u32 tok = refTok[k][s];
            e.step({&tok, 1}, 1);
            const auto lg = e.logitsOf(0).first(vocab);
            refLog[k].push_back(logOf(lg));
            refTok[k].push_back(argmax(lg));
        }
        std::println("ref[{}]: prompt {} tokens, first {}", k, prompts[k].size(), refTok[k][0]);
    }
    double own = 0; usize wrong = 0;
    for (usize k = 0; k < 4; ++k) {
        prefill(0, prompts[k]); for (usize s = 0; s + 4 <= steps; s += 4) { e.step(std::span(refTok[k]).subspan(s, 4), 4); for (usize j = 0; j < 4; ++j) { const auto lg = e.logitsOf(j).first(vocab); own = std::max(own, gapOf(lg, refLog[k][1 + s + j])); wrong += argmax(lg) != refTok[k][1 + s + j]; } }
    }
    std::println("one conversation, four words per step: log-probabilities within {:.2g}, {} words differ", own, wrong);
    usize mismatches = 0; const double limit = std::max(own * 2, 0.001);
    const auto runBatch = [&](const char* label, usize B, Profile* prof, bool partialExit) {
        std::vector<u32> cur(B);
        for (usize k = 0; k < B; ++k) {
            prefill(k, prompts[k]);
            const auto lg = e.logitsOf(0).first(vocab);
            ensure(gapOf(lg, refLog[k][0]) <= limit && argmax(lg) == refTok[k][0], "{}: prefill mismatch on seat {}", label, k);
            cur[k] = refTok[k][0];
        }
        usize tokMatch = 0, total = 0; double gap = 0, spent = 0;
        const usize half = n / 2;
        std::vector<usize> seats(B);
        std::iota(seats.begin(), seats.end(), 0);
        std::vector<u32> toks(B);
        for (usize s = 0; s < n; ++s) {
            if (partialExit && s == half && seats.size() == 4) seats = {0, 2, 3};
            toks.resize(seats.size());
            for (usize j = 0; j < seats.size(); ++j) toks[j] = cur[seats[j]];
            const auto t0 = Clock::now(); e.stepSeats(seats, toks, prof); spent += elapsed(t0);
            for (usize j = 0; j < seats.size(); ++j) {
                const usize k = seats[j];
                const auto lg = e.logitsOf(j).first(vocab);
                const double g = gapOf(lg, refLog[k][1 + s]);
                const u32 tok = argmax(lg);
                ++total;
                gap = std::max(gap, g); const bool alike = tok == refTok[k][1 + s]; tokMatch += alike; mismatches += !alike || g > limit;
                cur[k] = refTok[k][1 + s];
            }
        }
        const double agg = static_cast<double>(total) / std::max(spent, 1e-9);
        const double perSeat = agg / static_cast<double>(B);
        std::println("{}: log-probabilities within {:.2g}, same words {}/{}, {:.2f} tok/s total ({:.2f} tok/s/seat)", label, gap, tokMatch, total, agg, perSeat);
    };
    Profile prof4;
    runBatch("B=2", 2, nullptr, false);
    runBatch("B=4", 4, &prof4, false);
    runBatch("B=4->3", 4, nullptr, true);
    if (!prof4.empty()) {
        std::vector<std::pair<std::string_view, double>> v(prof4.begin(), prof4.end());
        std::ranges::sort(v, std::greater{}, &std::pair<std::string_view, double>::second);
        std::println("profile (B=4, {} steps):", n);
        for (const auto& [k, u] : v) std::println("  {:<12} {:.2f} ms/step", k, u / 1000. / static_cast<double>(n));
    }
    if (withDraft && e.drafts() > 0) {
        struct Trail { std::vector<u32> before, words, after; std::vector<std::vector<float>> logs; }; std::vector<Trail> alone(4), shared(4); constexpr usize TURNS = 10;
        const auto told = [&](Trail& x, usize i) { const auto lg = e.logitsOf(i).first(vocab); x.logs.push_back(logOf(lg)); x.words.push_back(argmax(lg)); };
        const auto opened = [&](Trail& x, usize place, usize k) { prefill(place, prompts[k]); x.words = {refTok[k][0]}; x.before = e.spec(refTok[k][0], std::min<usize>(2, e.drafts())); const usize a = x.before.size(); told(x, a); e.accept(x.before, a); };
        const auto closed = [&](Trail& x) { x.after = e.spec(x.words.back(), std::min<usize>(3, e.drafts())); told(x, 0); e.accept(x.after, 0); const u32 next = x.words.back(); e.step({&next, 1}, 1); told(x, 0); };
        for (usize k = 0; k < 4; ++k) { opened(alone[k], 0, k); for (usize s = 0; s < TURNS; ++s) { const u32 w = alone[k].words.back(); e.step({&w, 1}, 1); told(alone[k], 0); } closed(alone[k]); }
        const std::vector<usize> seats{3, 1, 0, 2}; for (usize k = 0; k < 4; ++k) opened(shared[k], k, k);
        for (usize s = 0; s < TURNS; ++s) { std::vector<u32> toks; for (const usize k : seats) toks.push_back(shared[k].words.back()); e.stepSeats(seats, toks); for (usize j = 0; j < 4; ++j) told(shared[seats[j]], j); }
        usize words = 0, count = 0, drafts = 0; double gap = 0; for (usize k = 0; k < 4; ++k) { e.seat(k); closed(shared[k]); const auto &x = shared[k], &y = alone[k]; for (usize i = 0; i < y.logs.size(); ++i) { gap = std::max(gap, gapOf(x.logs[i], y.logs[i])); words += x.words[i + 1] == y.words[i + 1]; ++count; } drafts += x.before == y.before && x.after == y.after; }
        std::println("drafts, {} steps together, drafts again: log-probabilities within {:.2g}, same words {}/{}, same drafts in {} conversations of 4", TURNS, gap, words, count, drafts); mismatches += count - words + 4 - drafts + (gap > limit);
    }
    if (withDraft && e.sharedDrafts()) {
        struct Round { u32 word; std::vector<u32> drafts; usize kept; std::vector<std::vector<float>> logs; }; std::vector<std::vector<Round>> told(4); std::vector<u32> next(4); usize wide = 0;
        for (usize k = 0; k < 4; ++k) { prefill(k, prompts[k]); next[k] = refTok[k][0]; } const std::vector<std::vector<usize>> groups{{0, 1, 2, 3}, {3, 1, 0, 2}, {2, 0}, {0, 2}, {1}, {3}, {1, 3, 2}, {2}, {2, 1, 3}, {0, 1, 2, 3}, {1, 3}, {2}, {0}, {1}, {3, 2, 1, 0}, {0}};
        for (usize r = 0; r < 4 * groups.size(); ++r) {
            const auto& on = groups[r % groups.size()]; std::vector<u32> words; for (const usize k : on) words.push_back(next[k]); std::vector<usize> most; for (usize j = 0; j < on.size(); ++j) most.push_back((r + 2 * j) % 5 == 4 ? 0 : 3); std::vector<std::vector<u32>> d; if (on.size() > 1) d = e.specSeats(on, words, most); else { e.seat(on[0]); d.push_back(e.spec(words[0], std::min<usize>(3, e.drafts()))); } std::vector<usize> kept; usize row = 0;
            for (usize j = 0; j < on.size(); ++j) { Round x{words[j], d[j], on.size() > 1 ? (r / 2 + j) % (d[j].size() + 1) : d[j].size(), {}}; for (usize i = 0; i <= d[j].size(); ++i) x.logs.push_back(logOf(e.logitsOf(row + i).first(vocab))); kept.push_back(x.kept); next[on[j]] = argmax(e.logitsOf(row + x.kept).first(vocab)); row += d[j].size() + 1; told[on[j]].push_back(std::move(x)); } wide = std::max(wide, row); if (on.size() > 1) e.acceptSeats(kept); else e.accept(d[0], kept[0]);
        }
        usize alike = 0, words = 0, drafts = 0, count = 0, moved = 0; double gap = 0, self = 0;
        for (usize k = 0; k < 4; ++k) {
            std::vector<u32> text; std::vector<std::vector<float>> once; double here = 0, mine = 0; prefill(0, prompts[k]);
            for (const auto& x : told[k]) {
                std::vector<u32> d; if (x.drafts.empty()) e.step({&x.word, 1}, 1); else d = e.spec(x.word, x.drafts.size()); drafts += d == x.drafts; ++count; if (d != x.drafts) { std::println("  conversation {}: other drafts, {} together and {} alone", k, listOf(x.drafts), listOf(d)); break; }
                for (usize i = 0; i < x.logs.size(); ++i) { const auto lg = e.logitsOf(i).first(vocab); here = std::max(here, gapOf(lg, x.logs[i])); alike += argmax(lg) == argmax(x.logs[i]); ++words; if (i <= x.kept) once.push_back(logOf(lg)); } if (!d.empty()) e.accept(d, x.kept); text.push_back(x.word); text.insert(text.end(), d.begin(), d.begin() + static_cast<std::ptrdiff_t>(x.kept));
            }
            for (const usize size : {usize{1}, usize{4}}) { prefill(0, prompts[k]); for (usize i = 0; i + size <= text.size(); i += size) { e.step(std::span(text).subspan(i, size), size); for (usize j = 0; j < size; ++j) { const auto lg = e.logitsOf(j).first(vocab); mine = std::max(mine, gapOf(lg, once[i + j])); moved += argmax(lg) != argmax(once[i + j]); } } }
            std::println("  conversation {}, {} words: within {:.2g} of what it gives alone, itself within {:.2g} when its steps change", k, text.size(), here, mine); gap = std::max(gap, here); self = std::max(self, mine);
        }
        std::println("drafts written together, {} words per step at most: log-probabilities within {:.2g} ({:.2g} alone), same words {}/{} ({} differ alone), same drafts {}/{}", wide, gap, self, alike, words, moved, drafts, count); mismatches += words - alike + count - drafts + (gap > std::max(limit, 2 * self));
    }
    ensure(mismatches == 0, "batch-parity: {} words or probabilities differ from those of a conversation alone", mismatches);
}

inline void batchRateCommand(Model& e, const Tokenizer& t, usize n, usize before, usize drafts, const std::string& page) {
    using Clock = std::chrono::steady_clock; const auto since = [](Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
    const auto median = [](std::vector<double> v) { if (v.empty()) return 0.; std::ranges::nth_element(v, v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2)); return v[v.size() / 2]; };
    const std::array<std::string, 4> asks{"Explique en vingt phrases pourquoi le ciel est bleu le jour, rouge le soir et noir la nuit.", "Write a complete C++23 LRU cache class with comments, then its unit tests.", "Donne la liste numérotée des 60 plus grands objets du système solaire, un par ligne, avec le diamètre en kilomètres.", "Write a long story about a lighthouse keeper who finds a letter in a bottle."};
    std::vector<std::vector<u32>> asked; for (usize k = 0; k < asks.size(); ++k) { std::string read; for (usize i = 1500 * k; read.size() < before * 4; ++i) read += page[i % page.size()]; asked.push_back(t.encode("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]" + read + "\n\n" + asks[k] + "[/INST]", true)); }
    const auto words = randomTokens(4096); const auto read = [&](usize k) { e.seat(k); e.reset(); e.margin.reset(); const auto& p = asked[k]; for (usize i = 0; i < p.size(); i += e.batch()) e.step(std::span(p).subspan(i, std::min(e.batch(), p.size() - i)), i + e.batch() >= p.size()); };
    const auto sum = [](const Profile& p) { double s = 0; for (const auto& [k, v] : p) s += v / 1e3; return s; };
    const auto detail = [&](const Profile& p, double steps) { std::vector<std::pair<std::string_view, double>> v(p.begin(), p.end()); std::ranges::sort(v, std::greater{}, &std::pair<std::string_view, double>::second); std::string l; for (const auto& [k, u] : v) l += std::format(" {}={:.2f}", k, u / 1e3 / steps); std::println("     {}", l); std::fflush(stdout); };
    read(0); constexpr std::array<usize, 5> SIZES{1, 2, 3, 4, 8}; constexpr usize ROUNDS = 10; usize w = 0; std::println("{} tokens read, then random words", asked[0].size());
    for (const bool whole : {false, true}) {
        std::array<std::vector<double>, 5> wall, gpu; std::array<Profile, 5> parts; const auto one = [&](usize i, Profile* p) { w = (w + SIZES[i]) % 4000; const auto t0 = Clock::now(); e.step(std::span(words).subspan(w, SIZES[i]), std::min<usize>(SIZES[i], 4), p); return since(t0); };
        if (!whole) e.margin = 0.f; else e.margin.reset(); for (usize r = 0; r < ROUNDS; ++r) for (usize i = 0; i < SIZES.size(); ++i) { const double x = one(i, nullptr); if (r) wall[i].push_back(x); Profile p; one(i, &p); if (r) { gpu[i].push_back(sum(p)); for (const auto& [k, v] : p) parts[i][k] += v; } }
        for (usize i = 0; i < SIZES.size(); ++i) { std::println("  step of {}, {} head: {:.2f} ms, GPU {:.2f}", SIZES[i], whole ? "whole" : "filtered", median(wall[i]), median(gpu[i])); if (SIZES[i] == 1 || SIZES[i] == 4 || whole) detail(parts[i], ROUNDS - 1); }
    }
    if (e.drafts() > 0) { e.margin = 0.f; for (usize nd = 1; nd <= std::min<usize>(e.drafts(), 3); ++nd) { std::vector<double> wall, gpu; Profile parts; for (usize r = 0; r < 2 * ROUNDS; ++r) { w = (w + 1) % 4000; Profile p; const bool look = r % 2; const auto t0 = Clock::now(); const auto d = e.spec(words[w], nd, look ? &p : nullptr); const double x = since(t0); e.accept(d, 0); if (r < 2) continue; if (!look) wall.push_back(x); else { gpu.push_back(sum(p)); for (const auto& [k, v] : p) parts[k] += v; } } std::println("  {} drafts and their check: {:.2f} ms, GPU {:.2f}", nd, median(wall), median(gpu)); detail(parts, ROUNDS - 1); } e.margin.reset(); }
    const usize S = std::min<usize>(e.seats(), 4); if (S < 2) return; read(1); std::vector<double> moves; for (usize i = 0; i < 100; ++i) { const auto t0 = Clock::now(); e.seat(i % 2); moves.push_back(since(t0)); } std::println("  change of conversation: {:.3f} ms", median(moves));
    Session s(e, drafts); const auto rate = [&](usize B, bool together, usize nd, float temp) {
        s.drafts = nd; std::vector<std::unique_ptr<Session::Turn>> turns; std::vector<Session::Turn*> all; for (usize k = 0; k < B; ++k) { turns.push_back(s.begin(asked[k], n, {.temp = temp, .topP = 0.95f, .seed = k + 1}, ~0u, nullptr, [](u32) { return true; })); all.push_back(turns.back().get()); while (!all[k]->writing) s.go(*all[k]); }
        const auto t0 = Clock::now(); if (together) while (std::ranges::any_of(s.goBatch(all), [](bool x) { return x; })) {} else for (bool on = true; on;) { on = false; for (auto* x : all) { const auto t1 = Clock::now(); bool more = !x->over; while (more && since(t1) < 250) more = s.go(*x); on |= more; } }
        const double ms = since(t0); usize total = 0, given = 0, taken = 0; for (const auto* x : all) { total += x->stats.gen; given += x->stats.drafted; taken += x->stats.accepted; } std::println("  {} conversations {}, {} drafts, temperature {}: {:.1f} t/s in all, accepted {}/{}", B, together ? "together" : "in turn", nd, temp, static_cast<double>(total) / ms * 1e3, taken, given); std::fflush(stdout);
    };
    const auto drafting = [&](usize B, usize nd, float temp) {
        std::vector<std::unique_ptr<Session::Turn>> turns; std::vector<usize> seats; std::vector<Rng> dice; const Sampling how{.temp = temp, .topP = 0.95f}; for (usize k = 0; k < B; ++k) { turns.push_back(s.begin(asked[k], n, {.temp = temp, .topP = 0.95f, .seed = k + 1}, ~0u, nullptr, [](u32) { return true; })); while (!turns[k]->writing) s.go(*turns[k]); seats.push_back(turns[k]->seat); dice.emplace_back(k + 1); }
        e.margin.reset(); usize total = 0, given = 0, taken = 0, steps = 0; Profile parts; const auto t0 = Clock::now(); while (total < B * n) {
            std::vector<u32> next; for (const auto& t : turns) next.push_back(t->next); const auto d = e.specSeats(seats, next, std::vector<usize>(B, nd), steps % 4 == 3 ? &parts : nullptr); ++steps; std::vector<usize> kept; usize row = 0;
            for (usize k = 0; k < B; ++k) { auto& t = *turns[k]; usize a = 0; u32 fresh = sample(e.logitsOf(row), how, dice[k]); while (a < d[k].size() && fresh == d[k][a]) { ++a; fresh = sample(e.logitsOf(row + a), how, dice[k]); } t.hist.push_back(t.next); t.hist.insert(t.hist.end(), d[k].begin(), d[k].begin() + static_cast<std::ptrdiff_t>(a)); t.next = fresh; kept.push_back(a); row += d[k].size() + 1; given += d[k].size(); taken += a; total += a + 1; } e.acceptSeats(kept);
        }
        const double ms = since(t0); std::println("  {} conversations together, {} drafts at most, temperature {}: {:.1f} t/s in all, {:.2f} ms per step, accepted {}/{}", B, nd, temp, static_cast<double>(total) / ms * 1e3, ms / static_cast<double>(steps), taken, given); if (temp == 0) detail(parts, static_cast<double>(steps / 4)); for (const auto& t : turns) { t->max = 0; s.go(*t); }
    };
    for (const float temp : {0.f, 0.7f}) {
        if (drafts > 0) { rate(2, false, drafts, temp); rate(S, false, drafts, temp); } for (usize B = 2; B <= std::min(S, e.batchSeats()); ++B) rate(B, true, 0, temp);
        if (e.sharedDrafts()) for (usize B = 2; B <= std::min(S, e.batchSeats()); ++B) drafting(B, drafts, temp);
    }
}

} // namespace halo
