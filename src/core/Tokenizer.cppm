// Author: UnusMundusWave
//
// Halo — tokenizer: Tekken read from the GGUF: control tokens, Unicode splitting, BPE merges on bytes.
// The splitting expression is matched by hand; its alternatives are tried in the order of the original, which is:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2} |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
module;
#include <format>
#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
export module halo.tokenizer;
import halo.util;
import halo.gguf;

namespace halo {
struct ClassRun { u32 first; u8 bits; };
constexpr ClassRun classRuns[] = {
#include "UnicodeClasses.inc"
};
enum : u8 { Lu = 1, Lt = 2, Lm = 4, Lo = 8, Ll = 16, M = 32, N = 64, Space = 128, L = Lu | Lt | Lm | Lo | Ll, Upper = Lu | Lt | Lm | Lo | M, Lower = Ll | Lm | Lo | M };
struct ClassTable { std::vector<u8> t = std::vector<u8>(0x110000); ClassTable() { for (usize i = 0; i < std::size(classRuns); ++i) std::fill(t.begin() + classRuns[i].first, i + 1 < std::size(classRuns) ? t.begin() + classRuns[i + 1].first : t.end(), classRuns[i].bits); } };
u8 classOf(u32 c) { static const ClassTable t; return t.t[c]; }
struct Hash { using is_transparent = void; usize operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); } };
}

export namespace halo {

/// The control tokens around the reasoning, and those of a call of a tool: its name, then its arguments. None: the model has no such token.
struct Signs {
    static constexpr u32 NONE = ~0u; u32 think = NONE, thinkEnd = NONE, call = NONE, arguments = NONE, callEnd = NONE, turn = NONE;
    u32 header = NONE, end = NONE; std::array<u32, 4> straight{NONE, NONE, NONE, NONE};
};
enum class Tail : u8 { None, Open, Closed, Head };
inline Tail tailOf(std::span<const u32> prompt, const Signs& s) {
    if (s.header != Signs::NONE) { for (usize i = prompt.size(); i-- > 0;) if (prompt[i] == s.turn || prompt[i] == s.header) return prompt[i] == s.turn ? Tail::Head : Tail::None; return Tail::None; }
    for (usize i = prompt.size(), k = 0; i-- > 0 && k < 8; ++k) if (prompt[i] != Signs::NONE && (prompt[i] == s.think || prompt[i] == s.thinkEnd)) return prompt[i] == s.think ? Tail::Open : Tail::Closed; return Tail::None;
}
class Heads {
public:
    explicit Heads(Tail t = Tail::None) : head_(t == Tail::Head) {}
    bool push(u32 i, std::string_view piece, bool control, const Signs& s) {
        if (s.header == Signs::NONE) return false; if (i == s.turn) { head_ = true; said_.clear(); return true; } if (i == s.end) return true;
        if (i == s.header) { head_ = false; const auto p = said_.find("to="); to = p == said_.npos ? "" : said_.substr(p + 3); to.erase(std::min(to.find_first_of(" \t\r\n"), to.size())); said_.clear(); return true; }
        if (head_ && !control) said_ += piece; return head_;
    }
    bool inner() const { return to == "self"; }
    bool tool() const { return !to.empty() && to != "self" && to != "user" && to != "commentary"; }
    std::string to;
private:
    bool head_; std::string said_;
};

class Tokenizer {
public:
    u32 eos = 0, bos = 0; Signs signs; std::vector<bool> control;

    explicit Tokenizer(const Gguf& g) {
        // printable stand-ins of the 256 bytes, as GPT-2 writes them
        std::unordered_map<u32, u8> dec; u32 k = 0; for (u32 b = 0; b < 256; ++b) { const bool same = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255); dec[same ? b : 255 + ++k] = static_cast<u8>(b); }
        const auto raw = [&](std::string_view s) { std::string o; bool ok, cut; for (usize i = 0; i < s.size();) { const usize n = utf8Step(s, i, ok, cut); const auto d = dec.find(decode(s, i, n)); if (d != dec.end()) o += static_cast<char>(d->second); else o.append(s, i, n); i += n; } return o; };
        const auto arr = [&](const char* key) -> const Array& { const auto* v = g.get(key); ensure(v && v->a(), "{}", key); return *v->a(); };
        const auto& ts = arr("tokenizer.ggml.tokens"); const auto& ty = arr("tokenizer.ggml.token_type"); id_.reserve(ts.size());
        for (u32 i = 0; i < ts.size(); ++i) {
            const std::string s = ts[i].s() ? *ts[i].s() : std::string{}; const auto kind = ty[i].u(); const bool c = kind == 3u || kind == 4u; control.push_back(c);
            if (c) { special_[s] = i; bytes_.push_back(s); longest_ = std::max(longest_, s.size()); if (!s.empty()) starts_[static_cast<u8>(s[0])] = true; } else { auto b = raw(s); id_[b] = i; bytes_.push_back(std::move(b)); }
        }
        const auto& merges = arr("tokenizer.ggml.merges"); rank_.reserve(merges.size());
        for (u32 r = 0; r < merges.size(); ++r) {
            ensure(merges[r].s() != nullptr, "fusion"); const std::string_view s = *merges[r].s(); const auto sp = s.find(' '); ensure(sp != s.npos, "fusion"); const auto a = raw(s.substr(0, sp)), b = raw(s.substr(sp + 1));
            const auto x = id_.find(a), y = id_.find(b), z = id_.find(a + b); if (x != id_.end() && y != id_.end() && z != id_.end()) rank_.try_emplace(pair(x->second, y->second), Merge{r, z->second});
        }
        for (u32 b = 0; b < 256; ++b) { const auto i = id_.find(std::string(1, static_cast<char>(b))); single_[b] = i == id_.end() ? none : i->second; }
        if (const auto pre = g.text("tokenizer.ggml.pre"); pre == "gpt-2") cut_ = Cut::Gpt2; else if (pre == "qwen35") cut_ = Cut::Qwen; else if (pre == "inkling2") cut_ = Cut::Muse;
        const auto sign = [&](std::string_view a, std::string_view b) { for (const auto x : {a, b}) if (const auto i = special_.find(x); i != special_.end()) return i->second; return Signs::NONE; };
        signs = {sign("[THINK]", "<think>"), sign("[/THINK]", "</think>"), sign("[TOOL_CALLS]", "<tool_call>"), sign("[ARGS]", "[ARGS]"), sign("</tool_call>", "</tool_call>"), sign("<|im_start|>", "<|start|>"), sign("<|message|>", "<|message|>"), sign("<|eom|>", "<|eom|>"), {Signs::NONE, Signs::NONE, Signs::NONE, Signs::NONE}};
        eos = static_cast<u32>(g.num("tokenizer.ggml.eos_token_id")); bos = static_cast<u32>(g.num("tokenizer.ggml.bos_token_id"));
        if (const auto i = special_.find("<|eot|>"); cut_ == Cut::Muse && i != special_.end()) eos = i->second;
        if (signs.header != Signs::NONE) { auto v = encode(" to=user", false); v.push_back(signs.header); if (v.size() <= signs.straight.size()) std::ranges::copy(v, signs.straight.begin()); }
    }
    /// `special`: recognise the control tokens (chat template); false for text that comes from a user. `s` must be UTF-8.
    std::vector<u32> encode(std::string_view s, bool special) const {
        std::vector<u32> o; if (!special) { plain(s, o); return o; }
        usize p = 0;
        for (usize i = 0; i < s.size();) {
            u32 t = none; usize n = 0; if (starts_[static_cast<u8>(s[i])]) for (usize k = std::min(longest_, s.size() - i); k > 0; --k) if (const auto f = special_.find(s.substr(i, k)); f != special_.end()) { t = f->second; n = k; break; }
            if (t == none) { ++i; continue; }
            plain(s.substr(p, i - p), o); o.push_back(t); i += n; p = i;
        }
        plain(s.substr(p), o); return o;
    }
    std::string_view piece(u32 i) const { return bytes_[i]; }
    std::string text(std::span<const u32> t) const { std::string s; for (const u32 i : t) s += piece(i); return utf8Lossy(s); }
    usize size() const { return bytes_.size(); }

private:
    struct Merge { u32 rank, to; };
    static constexpr u32 none = 0xFFFFFFFF;
    std::unordered_map<std::string, u32, Hash, std::equal_to<>> id_, special_; std::vector<std::string> bytes_; std::unordered_map<u64, Merge> rank_; usize longest_ = 0; enum class Cut { Mistral, Gpt2, Qwen, Muse } cut_ = Cut::Mistral; bool starts_[256] = {}; u32 single_[256];

    static u64 pair(u32 a, u32 b) { return static_cast<u64>(a) << 32 | b; }
    static u32 decode(std::string_view s, usize i, usize n) { const auto at = [&](usize k) { return static_cast<u32>(static_cast<u8>(s[i + k])); }; switch (n) { case 1: return at(0); case 2: return (at(0) & 31) << 6 | (at(1) & 63); case 3: return (at(0) & 15) << 12 | (at(1) & 63) << 6 | (at(2) & 63); default: return (at(0) & 7) << 18 | (at(1) & 63) << 12 | (at(2) & 63) << 6 | (at(3) & 63); } }

    void bpe(std::string_view w, std::vector<u32>& out) const {
        if (const auto i = id_.find(w); i != id_.end()) { out.push_back(i->second); return; }
        std::vector<u32> p; p.reserve(w.size()); for (const char c : w) if (const u32 i = single_[static_cast<u8>(c)]; i != none) p.push_back(i);
        for (;;) {
            u32 best = none, to = 0; usize at = 0;
            for (usize i = 0; i + 1 < p.size(); ++i) if (const auto r = rank_.find(pair(p[i], p[i + 1])); r != rank_.end() && r->second.rank < best) { best = r->second.rank; to = r->second.to; at = i; }
            if (best == none) break;
            p[at] = to; p.erase(p.begin() + static_cast<std::ptrdiff_t>(at) + 1);
        }
        out.insert(out.end(), p.begin(), p.end());
    }
    void plain(std::string_view s, std::vector<u32>& out) const {
        struct Ch { u32 at; u8 k; u8 c; }; std::vector<Ch> v; v.reserve(s.size() + 1); bool ok, cut; // c: 1 line end, 2 slash, 3 space
        for (usize i = 0; i < s.size();) { const usize n = utf8Step(s, i, ok, cut); const u32 c = ok ? decode(s, i, n) : 0xFFFD; v.push_back({static_cast<u32>(i), classOf(c), static_cast<u8>(c == '\r' || c == '\n' ? 1 : c == '/' ? 2 : c == ' ' ? 3 : 0)}); i += n; }
        const usize e = v.size(); v.push_back({static_cast<u32>(s.size()), 0, 0});
        const auto is = [&](usize i, u8 m) { return i < e && (v[i].k & m); };
        const auto run = [&](usize i, u8 m) { while (is(i, m)) ++i; return i; };
        const auto lead = [&](usize i) { return i < e && v[i].c != 1 && !(v[i].k & (L | N)); };
        // GPT-2: an ending ('s, 'll...), or a space at most before letters, digits, or the rest; of several spaces, the last one goes with what follows
        const auto old = [&](usize i) -> usize {
            for (const std::string_view x : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) if (s.substr(v[i].at).starts_with(x)) return i + x.size();
            const usize a = i + (v[i].c == 3 ? 1 : 0); for (const u8 m : {u8{L}, u8{N}}) if (is(a, m)) return run(a, m);
            { usize b = a; while (b < e && !(v[b].k & (Space | L | N))) ++b; if (b > a) return b; } const usize z = run(i, Space); return z < e && z - i > 1 ? z - 1 : z;
        };
        // Qwen: an ending in any case, letters with their marks after one sign at most, a digit alone, the rest with the line ends that follow; spaces as above
        const auto qwen = [&](usize i) -> usize {
            if (s[v[i].at] == '\'') { std::string l; for (usize k = 1; k <= 2 && i + k < e; ++k) if (const char c = s[v[i + k].at]; static_cast<u8>(c) < 128) l += static_cast<char>(c | 32); else break; for (const std::string_view x : {"s", "t", "re", "ve", "m", "ll", "d"}) if (l.starts_with(x)) return i + 1 + x.size(); }
            for (int o = lead(i) ? 1 : 0; o >= 0; --o) if (is(i + o, L | M)) return run(i + o, L | M);
            if (is(i, N)) return i + 1;
            { usize a = i + (v[i].c == 3 ? 1 : 0); const usize b = a; while (a < e && !(v[a].k & (Space | L | M | N))) ++a; if (a > b) { while (a < e && v[a].c == 1) ++a; return a; } }
            const usize z = run(i, Space); for (usize q = z; q > i; --q) if (v[q - 1].c == 1) return q;
            return z < e && z - i > 1 ? z - 1 : z;
        };
        const auto ended = [&](usize i) -> usize { if (cut_ != Cut::Muse || i >= e || s[v[i].at] != '\'') return i; std::string l; for (usize k = 1; k <= 2 && i + k < e; ++k) if (const char c = s[v[i + k].at]; static_cast<u8>(c) < 128) l += static_cast<char>(c | 32); else break; for (const std::string_view x : {"s", "t", "re", "ve", "m", "ll", "d"}) if (l.starts_with(x)) return i + 1 + x.size(); return i; };
        const auto next = [&](usize i) -> usize {
            if (cut_ == Cut::Gpt2) return old(i);
            if (cut_ == Cut::Qwen) return qwen(i);
            for (int o = lead(i) ? 1 : 0; o >= 0; --o) { const usize a = i + o, z = run(a, Upper); for (usize q = z + 1; q-- > a;) if (is(q, Lower)) return ended(run(q, Lower)); }
            for (int o = lead(i) ? 1 : 0; o >= 0; --o) if (const usize a = i + o, z = run(a, Upper); z > a) return ended(run(z, Lower));
            if (is(i, N)) { const usize n = run(i, N) - i; if (cut_ == Cut::Muse) return i + std::min<usize>(3, n); for (usize k = std::min<usize>(3, n); k > 0; --k) if ((n - k) % 3 == 0) return i + k; return i + std::min<usize>(2, n); }
            { usize a = i + (v[i].c == 3 ? 1 : 0); const usize b = a; while (a < e && !(v[a].k & (Space | L | N))) ++a; if (a > b) { while (a < e && (v[a].c == 1 || v[a].c == 2)) ++a; return a; } }
            const usize z = run(i, Space); for (usize q = z; q > i; --q) if (v[q - 1].c == 1) return q;
            return z < e && z - i > 1 ? z - 1 : z;
        };
        for (usize i = 0; i < e;) { const usize j = std::max(next(i), i + 1); bpe(s.substr(v[i].at, v[j].at - v[i].at), out); i = j; }
    }
};

} // namespace halo
