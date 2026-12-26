// Author: UnusMundusWave
//
// Halo — session: a live conversation: prefix reuse, sampling, speculative loop.
module;
#include <algorithm>
#include <array>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <deque>
#include <functional>
#include <immintrin.h>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
export module halo.session;
import halo.util;
import halo.model;

export namespace halo {

/// `topK`: 0 for no limit. The penalties look at what the answer has said, not at the prompt: `repeat` at its last 64 tokens, the two others at all of them.
struct Sampling { float temp = 0, topP = 1, minP = 0; u64 seed = 1; usize topK = 0; float repeat = 1, presence = 0, frequency = 0; bool weighs() const { return repeat != 1 || presence != 0 || frequency != 0; } };
/// The reasoning before the answer. `lead` is read after the prompt and never told; `begun`: the prompt already opened it. Past `budget` tokens of reasoning, `close` comes next whatever the model wanted.
struct Thought { std::vector<u32> lead; u32 open = ~0u, close = ~0u; usize budget = ~usize{0}; bool begun = false; };
/// What the answer has said so far. Every chosen token goes through it, in the order of the text.
class Said {
public:
    Said(const Sampling& s, const Thought& t) : s_(s), open_(t.open), close_(t.close), budget_(t.budget), thinking_(t.begun) {}
    /// The token that must come next, when the model has no choice.
    std::optional<u32> forced() const { return thinking_ && thought_ >= budget_ ? std::optional(close_) : std::nullopt; }
    void add(u32 t) {
        if (t == open_ || t == close_) { thinking_ = t == open_; return; } if (thinking_) ++thought_; if (!s_.weighs()) return;
        ++count_[t]; last_.push_back(t); if (last_.size() > LAST) last_.pop_front();
    }
    void weigh(std::span<float> l) const {
        if (s_.repeat != 1) for (const u32 t : std::set<u32>(last_.begin(), last_.end())) l[t] = l[t] > 0 ? l[t] / s_.repeat : l[t] * s_.repeat;
        for (const auto& [t, n] : count_) l[t] -= s_.presence + s_.frequency * static_cast<float>(n);
    }
private:
    static constexpr usize LAST = 64;
    Sampling s_; u32 open_, close_; usize budget_, thought_ = 0; bool thinking_; std::map<u32, u32> count_; std::deque<u32> last_;
};
class Rng {
public:
    /// Every bit of the seed counts: two neighbours give two unrelated sequences.
    explicit Rng(u64 s) { s += 0x9E3779B97F4A7C15ull; s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull; s = (s ^ (s >> 27)) * 0x94D049BB133111EBull; s ^= s >> 31; s_ = s ? s : 1; }
    float next() { s_ ^= s_ << 13; s_ ^= s_ >> 7; s_ ^= s_ << 17; return static_cast<float>(s_ >> 40) / static_cast<float>(1ull << 24); }
private:
    u64 s_;
};

/// First index of the largest value.
inline u32 argmax(std::span<const float> l) {
    float m = -FLT_MAX; usize c = 0;
    for (usize b = 0; b < l.size(); b += 1024) {
        const usize n = std::min<usize>(1024, l.size() - b); __m256 a = _mm256_set1_ps(-FLT_MAX); usize i = 0; for (; i + 8 <= n; i += 8) a = _mm256_max_ps(_mm256_loadu_ps(&l[b + i]), a); alignas(32) float t[8]; _mm256_store_ps(t, a);
        float v = *std::max_element(t, t + 8); for (; i < n; ++i) if (l[b + i] > v) v = l[b + i]; if (v > m) { m = v; c = b; }
    }
    const auto i = std::find(l.begin() + static_cast<std::ptrdiff_t>(c), l.end(), m); return static_cast<u32>(i == l.end() ? c : static_cast<usize>(i - l.begin()));
}
/// Distance to the best logit beyond which a token is never drawn.
inline float reach(const Sampling& s) { return s.temp <= 0 ? 0 : s.temp * (s.minP > 0 ? -std::log(s.minP) : 16.f); }
/// `l` in increasing order of token: the same draw whether the list comes from the filter or from the whole head.
template <typename Range> u32 draw(const Range& l, float best, const Sampling& s, Rng& r) {
    const float cut = best - reach(s); std::vector<std::pair<float, u32>> c; for (const auto& [i, v] : l) if (v >= cut) c.emplace_back(std::exp((v - best) / s.temp), i); std::ranges::stable_sort(c, std::greater{}, &std::pair<float, u32>::first);
    if (s.topK && c.size() > s.topK) c.resize(s.topK); float total = 0; for (const auto& x : c) total += x.first; usize k = 0; float acc = 0; while (k < c.size()) { acc += c[k].first; ++k; if (acc >= s.topP * total) break; }
    float u = r.next() * acc; for (usize i = 0; i < k; ++i) { u -= c[i].first; if (u <= 0) return c[i].second; } return c[k - 1].second;
}
inline u32 sample(std::span<const float> l, const Sampling& s, Rng& r) {
    const u32 a = argmax(l); if (s.temp <= 0) return a;
    std::vector<std::pair<u32, float>> v; const float cut = l[a] - reach(s); for (u32 i = 0; i < l.size(); ++i) if (l[i] >= cut) v.emplace_back(i, l[i]); return draw(v, l[a], s, r);
}

struct Stats { usize prompt = 0, reused = 0; double promptS = 0; usize gen = 0; double genS = 0; usize drafted = 0, accepted = 0; std::string_view stop = "length"; };

class Pace {
public:
    usize best(usize top) const {
        usize b = 0; double v = 0; for (usize n = 0; n <= std::min<usize>(top, 3); ++n) { double tokens = 1, p = 1; for (usize i = 0; i < n; ++i) { p *= chance(i); tokens += p; } const double x = tokens / cost(n); if (x > v) { v = x; b = n; } } return b;
    }
    /// One cycle: `n` drafts, `a` accepted, seconds.
    void add(usize n, usize a, double s) {
        for (usize i = 0; i < 3; ++i) if (i < n && i <= a) { hit_[i] += 0.1 * ((i < a ? 1. : 0.) - hit_[i]); seen_[i] = std::min(1., seen_[i] + 0.1); } else seen_[i] *= 0.98;
        time_[n] = time_[n] > 0 ? time_[n] + 0.15 * (std::min(s, 2 * time_[n]) - time_[n]) : s;
    }
private:
    static constexpr std::array<double, 3> START{0.75, 0.65, 0.55}; static constexpr std::array<double, 4> RATIO{1, 1.2, 1.4, 1.65};
    std::array<double, 3> hit_ = START, seen_{}; std::array<double, 4> time_{};
    double chance(usize i) const { const double guess = i == 0 ? START[0] : chance(i - 1) * START[i] / START[i - 1]; return seen_[i] * hit_[i] + (1 - seen_[i]) * guess; }
    double cost(usize n) const { if (time_[n] > 0) return time_[n]; for (usize d = 1; d < 4; ++d) for (const usize k : {n - d, n + d}) if (k < 4 && time_[k] > 0) return time_[k] * RATIO[n] / RATIO[k]; return RATIO[n]; }
};

class Session {
public:
    Model& e; usize drafts;
    /// Filter of the head; never changes the tokens chosen.
    bool sieve = env("HALO_CRIBLE") != "0";
    /// Positions chosen by the filter, and those done again by the whole head.
    std::array<usize, 2> filtered{};
    float widen = 0; ///< trials only: a filter so wide that it overflows, to force the return to the whole head
    /// Called between two steps on the engine thread; false stops the run. The interface changes its probes here.
    std::function<bool()> between;

    /// `nd`: drafts asked for; a model never gets more than it can write.
    Session(Model& model, usize nd) : e(model), drafts(nd) {}
    /// Forgets the conversation and the saved prefixes.
    void forget() { hist_.clear(); snaps_ = {}; clock_ = 0; }

    /// Reads `prompt`, reusing what it can, then generates. `cb` receives each token and returns false to stop.
    Stats run(std::span<const u32> prompt, usize max, const Sampling& s, u32 eos, Profile* prof, const std::function<bool(u32)>& cb, const Thought& th = {}) {
        using Clock = std::chrono::steady_clock; const auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
        ensure(!prompt.empty(), "empty prompt"); if (steered_ != e.steering()) { forget(); steered_ = e.steering(); } /* states read under another steering are worth nothing here */ ensure(prompt.size() + th.lead.size() + 5 < e.context(), "prompt of {} tokens, context of {}", prompt.size(), e.context()); auto t0 = Clock::now();
        e.margin = sieve && !s.weighs() && reach(s) <= 6 ? std::optional(reach(s) + widen) : std::nullopt; // wider: too many rows to compute again
        const usize common = static_cast<usize>(std::ranges::mismatch(hist_, prompt).in1 - hist_.begin()), lim = prompt.size() - 1; usize from = 0; const usize end = prompt.size();
        if (common == hist_.size() && common <= lim && common > 0) from = common;
        else {
            // the attention caches beyond the divergence are about to be written again: longer snapshots are worth nothing any more
            for (auto& x : snaps_) if (x && x->first.size() > common) x.reset();
            std::optional<usize> best; for (usize k = 0; k < Model::SNAPS; ++k) if (snaps_[k] && snaps_[k]->first.size() <= end && std::ranges::equal(snaps_[k]->first, prompt.first(snaps_[k]->first.size())) && (!best || snaps_[k]->first.size() >= snaps_[*best]->first.size())) best = k;
            if (best) { from = snaps_[*best]->first.size(); e.snapshot(*best, from); } else e.reset();
        }
        hist_.clear(); Stats st; st.prompt = prompt.size(); st.reused = from; Rng rng(s.seed); const usize ub = e.batch(); const auto go = [&] { return !between || between(); };
        // snapshot taken at the end of the prompt: the next turn often removes the reasoning from the history
        for (usize i = from; i < end; i += ub) { if (!go()) { e.reset(); e.margin.reset(); st.stop = "abort"; return st; } e.step(prompt.subspan(i, std::min(ub, end - i)), i + ub >= end); }
        if (end - from >= 32) { ++clock_; usize k = 0; for (usize i = 1; i < Model::SNAPS; ++i) if ((snaps_[i] ? snaps_[i]->second : 0) < (snaps_[k] ? snaps_[k]->second : 0)) k = i; snaps_[k].reset(); e.snapshot(k, {}); snaps_[k] = {std::vector(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(end)), clock_}; }
        go(); if (!th.lead.empty()) e.step(th.lead, 1); else if (from == end) e.again(); /* the same prompt again */ Said said(s, th); u32 next = choose(0, s, rng, said); st.promptS = since(t0); std::vector<u32> hist(prompt.begin(), prompt.end()); hist.insert(hist.end(), th.lead.begin(), th.lead.end()); t0 = Clock::now();
        // `hist`: tokens read by the engine; `next` is chosen and sent out, but not read yet
        for (bool on = true; on;) {
            if (next == eos) { st.stop = "stop"; break; } ++st.gen; if (!cb(next) || !go()) { st.stop = "abort"; break; } if (st.gen >= max) break;
            const usize most = std::min(drafts, e.drafts()), nd = std::min(most == 3 ? pace_.best(3) : most, max - st.gen); const auto c0 = Clock::now(); if (e.pos + nd + 2 > e.context()) break;
            if (nd == 0) { e.step({&next, 1}, 1, prof); hist.push_back(next); next = choose(0, s, rng, said); pace_.add(0, 0, since(c0)); continue; }
            const auto d = e.spec(next, nd, prof); usize a = 0; u32 fresh = choose(0, s, rng, said); while (a < nd && fresh == d[a] && fresh != eos) { ++a; fresh = choose(a, s, rng, said); }
            pace_.add(nd, a, since(c0)); e.accept(d, a); hist.push_back(next); hist.insert(hist.end(), d.begin(), d.begin() + static_cast<std::ptrdiff_t>(a)); st.drafted += nd; st.accepted += a;
            for (usize i = 0; i < a && on; ++i) { ++st.gen; if (!cb(d[i])) { st.stop = "abort"; on = false; } else if (st.gen >= max) on = false; } next = fresh;
        }
        e.margin.reset(); hist_ = std::move(hist); st.genS = since(t0); if (steered_ != e.steering()) { forget(); steered_ = e.steering(); } return st;
    }

private:
    Pace pace_;
    using Snap = std::optional<std::pair<std::vector<u32>, u64>>;
    std::vector<u32> hist_; std::array<Snap, Model::SNAPS> snaps_; u64 clock_ = 0, steered_ = 0;

    /// The next token of the text: imposed, or drawn from what the engine gives at position `i`.
    u32 choose(usize i, const Sampling& s, Rng& r, Said& said) {
        const auto must = said.forced(); u32 t; if (must) t = *must; else if (s.weighs()) { const auto l = e.logitsOf(i); std::vector<float> w(l.begin(), l.end()); said.weigh(w); t = sample(w, s, r); } else t = drawn(i, s, r); said.add(t); return t;
    }
    u32 drawn(usize i, const Sampling& s, Rng& r) {
        if (!e.filtered()) return sample(e.logitsOf(i), s, r);
        const auto v = e.candidates(i); if (!v) { ++filtered[1]; return sample(e.logitsAt(i), s, r); } ++filtered[0];
        auto m = v->front(); for (const auto& x : *v) if (x.second > m.second) m = x; return s.temp <= 0 ? m.first : draw(*v, m.second, s, r);
    }
};

} // namespace halo
