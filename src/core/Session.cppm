// Author: UnusMundusWave
//
// Halo — session: live conversations: prefix reuse, sampling, speculative loop.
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
#include <memory>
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
    /// Never changes the tokens chosen.
    bool sieve = env("HALO_CRIBLE") != "0";
    std::array<usize, 2> filtered{};
    float widen = 0; ///< trials only
    /// Called between two steps on the engine thread; false stops the run. The interface changes its probes here.
    std::function<bool()> between;

    /// An answer on its way: what was asked, how far the model has read, and the last word chosen, not read yet.
    struct Turn {
        Turn(std::span<const u32> p, usize m, const Sampling& s, u32 e, Profile* f, std::function<bool(u32)> c, const Thought& t) : prompt(p.begin(), p.end()), max(m), sampling(s), eos(e), prof(f), cb(std::move(c)), thought(t), rng(s.seed), said(s, t) {}
        std::vector<u32> prompt; usize max; Sampling sampling; u32 eos; Profile* prof; std::function<bool(u32)> cb; Thought thought; Rng rng; Said said; Stats stats; std::optional<float> margin;
        usize seat = 0, start = 0, tail = 0, at = 0; u32 next = 0, fresh = 0; bool begun = false, writing = false, over = false, plain = false; std::vector<u32> hist;
    };

    /// `nd`: drafts asked for; a model never gets more than it can write.
    Session(Model& model, usize nd) : e(model), drafts(nd), talks_(model.seats()) {}
    /// Forgets the conversations and the saved prefixes.
    void forget() { ++moves_; for (auto& k : talks_) { const bool busy = k.busy; k = {}; k.busy = busy; } }

    /// Reads `prompt`, reusing what it can, then generates. `cb` receives each token and returns false to stop.
    Stats run(std::span<const u32> prompt, usize max, const Sampling& s, u32 eos, Profile* prof, const std::function<bool(u32)>& cb, const Thought& th = {}) {
        const auto t = begin(prompt, max, s, eos, prof, cb, th); try { while (go(*t)) {} } catch (...) { drop(*t); throw; } return t->stats;
    }
    /// The same, one step at a time: `begin`, then `go` until it says no. As many of them at once as the model keeps conversations. `start`: how many tokens at the beginning other conversations may share.
    std::unique_ptr<Turn> begin(std::span<const u32> prompt, usize max, const Sampling& s, u32 eos, Profile* prof, std::function<bool(u32)> cb, const Thought& th = {}, usize start = 0) {
        ensure(!prompt.empty(), "empty prompt"); if (steered_ != e.steering()) { forget(); steered_ = e.steering(); } /* states read under another steering are worth nothing here */ ensure(prompt.size() + th.lead.size() + 5 < e.context(), "prompt of {} tokens, context of {}", prompt.size(), e.context());
        auto t = std::make_unique<Turn>(prompt, max, s, eos, prof, std::move(cb), th); t->margin = sieve && !s.weighs() && reach(s) <= 6 ? std::optional(reach(s) + widen) : std::nullopt;
        if (th.begun) for (usize n = 1; n <= std::min<usize>(4, prompt.size() - 1); ++n) if (prompt[prompt.size() - n] == th.open) { t->tail = n; break; } // the next turn may write the reasoning in another way, or leave it out
        t->start = start + t->tail < prompt.size() ? start : 0; t->stats.prompt = prompt.size(); ensure(begun_ < talks_.size(), "every conversation is busy"); ++begun_; return t;
    }
    /// Reads a part of the prompt, or writes a few words. False once the answer is over.
    bool go(Turn& t) {
        if (t.over) return false; const auto t0 = Clock::now(); if (!t.begun) { take(t); t.begun = true; t.stats.reused = t.at; e.expect(std::span(t.prompt).subspan(t.at)); } e.seat(t.seat); e.margin = t.margin; auto& spent = t.writing ? t.stats.genS : t.stats.promptS; if (t.writing) write(t); else read(t); spent += since(t0);
        if (t.over) finish(t); return !t.over;
    }
    std::vector<bool> goBatch(std::span<Turn* const> turns) {
        ensure(!turns.empty() && (turns.size() == 1 || turns.size() <= e.batchSeats()), "batch of {} turns", turns.size()); std::vector<Turn*> on; std::vector<usize> seats, most, kept; std::vector<u32> next;
        for (Turn* t : turns) {
            if (t->over) continue; ensure(t->begun && t->writing, "turn is not writing"); ensure(std::ranges::find(seats, t->seat) == seats.end(), "duplicate conversation {}", t->seat); say(*t); if (!t->over && t->hist.size() + 2 > e.context()) stop(*t, "length"); if (t->over) { finish(*t); continue; }
            on.push_back(t); seats.push_back(t->seat); next.push_back(t->next); most.push_back(t->plain || !e.sharedDrafts() ? 0 : std::min({drafts, e.drafts(), t->max - t->stats.gen, e.context() - t->hist.size() - 2}));
        }
        const auto t0 = Clock::now(); if (on.size() == 1) { Turn& t = *on[0]; e.seat(t.seat); e.margin = t.margin; if (t.plain) { const usize n = std::exchange(drafts, 0); advance(t); drafts = n; } else advance(t); t.stats.genS += since(t0); if (t.over) finish(t); e.margin.reset(); }
        else if (!on.empty()) {
            e.margin.reset(); std::vector<std::vector<u32>> d(on.size()); if (e.sharedDrafts()) d = e.specSeats(seats, next, most, on[0]->prof); else e.stepSeats(seats, next, on[0]->prof); usize row = 0;
            for (usize k = 0; k < on.size(); ++k) { kept.push_back(match(*on[k], d[k], row)); row += d[k].size() + 1; } if (e.sharedDrafts()) e.acceptSeats(kept); const double dt = since(t0); for (usize k = 0; k < on.size(); ++k) { auto& t = *on[k]; t.stats.genS += dt; tell(t, d[k], kept[k]); if (t.over) finish(t); }
        }
        std::vector<bool> alive; for (const Turn* t : turns) alive.push_back(!t->over); return alive;
    }
    /// An answer that will not go on: nothing is kept of its conversation.
    void drop(Turn& t) { if (t.over) return; if (t.begun) talks_[t.seat] = {}; t.over = true; --begun_; ++moves_; e.margin.reset(); }
    usize owes(const Turn& t) const { return t.over || t.writing ? 0 : t.prompt.size() - (t.begun ? t.at : way(t.prompt).at); }
    u64 moves() const { return moves_; }

private:
    using Clock = std::chrono::steady_clock; static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
    void finish(Turn& t) { --begun_; ++moves_; e.margin.reset(); auto& k = talks_[t.seat]; k.hist = std::move(t.hist); k.busy = false; if (steered_ != e.steering()) { forget(); steered_ = e.steering(); } }
    using Snap = std::optional<std::pair<std::vector<u32>, u64>>;
    /// A conversation. `asked`: the length of its last prompt; `used`: when it was last asked for something.
    struct Talk { std::vector<u32> hist; std::array<Snap, Model::SNAPS> snaps{}; usize asked = 0; u64 used = 0; bool busy = false; };
    Pace pace_; std::vector<Talk> talks_; usize begun_ = 0; u64 clock_ = 0, steered_ = 0, moves_ = 0;

    struct Way { usize seat = 0, common = 0, at = 0; bool on = false; std::optional<std::pair<usize, usize>> from; };
    Way way(std::span<const u32> p) const {
        const auto shared = [&](const std::vector<u32>& v) { return static_cast<usize>(std::ranges::mismatch(v, p).in1 - v.begin()); }; const auto whole = [&](const Snap& s) { return s && s->first.size() <= p.size() && shared(s->first) == s->first.size(); };
        std::optional<usize> seat; usize common = 0; for (usize i = 0; i < talks_.size(); ++i) if (const auto& k = talks_[i]; !k.busy && !k.hist.empty()) if (const usize n = shared(k.hist); n >= k.asked && (!seat || n > common)) { seat = i; common = n; }
        if (!seat) { // a new one: takes the place of the one that would cost the least to read again, the older the cheaper
            double least = 0; for (usize i = 0; i < talks_.size(); ++i) if (const auto& k = talks_[i]; !k.busy) { const double cost = static_cast<double>(k.hist.size()) / static_cast<double>(clock_ + 1 - k.used); if (!seat || cost < least) { seat = i; least = cost; } }
            common = shared(talks_[*seat].hist);
        }
        Way w; w.seat = *seat; w.common = common; if (common == talks_[*seat].hist.size() && common < p.size() && common > 0) { w.on = true; w.at = common; return w; }
        for (usize i = 0; i < talks_.size(); ++i) for (usize j = 0; j < Model::SNAPS; ++j) if (const auto& x = talks_[i].snaps[j]; whole(x) && (i != *seat || x->first.size() <= common)) if (const usize n = x->first.size(); !w.from || n > w.at || (n == w.at && i == *seat)) { w.from = {i, j}; w.at = n; }
        return w;
    }
    void take(Turn& t) {
        const auto w = way(t.prompt); auto& k = talks_[w.seat]; t.seat = w.seat; t.at = w.at; e.seat(w.seat);
        if (!w.on) {
            for (auto& x : k.snaps) if (x && x->first.size() > w.common) x.reset();
            if (!w.from) e.reset(); else { const auto [from, j] = *w.from; if (from != w.seat) { e.adopt(from, j, w.at); k.snaps = {}; k.snaps[j] = talks_[from].snaps[j]; } e.snapshot(j, w.at); }
        }
        k.hist.clear(); k.asked = t.prompt.size() - t.tail; k.used = ++clock_; k.busy = true; ++moves_;
    }
    /// Saves the state after the first `n` tokens: in the first place for a start that others may share, else in the oldest one.
    void keep(Turn& t, usize n) {
        auto& s = talks_[t.seat].snaps; const usize first = t.start > 0 ? 1 : 0; usize k = n == t.start ? 0 : first; if (n != t.start) for (usize i = first + 1; i < Model::SNAPS; ++i) if ((s[i] ? s[i]->second : 0) < (s[k] ? s[k]->second : 0)) k = i;
        ++clock_; ++moves_; s[k].reset(); e.snapshot(k, {}); s[k] = {std::vector(t.prompt.begin(), t.prompt.begin() + static_cast<std::ptrdiff_t>(n)), clock_};
    }
    void read(Turn& t) {
        const std::span<const u32> p(t.prompt); const usize end = p.size(), last = end - t.tail;
        if (t.at < end) {
            if (between && !between()) { e.reset(); t.over = true; t.stats.stop = "abort"; return; }
            const usize to = t.at < t.start ? t.start : t.at < last ? last : end, n = std::min(e.batch(), to - t.at); e.step(p.subspan(t.at, n), t.at + n == end); t.at += n;
            // the end of the prompt is kept: the next turn often removes the reasoning from the history
            if (t.at == to && (to == last || to == t.start) && to - std::min(to, t.stats.reused) >= 32) keep(t, to); if (t.at < end) return;
        }
        if (between) between(); if (!t.thought.lead.empty()) e.step(t.thought.lead, 1); else if (t.stats.reused == end) e.again(); /* the same prompt again */
        t.next = choose(0, t); t.hist = t.prompt; t.hist.insert(t.hist.end(), t.thought.lead.begin(), t.thought.lead.end()); t.writing = true;
    }
    static void stop(Turn& t, std::string_view why) { t.over = true; t.stats.stop = why; }
    void write(Turn& t) { say(t); if (!t.over) advance(t); }
    void say(Turn& t) { auto& st = t.stats; if (t.next == t.eos) return stop(t, "stop"); ++st.gen; if (!t.cb(t.next) || (between && !between())) return stop(t, "abort"); if (st.gen >= t.max) stop(t, "length"); }
    void advance(Turn& t) {
        const usize most = std::min(drafts, e.drafts()), nd = std::min(most == 3 && !e.paced() ? pace_.best(3) : most, t.max - t.stats.gen); const auto c0 = Clock::now(); if (e.pos + nd + 2 > e.context()) return stop(t, "length");
        if (nd == 0) { e.step({&t.next, 1}, 1, t.prof); t.hist.push_back(t.next); t.next = choose(0, t); if (!e.paced()) pace_.add(0, 0, since(c0)); return; }
        const auto d = e.spec(t.next, nd, t.prof); const usize a = match(t, d, 0); if (!e.paced()) pace_.add(d.size(), a, since(c0)); e.accept(d, a); tell(t, d, a);
    }
    usize match(Turn& t, std::span<const u32> d, usize row) { const auto t0 = Clock::now(); usize a = 0; t.fresh = choose(row, t); while (a < d.size() && t.fresh == d[a] && t.fresh != t.eos) { ++a; t.fresh = choose(row + a, t); } if (t.prof) (*t.prof)["choice"] += since(t0) * 1e6; return a; }
    void tell(Turn& t, std::span<const u32> d, usize a) {
        auto& st = t.stats; t.hist.push_back(t.next); t.hist.insert(t.hist.end(), d.begin(), d.begin() + static_cast<std::ptrdiff_t>(a)); st.drafted += d.size(); st.accepted += a;
        for (usize i = 0; i < a && !t.over; ++i) { ++st.gen; if (!t.cb(d[i])) stop(t, "abort"); else if (st.gen >= t.max) stop(t, "length"); } t.next = t.fresh;
    }

    /// The next token of the text: imposed, or drawn from what the engine gives at position `i`.
    u32 choose(usize i, Turn& x) {
        const auto& s = x.sampling; const auto must = x.said.forced(); u32 t; if (must) t = *must; else if (s.weighs()) { const auto l = e.logitsOf(i); std::vector<float> w(l.begin(), l.end()); x.said.weigh(w); t = sample(w, s, x.rng); } else t = drawn(i, s, x.rng); x.said.add(t); return t;
    }
    u32 drawn(usize i, const Sampling& s, Rng& r) {
        if (!e.filtered()) return sample(e.logitsOf(i), s, r);
        const auto v = e.candidates(i); if (!v) { ++filtered[1]; return sample(e.logitsAt(i), s, r); } ++filtered[0];
        auto m = v->front(); for (const auto& x : *v) if (x.second > m.second) m = x; return s.temp <= 0 ? m.first : draw(*v, m.second, s, r);
    }
};

} // namespace halo
