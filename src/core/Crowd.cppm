// Author: UnusMundusWave
// Halo — crowd: several conversations written at once, against each of them written alone, word by word.
module;
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <map>
#include <memory>
#include <numeric>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module halo.crowd;
import halo.util;
import halo.model;
import halo.session;

export namespace halo {

struct Gap {
    float score = 0, chance = 0; usize rows = 0, other = 0;
    void add(std::span<const float> a, std::span<const float> b) {
        ++rows; other += argmax(a) != argmax(b); std::vector<u32> o(a.size()); std::iota(o.begin(), o.end(), 0u); std::ranges::partial_sort(o, o.begin() + 32, std::greater{}, [&](u32 i) { return a[i]; });
        const auto whole = [](std::span<const float> l) { const float m = l[argmax(l)]; double s = 0; for (const float x : l) s += std::exp(static_cast<double>(x - m)); return static_cast<double>(m) + std::log(s); }; const double x = whole(a), y = whole(b);
        for (usize i = 0; i < a.size(); ++i) score = std::max(score, std::fabs(a[i] - b[i])); for (usize i = 0; i < 32; ++i) chance = std::max(chance, static_cast<float>(std::fabs((a[o[i]] - x) - (b[o[i]] - y))));
    }
    std::string told() const { return std::format("{} rows, {} other words, largest gap {:.2e} in the scores, {:.2e} in the log-probabilities", rows, other, score, chance); }
};

inline bool crowdCommand(Model& e, const std::vector<std::vector<u32>>& texts, usize n, u32 seed) {
    const usize K = texts.size(), words = e.plan().words; ensure(e.batchSeats() >= K, "{} conversations at once at most", e.batchSeats()); struct Told { std::vector<u32> word; std::vector<std::vector<float>> score; }; std::vector<Told> alone(K);
    const auto row = [&](usize i) { return e.logitsOf(i).first(words); }; const auto start = [&](usize k) { e.seat(k); e.reset(); e.margin.reset(); const auto& t = texts[k]; for (usize i = 0; i < t.size(); i += e.batch()) e.step(std::span(t).subspan(i, std::min(e.batch(), t.size() - i)), 1); };
    for (usize k = 0; k < K; ++k) { start(k); auto& a = alone[k]; const auto keep = [&] { const auto l = row(0); a.word.push_back(argmax(l)); a.score.emplace_back(l.begin(), l.end()); }; keep(); for (usize i = 0; i < n; ++i) { const u32 w = a.word.back(); e.step({&w, 1}, 1); keep(); } }
    std::vector<Gap> self(K), solo(K), shared(K);
    for (usize k = 0; k < K; ++k) { start(k); const auto& a = alone[k]; for (usize i = 0; i + 4 <= n; i += 4) { e.step(std::span(a.word).subspan(i, 4), 4); for (usize j = 0; j < 4; ++j) self[k].add(row(j), a.score[i + j + 1]); } }
    std::mt19937 r(seed); std::array<usize, 9> sizes{}; usize kept = 0, drafted = 0; const usize top = e.drafts();
    const auto spoken = [&](Gap& g, usize k, usize at, std::span<const u32> d, usize from) { usize a = 0; g.add(row(from), alone[k].score[at + 1]); while (a < d.size() && d[a] == alone[k].word[at + 1 + a]) { ++a; g.add(row(from + a), alone[k].score[at + 1 + a]); } drafted += d.size(); kept += a; return r() % 5 == 0 ? a - std::min<usize>(a, r() % 3) : a; };
    for (usize round = 0; round < 4; ++round) {
        std::vector<usize> at(K, 0); for (usize k = 0; k < K; ++k) start(k);
        while (true) {
            std::vector<usize> live; for (usize k = 0; k < K; ++k) if (at[k] + top + 1 < n) live.push_back(k); if (live.empty()) break; std::ranges::shuffle(live, r); if (r() % 4 == 0) live.resize(1 + r() % live.size());
            if (live.size() == 1 || r() % 8 == 0) { const usize k = live[0]; e.seat(k); const u32 w = alone[k].word[at[k]]; const usize nd = top ? r() % (top + 1) : 0; if (nd == 0) { e.step({&w, 1}, 1); spoken(solo[k], k, at[k], {}, 0); ++at[k]; } else { const auto d = e.spec(w, nd); const usize a = spoken(solo[k], k, at[k], d, 0); e.accept(d, a); at[k] += a + 1; } continue; }
            std::vector<u32> next; std::vector<usize> most, a; for (const usize k : live) { next.push_back(alone[k].word[at[k]]); most.push_back(top ? r() % (top + 1) : 0); } std::vector<std::vector<u32>> d(live.size()); if (e.sharedDrafts()) d = e.specSeats(live, next, most); else e.stepSeats(live, next); usize from = 0;
            for (usize j = 0; j < live.size(); ++j) { a.push_back(spoken(shared[live[j]], live[j], at[live[j]], d[j], from)); from += d[j].size() + 1; } if (e.sharedDrafts()) e.acceptSeats(a); ++sizes[std::min<usize>(from, 8)]; for (usize j = 0; j < live.size(); ++j) at[live[j]] += a[j] + 1;
        }
    }
    bool same = true; for (usize k = 0; k < K; ++k) { const bool good = shared[k].other <= self[k].other && solo[k].other <= self[k].other; same &= good; std::println("text of {} words: {}\n  alone, four words a step instead of one: {}\n  alone between shared steps, with drafts: {}\n  shared steps: {}", texts[k].size(), good ? "same words" : "OTHER WORDS", self[k].told(), solo[k].told(), shared[k].told()); }
    std::println("drafts accepted {}/{}", kept, drafted); std::string s; for (usize i = 1; i < sizes.size(); ++i) s += std::format(" {}:{}", i, sizes[i]); std::println("steps by number of words:{}", s);
    return same;
}

inline void crowdSpeed(Model& e, const std::vector<std::vector<u32>>& texts, usize n, const Sampling& sp, u32 eos, bool prof) {
    using Clock = std::chrono::steady_clock; const auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    for (usize k = 1; k <= texts.size(); k = k == 1 ? 2 : k + 2) { for (usize j = 0; j < e.seats(); ++j) { e.seat(j); e.reset(); }
        Session s(e, e.drafts()); Profile p; std::vector<std::unique_ptr<Session::Turn>> t; std::vector<Session::Turn*> live; for (usize i = 0; i < k; ++i) { auto x = sp; x.seed += i; t.push_back(s.begin(texts[i], n, x, eos, prof ? &p : nullptr, [](u32) { return true; })); while (!t[i]->writing) s.go(*t[i]); live.push_back(t[i].get()); }
        p.clear(); const auto count = [&] { usize w = 0; for (const auto& x : t) w += x->stats.gen; return w; }; const auto t0 = Clock::now(); const usize w0 = count(); usize steps = 0; bool on = true; while (on) { if (k == 1) on = s.go(*live[0]); else { const auto a = s.goBatch(live); on = std::ranges::all_of(a, std::identity{}); } ++steps; } const double dt = since(t0); const usize w = count() - w0;
        usize d = 0, a = 0; for (const auto& x : t) { d += x->stats.drafted; a += x->stats.accepted; } for (auto* x : live) s.drop(*x); double gpu = 0; for (const auto& [name, us] : p) if (name != "choice") gpu += us / 1e3 / static_cast<double>(steps);
        std::println("{} at once: {:.1f} words/s; {} steps of {:.1f} ms, {:.2f} words each; drafts accepted {}/{}", k, static_cast<double>(w) / dt, steps, 1e3 * dt / static_cast<double>(steps), static_cast<double>(w) / static_cast<double>(steps), a, d);
        if (prof) { std::println("  computing {:.2f} ms", gpu); std::vector<std::pair<std::string_view, double>> v(p.begin(), p.end()); std::ranges::sort(v, std::greater{}, &std::pair<std::string_view, double>::second); for (const auto& [name, us] : v) std::println("  {:<12} {:.2f} ms", name, us / 1e3 / static_cast<double>(steps)); }
    }
}

} // namespace halo
