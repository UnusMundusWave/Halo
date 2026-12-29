// Author: UnusMundusWave
//
// Halo — study: has the engine read the words and phrases of `Sense`, each one alone after a reset, and keeps the state of its last token.
module;
#include <algorithm>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>
export module halo.study;
import halo.util;
import halo.tokenizer;
import halo.engine;
import halo.sense;
import halo.galaxy;
import halo.districts;

export namespace halo {

struct StudyOptions { usize push = 18; std::string before = "The word: "; }; // block of the steering; what precedes each word

/// On the engine thread. `progress` returns false to give up. The caller owns the levels of the probe and the conversation afterwards.
inline std::shared_ptr<const Sense> study(Model& e, const Tokenizer& t, const StudyOptions& o, const std::function<bool(usize, usize)>& progress) {
    const auto& pl = e.plan(); const usize D = pl.width, streams = pl.streams, push = std::min(o.push, pl.blocks - 2);
    std::vector<float> flows(streams, 1.f / static_cast<float>(streams)), gains(D, 1.f);
    if (auto* nano = dynamic_cast<Engine*>(&e)) { const auto hf = nano->headFlows(); flows.assign(hf.begin(), hf.end()); gains = nano->headGains(); }
    auto s = std::make_shared<Sense>(pl.blocks, push, std::move(flows), std::move(gains)); ProbeLevels v; v.path = true; v.flows = static_cast<int>(push); e.look(v); Frame f; while (e.frame(f)) {}
    // what precedes the words is read once: each word starts again from there, unless it changes the way the introduction is cut
    const bool bos = pl.architecture == "nemochonk";
    const auto full = [&](const std::string& x) { std::vector<u32> ids; if (bos) ids.push_back(t.bos); const auto w = t.encode(x, false); ids.insert(ids.end(), w.begin(), w.end()); return ids; }; const auto stem = full(o.before); bool ready = false; usize start = stem.size(); while (start > (bos ? 1u : 0u) && stem[start - 1] == t.encode(" ", false)[0]) --start;
    for (usize i = 0; i < Sense::count(); ++i) {
        const bool word = i < Sense::words().size(); const auto ids = full(word ? o.before + Sense::text(i) : Sense::text(i)); usize from = 0;
        if (word && start > 0 && ids.size() > start && std::ranges::equal(std::span(ids).first(start), std::span(stem).first(start))) {
            if (ready) e.snapshot(0, start); else { e.reset(); e.step(std::span(ids).first(start), 0); e.snapshot(0, {}); ensure(e.frame(f), "the probe returned nothing"); ready = true; } from = start;
        } else { e.reset(); ready = false; }
        if (word) { e.step(std::span(ids).subspan(from), 0); ensure(e.frame(f), "the probe returned nothing"); s->take(i, f.path, f.flows); }
        else { // a style runs through the whole phrase: mean of the state every fourth token, but for the beginning
            std::vector<float> sum(streams * D); usize n = 0; for (usize at = 0; at < ids.size(); at += 4) { e.step(std::span(ids).subspan(at, std::min<usize>(4, ids.size() - at)), 0); ensure(e.frame(f), "the probe returned nothing"); if (at < 4) continue; ++n; for (usize k = 0; k < sum.size(); ++k) sum[k] += f.flows[k]; } for (auto& x : sum) x /= static_cast<float>(std::max<usize>(n, 1)); s->take(i, f.path, sum);
        } ensure(progress(i + 1, Sense::count()), "study interrupted");
    }
    e.reset(); s->conclude(); return s;
}

/// Reads the words of the galaxy by batches, each after the same introduction as in the study, and keeps their states after `block`. On the engine thread.
inline std::shared_ptr<const Galaxy> galaxy(Model& e, const Tokenizer& t, usize block, usize dust, const std::function<bool(usize, usize)>& progress) {
    const auto& pl = e.plan(); const usize D = pl.width; const bool bos = pl.architecture == "nemochonk";
    std::vector<std::string> plain; for (u32 id = 1000; id < 200000 && plain.size() < dust; ++id) { const auto s = t.text({&id, 1}); if (s.size() >= 5 && s[0] == ' ' && std::ranges::all_of(s.substr(1), [](char c) { return c >= 'a' && c <= 'z'; })) plain.push_back(s.substr(1)); }
    auto g = std::make_shared<Galaxy>(block, plain, false, D); const auto order = g->order(); const auto end = t.encode("\n", false); ProbeLevels v; v.latent = static_cast<int>(block); e.look(v); Frame f; while (e.frame(f)) {} usize i = 0;
    while (i < order.size()) {
        std::vector<u32> ids; if (bos) ids.push_back(t.bos); std::vector<std::pair<usize, usize>> at; for (; i < order.size(); ++i) { const auto w = t.encode("The word: " + g->word(order[i]), false); if (ids.size() + w.size() + end.size() > 2048) break; ids.insert(ids.end(), w.begin(), w.end()); at.emplace_back(ids.size() - 1, order[i]); ids.insert(ids.end(), end.begin(), end.end()); }
        e.reset(); e.step(ids, 0); ensure(e.frame(f) && f.latent.size() == ids.size() * D, "the probe returned nothing"); for (const auto& [row, w] : at) g->take(w, std::span(f.latent).subspan(row * D, D)); ensure(progress(i, order.size()), "study interrupted");
    }
    e.reset(); g->conclude(); return g;
}

/// Reads the twelve texts of the domains, each one alone, and keeps which experts they use. On the engine thread.
inline std::shared_ptr<const Districts> districts(Model& e, const Tokenizer& t, const std::function<bool(usize, usize)>& progress) {
    ProbeLevels v; v.routes = true; e.look(v); Frame f; while (e.frame(f)) {} std::shared_ptr<Districts> d; const bool bos = e.plan().architecture == "nemochonk";
    for (usize i = 0; i < Districts::texts(); ++i) { std::vector<u32> ids; if (bos) ids.push_back(t.bos); const auto w = t.encode(Districts::text(i), false); ids.insert(ids.end(), w.begin(), w.end()); e.reset(); e.step(ids, 0); ensure(e.frame(f), "the probe returned nothing"); if (!d) d = std::make_shared<Districts>(f.layers); d->take(i, ids.size(), f.experts, f.weights); ensure(progress(i + 1, Districts::texts()), "study interrupted"); }
    e.reset(); d->conclude(); return d;
}

} // namespace halo
