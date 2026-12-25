// Author: UnusMundusWave
//
// Halo — match: is a model computed as its reference implementation does? tools/reference.py writes what the reference finds on a few texts; this reads it and compares.
// A model enters Halo when this passes: tokens, likeliest words, state after every write, attention, and the words it writes without chance.
module;
#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <print>
#include <span>
#include <string>
#include <vector>
export module halo.match;
import halo.util;
import halo.parity;
import halo.json;
import halo.model;
import halo.session;
import halo.tokenizer;

export namespace halo {

inline void planCommand(const Plan& p) {
    std::println("{} ({}): {} blocks, a state of {} values, {} words, {} stream{}, {} heads", p.title, p.architecture, p.blocks, p.width, p.words, p.streams, p.streams > 1 ? "s" : "", p.heads);
    if (p.experts) std::println("{} experts per layer, {} at work for a token", p.experts, p.chosen); std::println("{}", p.letters());
    std::string l; for (const Part k : {Part::Attention, Part::Memory, Part::Dense, Part::Experts}) if (const usize n = p.count(k)) l += std::format("{}{} {}", l.empty() ? "" : ", ", n, name(k)); std::println("{} writes ({}), so {} points to read", p.writes.size(), l, p.points());
}

/// Throws when one of the figures leaves its bound. `loose`: largest gap allowed on a log-probability; on a state, relative to its size.
inline void matchCommand(Model& m, const Tokenizer& t, const std::string& ref, double loose) {
    const auto b = readFile(ref + ".json"); const auto all = parseJson(std::string(b.begin(), b.end())); ensure(all.array() != nullptr, "{}.json: a list expected", ref); const auto raw = readFile(ref + ".f32"); const auto& p = m.plan(); const usize D = p.width, points = p.writes.size();
    std::vector<float> want(raw.size() / 4); std::memcpy(want.data(), raw.data(), raw.size()); ensure(want.size() == all.array()->size() * points * D, "{}.f32: {} values, {} expected", ref, want.size(), all.array()->size() * points * D); usize bad = 0, k = 0; const auto natural = [](const Json& j) { std::vector<u32> v; for (const auto& x : *j.array()) v.push_back(static_cast<u32>(*x.natural())); return v; };
    for (const auto& x : *all.array()) {
        const auto ids = natural(x["ids"]), top = natural(x["top"]), greedy = natural(x["greedy"]); const auto& log = *x["log"].array(); const bool cut = t.encode(*x["text"].str(), false) == ids;
        ProbeLevels v; v.path = v.lens = v.choices = v.norms = true; v.threads = 5; m.look(v); m.reset(); const auto l = m.step(ids, 1); const std::vector<float> y(l.begin(), l.end()); Frame f; ensure(m.frame(f), "the probe returned nothing");
        const float best = std::ranges::max(y); double z = 0; for (const float a : y) z += std::exp(static_cast<double>(a) - best); double words = 0; for (usize i = 0; i < top.size(); ++i) words = std::max(words, std::abs(y[top[i]] - best - std::log(z) - *log[i].number())); const bool first = std::ranges::max_element(y) - y.begin() == top[0];
        double state = 0; usize worst = 0; for (usize w = 0; w < points; ++w) { const auto& at = p.writes[w]; const usize half = w > 0 && p.writes[w - 1].block == at.block ? 1 : w + 1 < points && p.writes[w + 1].block == at.block ? 0 : 1; const float *a = &f.path[(at.block * 2 + half) * D], *r = &want[(k * points + w) * D]; double d = 0, n = 0; for (usize i = 0; i < D; ++i) { d += (a[i] - r[i]) * (a[i] - r[i]); n += r[i] * r[i]; } if (const double g = std::sqrt(d / n); g > state) { state = g; worst = w; } }
        double eye = 0; if (const auto* heads = x["attention"].array(); heads && !f.threads.empty()) for (usize h = 0; h < p.heads; ++h) for (usize i = 0; i < std::min(Frame::THREADS, ids.size()); ++i) { const auto& w = f.threads[h * Frame::THREADS + i]; eye = std::max(eye, std::abs(w.weight - *(*(*heads)[h].array())[w.pos].number())); }
        // the last word of the lens and the choices are read by the probes: they must be the engine's own
        const bool lens = f.lens[(p.blocks - 1) * Frame::LENS].index == top[0] && f.choices[(ids.size() - 1 - f.choiceFrom) * Frame::LENS].index == top[0]; m.look({}); std::vector<u32> said; Session s(m, 0); s.run(ids, greedy.size(), {}, ~0u, nullptr, [&](u32 i) { said.push_back(i); return true; }); const usize same = static_cast<usize>(std::ranges::mismatch(said, greedy).in1 - said.begin());
        const bool ok = cut && first && lens && words < loose && state < loose && eye < loose && same == greedy.size(); bad += !ok;
        std::println("{} {:<34} tokens {}; ten first words within {:.1g}; states within {:.1g} (worst after write {}); attention within {:.1g}; {} of {} words written alike", ok ? "right" : "WRONG", "“" + t.text(std::span(ids).first(std::min<usize>(ids.size(), 7))) + "”", cut ? "alike" : "DIFFERENT", words, state, worst + 1, eye, same, greedy.size()); ++k;
    }
    ensure(bad == 0, "{} text(s) differ from the reference", bad); std::println("the model is computed as its reference does");
}

} // namespace halo
