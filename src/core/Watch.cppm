// Author: UnusMundusWave
//
// Halo — watch: trials of what looks at the engine. The probes tell the truth and change nothing; the study of meaning; the steering.
module;
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>
#include <functional>
#include <memory>
#include <print>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>
export module halo.watch;
import halo.util;
import halo.tokenizer;
import halo.engine;
import halo.session;
import halo.sense;
import halo.study;
import halo.galaxy;
import halo.districts;
import halo.source;

namespace halo {
inline double inner(std::span<const float> a, std::span<const float> b) { double s = 0; for (usize i = 0; i < a.size(); ++i) s += static_cast<double>(a[i]) * b[i]; return s; }
inline double timed(const std::function<void()>& f) { const auto t = std::chrono::steady_clock::now(); f(); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
inline double middle(std::vector<double> v) { std::ranges::sort(v); return v[v.size() / 2]; }
}

export namespace halo {

/// Do the figures of the probes agree with one another and with the engine? One short prompt, one step.
inline void truthCommand(Engine& e, const Tokenizer& t) {
    usize bad = 0; const auto tell = [&](bool ok, std::string what) { bad += !ok; std::println("  {} {}", ok ? "right" : "WRONG", what); }; const auto text = t.encode("The queen of France", false); std::vector<u32> ids{t.bos}; ids.insert(ids.end(), text.begin(), text.end()); const usize last = e.blocks() - 1, D = Engine::D; std::println("Truth of the probes, on {} tokens:", ids.size());
    usize attention = 0; while (attention < e.blocks() && e.kind(attention) != 1) ++attention; ensure(attention < e.blocks(), "no attention block among the loaded layers"); std::vector<std::vector<float>> d; std::vector<float> aims; for (const u32 id : {1500u, 25000u, 90000u}) { d.push_back(e.wordVector(id)); const auto v = e.fromValues(attention, d.back()); aims.insert(aims.end(), v.begin(), v.end()); }
    auto v = levelsOf("routes,norms,words,choices,path"); v.latent = static_cast<int>(last); v.threads = static_cast<int>(attention); v.flows = static_cast<int>(attention) - 1; e.aim(aims); e.look(v); e.reset(); const auto l = e.step(ids, 1); const std::vector<float> logits(l.begin(), l.end()); Frame f; ensure(e.frame(f), "the probe returned nothing"); const usize row = ids.size() - 1;
    const auto half = [&](usize b, usize h) { return std::span(f.path).subspan((b * 2 + h) * D, D); };
    { const auto best = argmax(logits); double z = 0; for (const float x : logits) z += std::exp(static_cast<double>(x) - logits[best]); const auto& u = f.lens[last * Frame::LENS]; const double p = -std::log(z); tell(u.index == best && std::abs(u.value - p) < 0.02, std::format("the first word of the last block is the engine's ({} and {}), log of its probability {:.4f} and {:.4f}; the probe goes through 16-bit inputs", u.index, best, u.value, p)); }
    { bool same = f.choices.size() == Frame::LENS; for (usize k = 0; same && k < Frame::LENS; ++k) same = f.choices[k].index == f.lens[last * Frame::LENS + k].index && f.choices[k].value == f.lens[last * Frame::LENS + k].value; tell(same && f.choiceFrom == row, "the choices of the last token are the words of the last block"); }
    { // three tokens at once, against the engine's own logits
        Frame g; e.reset(); e.step(std::span(ids).first(row - 2), 0); e.frame(g); const auto z = e.step(std::span(ids).subspan(row - 2, 3), 3); const std::vector<float> all(z.begin(), z.end()); ensure(e.frame(g), "the probe returned nothing"); bool ok = g.choices.size() == 3 * Frame::LENS && all.size() == 3 * Engine::VOCAB; for (usize k = 0; ok && k < 3; ++k) ok = g.choices[k * Frame::LENS].index == argmax(std::span(all).subspan(k * Engine::VOCAB, Engine::VOCAB)); tell(ok, "the first choice of each token of a small step is the engine's");
    }
    { bool same = true; for (usize i = 0; i < D; ++i) same &= f.latent[row * D + i] == half(last, 1)[i]; tell(same, "the end of the comet is the state of the last block, bit for bit"); }
    { double worst = 0; for (usize b = 0; b < f.layers; ++b) { double s = 0; for (usize k = 0; k < 10; ++k) s += f.weights[(b * f.t + row) * 10 + k]; worst = std::max(worst, std::abs(s - 1)); } std::println("  weights of the ten experts: largest gap between their sum and 1: {:.3g}", worst); }
    { // the score of a word is the product of its row of the head with the state: the gap between the two first words must be the engine's
        const auto a = f.lens[last * Frame::LENS].index, b = f.lens[last * Frame::LENS + 1].index; const auto x = e.wordVector(a), y = e.wordVector(b); const double got = inner(x, half(last, 1)) - inner(y, half(last, 1)), want = static_cast<double>(logits[a]) - logits[b]; tell(std::abs(got - want) < .1, std::format("the gap between the two first words is {:.3f} in the duel, {:.3f} in the engine", got, want)); }
    { double worst = 0; for (usize h = 0; h < Frame::HEADS; ++h) { double s = 0; for (usize k = 0; k < Frame::THREADS; ++k) s += f.threads[h * 8 + k].weight; worst = std::max(worst, std::abs(s - 1)); } tell(ids.size() > 8 || worst < 1e-4, std::format("the attention shares of a head add up to 1 (gap {:.2g})", worst)); }
    { // what the threads bring must explain how the mixer moved the state: three directions, two ratios free of the unknown norm
        const auto keep = e.keeps(attention), read = e.headFlows(); const auto gains = e.headGains(); std::array<double, 3> want{}, got{}; std::vector<float> x(D), before(D); for (usize i = 0; i < D; ++i) { x[i] = half(attention, 0)[i] / gains[i]; for (usize k = 0; k < 3; ++k) before[i] += read[k] * keep[k] * f.flows[k * D + i]; }
        for (usize a = 0; a < 3; ++a) { want[a] = inner(d[a], x); got[a] = inner(d[a], before); for (const auto& w : f.threads) got[a] += w.along[a]; } double off = 0; for (usize a = 1; a < 3; ++a) off = std::max(off, std::abs(got[a] / got[0] - want[a] / want[0]) / std::max(1e-3, std::abs(want[a] / want[0]))); tell(off < 0.02, std::format("what the threads bring explains the move of the state at block {} (relative gap {:.2g})", attention, off));
    }
    { double worst = 0; for (usize b = 0; b < e.blocks(); ++b) { double s = 0; for (usize k = 0; k < 3; ++k) { const double r = f.norms[(b * f.t + row) * 4 + k]; s += r * r * D; } const double n = f.norms[(b * f.t + row) * 4 + 3]; worst = std::max(worst, std::abs(std::sqrt(s) / n - 1)); } tell(worst < 1e-3, std::format("the norm is that of the three streams (gap {:.2g})", worst)); }
    e.look({}); e.aim({}); e.reset(); std::println("{}", bad ? std::format("{} check(s) failed", bad) : "every probe tells the truth");
}

/// Each level of the probes against none, in turn: same tokens, and what it costs.
inline void probesCommand(Session& s, const Tokenizer& t, usize n, usize repeats) {
    const auto& pl = s.e.plan(); const bool qwen = pl.architecture == "qwen4exp";
    const auto prompt = t.encode(qwen ? "<|im_start|>user\nExplain in five sentences why the sky is blue.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Explain in five sentences why the sky is blue.[/INST]", true);
    std::vector<u32> base; auto& e = s.e; usize attention = 0; while (attention + 1 < pl.blocks && (pl.kind(attention) != 1 || attention < pl.blocks / 2)) ++attention;
    const auto go = [&](std::vector<u32>& o) { o.clear(); const auto st = s.run(prompt, n, {}, ~0u, nullptr, [&](u32 i) { o.push_back(i); return true; }); return static_cast<double>(st.gen) / st.genS; }; go(base); go(base);
    std::atomic<usize> frames = 0, gotGdp = 0, gotFlows = 0;
    std::jthread reader([&](std::stop_token stop) { Frame f; while (!stop.stop_requested()) { if (!e.frame(f)) std::this_thread::sleep_for(std::chrono::milliseconds(2)); else { ++frames; if (!f.gdp.empty()) ++gotGdp; if (!f.flows.empty()) ++gotFlows; } } });
    std::println("| Level | without: median (min to max) | with: median (min to max) | time gap per token | same tokens |\n|---|---|---|---|---|");
    const std::string b = std::to_string(attention); for (const std::string level : {std::string("(none)"), std::string("timings"), std::string("routes"), std::string("norms"), "units=" + b, std::string("state=0"), "indexer=" + b, "streams=" + b, "latent=" + b, "attention=" + b, std::string("path"), std::string("choices"), std::string("words"), "routes,norms,timings,words,path,units=" + b + ",state=0,indexer=" + b + ",streams=" + b + ",latent=" + b + ",attention=" + b}) {
        std::vector<double> off, on; bool same = true; std::vector<u32> o; const auto v = level == "(none)" ? ProbeLevels{} : levelsOf(level); for (usize r = 0; r < repeats; ++r) for (const bool first : {r % 2 == 0, r % 2 != 0}) { e.look(first ? ProbeLevels{} : v); (first ? off : on).push_back(go(o)); same &= o == base; } e.look({});
        const auto show = [](std::vector<double> x) { const double m = middle(x); return std::format("{:.2f} ({:.2f} to {:.2f})", m, *std::ranges::min_element(x), *std::ranges::max_element(x)); }; std::println("| {} | {} | {} | {:+.2f} ms, {:+.1f} % | {} |", level, show(off), show(on), 1000 / middle(on) - 1000 / middle(off), (middle(off) / middle(on) - 1) * 100, same ? "yes" : "NO"); std::fflush(stdout);
    }
    std::println("frames received: {}, with memory state: {}, with raw streams: {}", frames.load(), gotGdp.load(), gotFlows.load());
}

/// The output head: whole, filtered, and with a filter so wide that it overflows. Same tokens; time of each, in turn.
inline void headCommand(Session& s, const Tokenizer& t, usize n, usize repeats) {
    const auto prompt = t.encode("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Explain in five sentences why the sky is blue.[/INST]", true); struct Way { const char* name; bool sieve; float widen; std::vector<double> ms, rate; std::array<usize, 2> filtered; bool same; }; std::vector<u32> base; Way ways[] = {{"whole", false, 0, {}, {}, {}, true}, {"filtered", true, 0, {}, {}, {}, true}, {"filter overflowed, back to the whole head", true, 200, {}, {}, {}, true}};
    for (usize r = 0; r < repeats; ++r) for (usize k = 0; k < 3; ++k) {
        auto& w = ways[(k + r) % 3]; s.sieve = w.sieve; s.widen = w.widen; s.filtered = {}; Profile p; std::vector<u32> o; const auto st = s.run(prompt, n, {}, ~0u, &p, [&](u32 i) { o.push_back(i); return true; }); double us = 0; for (const auto& [name, u] : p) if (name == "head") us += u; if (base.empty()) base = o; w.same &= o == base; w.filtered = s.filtered; w.ms.push_back(us / 1e3 / static_cast<double>(st.gen)); w.rate.push_back(static_cast<double>(st.gen) / st.genS);
    }
    s.sieve = true; s.widen = 0; std::println("| Head | time per token: median (min to max) | t/s, timers on | positions filtered, computed again in full | same tokens |\n|---|---|---|---|---|"); for (auto& w : ways) std::println("| {} | {:.2f} ms ({:.2f} to {:.2f}) | {:.2f} | {}, {} | {} |", w.name, middle(w.ms), std::ranges::min(w.ms), std::ranges::max(w.ms), middle(w.rate), w.filtered[0], w.filtered[1], w.same ? "yes" : "NO");
}

/// The galaxy at one block: do words of one theme gather, are the shifts alike, are the series in order, where do the analogies land among thousands of words?
inline void galaxyCommand(Model& e, const Tokenizer& t, std::span<const usize> blocks, usize dust) {
    const auto s = study(e, t, {}, [](usize, usize) { return true; }); std::vector<usize> all(blocks.begin(), blocks.end()); if (all.empty()) all.push_back(s->bestAnalogies());
    for (const usize b : all) {
        std::shared_ptr<const Galaxy> g; const double time = timed([&] { g = galaxy(e, t, b, dust, [](usize, usize) { return true; }); }); std::println("block {}: {} words in {:.1f} s; nearest word of the same theme {:.1f} % (by chance {:.1f} %)", b, g->count(), time, g->purity() * 100, g->chance() * 100);
        for (usize r = 0; r < std::size(RELATIONS); ++r) { const auto& x = g->shifts()[r]; std::println("  {:<26} cosine of the shifts {:.2f}, mixed pairs {:.2f}, ends found {}/{}", RELATIONS[r].name, x.cosine, x.mixed, x.found, Galaxy::pairsOf(r).size()); }
        for (usize r = 0; r < std::size(SERIES); ++r) std::println("  {:<26} nearest one is the next or the previous: {}/{}; three axes show {:.0f} %", SERIES[r].name, g->inOrder()[r], Galaxy::seriesOf(r).size(), g->shot(Galaxy::Shape, r, nullptr).data[0] * 100);
        std::array<usize, 3> hits{}; std::string l; for (usize i = 0; i < Sense::COUNT; ++i) { const usize r = g->rank(*s, i); hits[0] += r == 1; hits[1] += r <= 5; hits[2] += r <= 20; l += std::format(" {}={}", ANALOGIES[i].d, r); } std::println("  analogies among all these words: first {}, in the first 5 {}, in the first 20 {}, out of {}\n   {}", hits[0], hits[1], hits[2], Sense::COUNT, l); std::fflush(stdout);
    }
}
/// Do experts specialise by kind of text? The first texts place them, the second ones judge. `layers` prints the figures of each layer.
inline void districtsCommand(Model& e, const Tokenizer& t) {
    std::shared_ptr<const Districts> d; const double time = timed([&] { d = districts(e, t, [](usize, usize) { return true; }); }); const auto& s = d->shares(); const usize n = s.size() / Districts::COUNT, layers = n / Districts::EXPERTS;
    std::println("{} texts read in {:.1f} s\nexperts that give more than half of their work to one kind of text: {:.1f} %\nshare of their work that stays there on six other texts: {:.1f} % (chance {:.1f} %)\nkinds recognised from the experts alone: {} of {}", Districts::texts(), time, d->special() * 100, d->holds() * 100, 100. / Districts::COUNT, d->named(), Districts::COUNT);
    for (usize q = 0; q < Districts::COUNT; ++q) { usize own = 0; for (usize x = 0; x < n; ++x) own += s[q * n + x] > .5f; std::println("  {:<12} {:>5} experts of its own", DOMAINS[q].name, own); }
    std::string l; for (usize k = 0; k < layers; ++k) { usize own = 0; for (usize x = 0; x < Districts::EXPERTS; ++x) for (usize q = 0; q < Districts::COUNT; ++q) own += s[q * n + k * Districts::EXPERTS + x] > .5f; l += std::format(" {}", own); } std::println("  by layer, out of {}:{}", Districts::EXPERTS, l);
}

/// The study with several texts before the words: how many analogies hold, where, and how reliable the axes are. Then the steering, style by style.
inline void senseCommand(Model& e, const Tokenizer& t, std::span<const std::string> before, std::span<const usize> pushes, std::span<const float> strengths, usize n, const std::string& question) {
    std::shared_ptr<const Sense> s; for (const auto& b : before) {
        const double time = timed([&] { s = study(e, t, {pushes[0], b}, [](usize, usize) { return true; }); }); std::println("before the word “{}”: study in {:.1f} s\n  analogies right, block by block (in brackets: the third word alone)", b, time); std::string l; for (usize k = 0; k < s->blocks(); ++k) l += std::format("{}{} ({})", k ? ", " : "  ", s->hits(k), s->chance(k)); std::println("{}", l);
        for (usize a = 0; a < Sense::AXES; ++a) { l = std::format("  {} / {} :", AXES_OF_SENSE[a].low, AXES_OF_SENSE[a].high); for (usize k = 0; k < s->blocks(); k += 3) l += std::format(" {:.0f}", s->trust(a, k) * 100); std::println("{}", l); } const usize best = s->bestAnalogies(); std::println("  best block for the analogies: {}; for the compass: {}", best, s->bestCompass());
        for (u32 g = 0; g < GROUPS.size(); ++g) { l = std::format("  {} :", GROUPS[g]); for (usize i = 0; i < Sense::COUNT; ++i) if (ANALOGIES[i].group == g) l += std::format(" {}={}", ANALOGIES[i].d, s->rank(i, best)); std::println("{}", l); } std::fflush(stdout);
    }
    const bool qwen = e.plan().architecture == "qwen4exp";
    const auto prompt = t.encode(qwen ? "<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]" + question + "[/INST][THINK]I will answer.[/THINK]", true); Session r(e, 2); const auto say = [&] { std::vector<u32> o; r.run(prompt, n, {}, t.eos, nullptr, [&](u32 i) { o.push_back(i); return true; }); std::string x = t.text(o); std::ranges::replace(x, '\n', ' '); return x; }; e.look({}); if (n > 0) std::println("\nwithout steering: {}", say());
    for (const usize p : pushes) { if (n == 0) break; if (p != s->pushBlock()) s = study(e, t, {p, before.back()}, [](usize, usize) { return true; }); e.look({}); for (usize k = 0; k < Sense::STYLES; ++k) for (const float x : strengths) { std::array<float, Sense::STYLES> f{}; f[k] = x; e.steer(p, s->steering(f), 1); std::println("block {}, {} {}: {}", p, STYLES_OF_SENSE[k].name, x, say()); std::fflush(stdout); } e.straight(); }
}

} // namespace halo
