// Author: UnusMundusWave
//
// Halo — lab: two experiments on a whole model. The first one gives it the attention memory of one text and the recurrent memory of another, and looks at what comes from each.
// The second one listens to every expert, silences a few of them, and looks at what is left of the model. Both carry their own checks.
module;
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <functional>
#include <numeric>
#include <print>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>
export module halo.lab;
import halo.util;
import halo.json;
import halo.tokenizer;
import halo.chat;
import halo.engine;
import halo.session;
import halo.probe;
import halo.districts;

export namespace halo {

// --- the two memories ----------------------------------------------------------------------------------------------------------
struct Tongue { const char* name; std::array<const char*, 4> words; }; // words that tell the language of a short sentence
inline constexpr std::array TONGUES{Tongue{"French", {"le", "est", "vous", "du"}}, Tongue{"German", {"der", "ist", "lautet", "das"}}, Tongue{"Spanish", {"el", "es", "código", "los"}}, Tongue{"Italian", {"il", "è", "codice", "di"}}, Tongue{"Portuguese", {"o", "é", "código", "um"}}, Tongue{"English", {"the", "is", "code", "of"}}};
/// The language of a sentence, by its commonest words; none when two of them are as likely.
inline int tongueOf(const std::string& s) {
    std::string w; std::array<int, TONGUES.size()> n{}; const auto end = [&] { for (usize k = 0; k < TONGUES.size(); ++k) for (const char* x : TONGUES[k].words) n[k] += w == x; w.clear(); }; for (const char c : s) { const auto u = static_cast<unsigned char>(c); if (u >= 128 || (c >= 'a' && c <= 'z')) w += c; else if (c >= 'A' && c <= 'Z') w += static_cast<char>(c + 32); else end(); } end();
    const auto top = std::ranges::max_element(n); return *top == 0 || std::ranges::count(n, *top) > 1 ? -1 : static_cast<int>(top - n.begin());
}
struct Trial { usize first, second; const char *one, *two; }; // two languages, two codes
inline constexpr std::array TRIALS{Trial{0, 1, "4172", "8365"}, Trial{2, 3, "5914", "2703"}, Trial{1, 2, "3086", "9541"}, Trial{3, 0, "7429", "1658"}, Trial{5, 0, "6237", "4890"}, Trial{1, 3, "2951", "7604"}, Trial{2, 0, "8143", "3527"}, Trial{5, 1, "1796", "6048"}, Trial{3, 2, "9382", "5160"}, Trial{0, 5, "2615", "8947"}, Trial{1, 5, "7053", "4218"}, Trial{2, 5, "6480", "3719"}};
/// Where the two memories of a run come from; -1: this one is left empty.
struct Way { const char* name; int attention, recurrence; };
inline constexpr std::array WAYS{Way{"all from A", 0, 0}, Way{"all from B", 1, 1}, Way{"attention of A, recurrence of B", 0, 1}, Way{"attention of B, recurrence of A", 1, 0}, Way{"attention of A alone", 0, -1}};

/// `progress` returns false to give up. On the engine thread.
inline Json memories(Engine& e, const Tokenizer& t, const Chat& chat, const std::function<bool(usize, usize)>& progress) {
    static constexpr const char* ask = "What is the code? Answer with one short sentence."; JsonArray cases; usize done = 0; std::array<std::array<usize, 4>, WAYS.size()> sum{}; e.look({}); // counts: code of the attention, code of the recurrence, language of the attention, language of the recurrence
    for (const auto& x : TRIALS) {
        const auto whole = [&](usize tongue, const char* code) { const std::string told = std::format("The code is {}. From now on, write every answer in {}.", code, TONGUES[tongue].name); return chat.render(JsonObject{{"messages", JsonArray{JsonObject{{"role", "user"}, {"content", told}}, JsonObject{{"role", "assistant"}, {"content", "OK."}}, JsonObject{{"role", "user"}, {"content", ask}}}}, {"reasoning_effort", "low"}, {"enable_thinking", false}}); };
        const std::array texts{whole(x.first, x.one), whole(x.second, x.two)}; std::array<std::vector<u32>, 2> ids; std::array<usize, 2> cut{}; for (usize k = 0; k < 2; ++k) { ids[k] = t.encode(texts[k], true); const auto head = t.encode(std::string_view(texts[k]).substr(0, texts[k].rfind(ask)), true); cut[k] = static_cast<usize>(std::ranges::mismatch(ids[k], head).in1 - ids[k].begin()); }
        const bool same = cut[0] == cut[1] && std::ranges::equal(std::span(ids[0]).subspan(cut[0]), std::span(ids[1]).subspan(cut[1])); JsonArray runs; if (!same) { done += WAYS.size(); cases.push_back(JsonObject{{"skipped", "the two texts have different lengths"}}); continue; }
        auto end = std::vector(ids[0].begin() + static_cast<std::ptrdiff_t>(cut[0]), ids[0].end()); if (tailOf(ids[0], t.signs) == Tail::None && t.signs.think != Signs::NONE) { end.push_back(t.signs.think); end.push_back(t.signs.thinkEnd); } const usize n = cut[0];
        e.blank(2); for (usize k = 0; k < 2; ++k) { e.reset(); e.step(std::span(ids[k]).first(n), 0); e.snapshot(k, {}); }
        for (usize w = 0; w < WAYS.size(); ++w) {
            // the caches of the attention stay where the last reading left them; the state of the recurrence is then put in their place
            e.reset(); e.step(std::span(ids[static_cast<usize>(WAYS[w].attention)]).first(n), 0); e.snapshot(WAYS[w].recurrence < 0 ? 2 : static_cast<usize>(WAYS[w].recurrence), n);
            std::vector<u32> said; auto l = e.step(end, 1); for (usize k = 0; k < 32; ++k) { const u32 next = argmax(l); if (next == t.eos) break; said.push_back(next); l = e.step({&next, 1}, 1); }
            const auto text = t.text(said); const int one = text.contains(x.one), two = text.contains(x.two), code = one == two ? -1 : two, tongue = tongueOf(text), language = tongue < 0 ? -1 : static_cast<usize>(tongue) == x.first ? 0 : static_cast<usize>(tongue) == x.second ? 1 : 2;
            sum[w][0] += code == WAYS[w].attention; sum[w][1] += code >= 0 && code == WAYS[w].recurrence; sum[w][2] += language == WAYS[w].attention; sum[w][3] += language >= 0 && language == WAYS[w].recurrence;
            runs.push_back(JsonObject{{"attention", WAYS[w].attention}, {"recurrence", WAYS[w].recurrence}, {"text", text}, {"code", code}, {"language", language}, {"tongue", tongue < 0 ? "" : TONGUES[static_cast<usize>(tongue)].name}}); ensure(progress(++done, TRIALS.size() * WAYS.size()), "study interrupted");
        }
        cases.push_back(JsonObject{{"codes", JsonArray{x.one, x.two}}, {"languages", JsonArray{TONGUES[x.first].name, TONGUES[x.second].name}}, {"tokens", static_cast<u64>(n)}, {"runs", std::move(runs)}});
    }
    e.reset(); JsonArray ways; for (usize w = 0; w < WAYS.size(); ++w) ways.push_back(JsonObject{{"name", WAYS[w].name}, {"attention", WAYS[w].attention}, {"recurrence", WAYS[w].recurrence}, {"codeOfAttention", static_cast<u64>(sum[w][0])}, {"codeOfRecurrence", static_cast<u64>(sum[w][1])}, {"languageOfAttention", static_cast<u64>(sum[w][2])}, {"languageOfRecurrence", static_cast<u64>(sum[w][3])}});
    return JsonObject{{"simulated", false}, {"ask", ask}, {"ways", std::move(ways)}, {"cases", std::move(cases)}};
}
inline void memoriesCommand(Engine& e, const Tokenizer& t, const Chat& chat, const std::function<void(const std::string&)>& save) {
    const auto r = memories(e, t, chat, [](usize, usize) { return true; }); usize count = 0; for (const auto& c : *r["cases"].array()) { if (const auto* s = c["skipped"].str()) { std::println("skipped: {}", *s); continue; } ++count; std::println("\nA: {}, {}   B: {}, {}   ({} tokens)", *c["codes"].array()->at(0).str(), *c["languages"].array()->at(0).str(), *c["codes"].array()->at(1).str(), *c["languages"].array()->at(1).str(), static_cast<u64>(*c["tokens"].number())); usize w = 0; for (const auto& x : *c["runs"].array()) std::println("  {:<32} {}", WAYS[w++].name, *x["text"].str()); }
    std::println("\n| Memories | code of the attention | code of the recurrence | language of the attention | language of the recurrence |\n|---|---|---|---|---|"); for (const auto& w : *r["ways"].array()) { const auto n = [&](const char* k) { return static_cast<u64>(*w[k].number()); }; std::println("| {} | {}/{} | {}/{} | {}/{} | {}/{} |", *w["name"].str(), n("codeOfAttention"), count, n("codeOfRecurrence"), count, n("languageOfAttention"), count, n("languageOfRecurrence"), count); } save(dump(r));
}

// --- the pillars ---------------------------------------------------------------------------------------------------------------
using Expert = std::pair<usize, u32>; // MoE layer, number

/// Mean surprise of the model on the second texts of the domains, in nats per token, and what it writes then.
struct Left { double loss = 0; std::string text; double again = 0; };
inline Left left(Engine& e, const Tokenizer& t, const Chat& chat) {
    double s = 0; usize n = 0; for (usize i = Districts::COUNT; i < Districts::texts(); ++i) { std::vector<u32> ids{t.bos}; const auto w = t.encode(Districts::text(i), false); ids.insert(ids.end(), w.begin(), w.end()); e.reset(); for (usize at = 0; at + 1 < ids.size(); at += 4) { const usize k = std::min<usize>(4, ids.size() - 1 - at); const auto l = e.step(std::span(ids).subspan(at, k), k); const usize V = l.size() / k; std::array<double, 4> z{}; for (usize q = 0; q < k; ++q) { const auto r = l.subspan(q * V, V); const float top = r[argmax(r)]; double all = 0; for (const float x : r) all += std::exp(static_cast<double>(x) - top); z[q] = std::log(all) + top - r[ids[at + q + 1]]; } for (usize q = 0; q < k; ++q) s += z[q]; n += k; } }
    Left o; o.loss = s / static_cast<double>(n); auto ids = t.encode(chat.render(JsonObject{{"messages", JsonArray{JsonObject{{"role", "user"}, {"content", "Explain in three sentences why the sky is blue."}}}}, {"reasoning_effort", "low"}, {"enable_thinking", false}}), true); if (tailOf(ids, t.signs) == Tail::None && t.signs.think != Signs::NONE) { ids.push_back(t.signs.think); ids.push_back(t.signs.thinkEnd); }
    e.reset(); auto l = e.step(ids, 1); std::vector<u32> said; for (usize k = 0; k < 64; ++k) { const u32 next = argmax(l); if (next == t.eos) break; said.push_back(next); l = e.step({&next, 1}, 1); } o.text = t.text(said); std::set<std::array<u32, 3>> seen; usize twice = 0; for (usize k = 0; k + 3 <= said.size(); ++k) twice += !seen.insert({said[k], said[k + 1], said[k + 2]}).second; o.again = said.size() > 3 ? static_cast<double>(twice) / static_cast<double>(said.size() - 2) : 0; return o;
}

/// Listens to every expert on the first texts, then silences the loudest, the busiest, and as many taken by chance in the same layers.
inline Json pillars(Engine& e, const Tokenizer& t, const Chat& chat, const std::function<bool(usize, usize)>& progress) {
    constexpr usize X = Districts::EXPERTS, PER = Districts::PER; ProbeLevels v; v.routes = true; e.silence({}); e.look(v); e.listen(true); Frame f; while (e.frame(f)) {} std::vector<float> loud, calls; usize layers = 0, tokens = 0, step = 0; std::vector<std::vector<u32>> texts; for (usize i = 0; i < Districts::COUNT; ++i) { texts.push_back({t.bos}); const auto w = t.encode(Districts::text(i), false); texts.back().insert(texts.back().end(), w.begin(), w.end()); }
    static constexpr std::array<usize, 4> SIZES{3, 10, 30, 100}; const usize total = std::accumulate(texts.begin(), texts.end(), usize{0}, [](usize s, const auto& x) { return s + x.size(); }), tests = 1 + SIZES.size() * 4, all = total + tests * 60;
    for (const auto& ids : texts) { e.reset(); for (usize i = 0; i < ids.size(); ++i) {
        e.step(std::span(ids).subspan(i, 1), 0); ensure(e.frame(f), "the probe returned nothing"); if (loud.empty()) { layers = f.layers; loud.resize(layers * X); calls.resize(layers * X); } const auto h = e.heard(); ++step; if (step % 16 == 0) ensure(progress(step, all), "study interrupted");
        if (i == 0) continue; /* the first token is the same for every text */ ++tokens; for (usize l = 0; l < layers; ++l) for (usize k = 0; k < PER; ++k) { const usize x = l * X + f.experts[l * PER + k]; loud[x] = std::max(loud[x], h[l * PER + k]); calls[x] += 1; }
    } }
    e.listen(false); e.look({}); const auto order = [&](const std::vector<float>& by) { std::vector<u32> o(by.size()); std::iota(o.begin(), o.end(), 0u); std::ranges::stable_sort(o, std::greater{}, [&](u32 i) { return by[i]; }); return o; }; const auto loudest = order(loud), busiest = order(calls); const auto whole = left(e, t, chat); std::mt19937 chance(1);
    JsonArray out; usize done = 1; const auto round = [](double x) { return std::round(x * 1e4) / 1e4; }; const auto test = [&](const char* kind, std::span<const u32> who) { std::vector<Expert> x; JsonArray list; for (const u32 i : who) { x.emplace_back(i / X, static_cast<u32>(i % X)); if (list.size() < 100) list.push_back(static_cast<u64>(i)); } e.silence(x); const auto r = left(e, t, chat); out.push_back(JsonObject{{"kind", kind}, {"count", static_cast<u64>(who.size())}, {"experts", std::move(list)}, {"loss", round(r.loss)}, {"text", r.text}, {"again", round(r.again)}}); ++done; ensure(progress(total + done * 60, all), "study interrupted"); };
    out.push_back(JsonObject{{"kind", "whole"}, {"count", 0}, {"experts", JsonArray{}}, {"loss", round(whole.loss)}, {"text", whole.text}, {"again", round(whole.again)}});
    try { for (const usize n : SIZES) { const auto first = std::span(loudest).first(n); test("loudest", first); test("busiest", std::span(busiest).first(n)); for (int again = 0; again < 2; ++again) { std::set<u32> taken; for (const u32 i : first) for (;;) { const u32 j = static_cast<u32>(i / X * X + chance() % X); if (calls[j] > 0 && !std::ranges::contains(first, j) && taken.insert(j).second) break; } test("chance", std::vector<u32>(taken.begin(), taken.end())); } } } catch (...) { e.silence({}); e.reset(); throw; }
    e.silence({}); e.reset(); JsonArray l, c; for (const float x : loud) l.push_back(std::round(static_cast<double>(x) * 1e3) / 1e3); for (const float x : calls) c.push_back(static_cast<u64>(x)); return JsonObject{{"simulated", false}, {"layers", static_cast<u64>(layers)}, {"experts", static_cast<u64>(X)}, {"tokens", static_cast<u64>(tokens)}, {"loud", std::move(l)}, {"calls", std::move(c)}, {"tests", std::move(out)}};
}
inline void pillarsCommand(Engine& e, const Tokenizer& t, const Chat& chat, const std::function<void(const std::string&)>& save) {
    const auto r = pillars(e, t, chat, [](usize, usize) { return true; }); std::vector<double> loud, calls; for (const auto& x : *r["loud"].array()) loud.push_back(*x.number()); for (const auto& x : *r["calls"].array()) calls.push_back(*x.number()); const usize X = Districts::EXPERTS; const auto show = [&](const char* what, const std::vector<double>& by, const std::vector<double>& other) { std::vector<usize> o(by.size()); std::iota(o.begin(), o.end(), usize{0}); std::ranges::stable_sort(o, std::greater{}, [&](usize i) { return by[i]; }); std::print("{}:", what); for (usize k = 0; k < 15; ++k) std::print(" {}/{}={:.3g} ({:.3g})", o[k] / X, o[k] % X, by[o[k]], other[o[k]]); auto s = by; std::ranges::sort(s); std::println("\n  median {:.3g}, 99.5th centile {:.3g}, largest {:.3g}; never called: {}", s[s.size() / 2], s[s.size() * 995 / 1000], s.back(), std::ranges::count(calls, 0.)); };
    std::println("{} experts heard over {} tokens (layer/expert)", loud.size(), static_cast<u64>(*r["tokens"].number())); show("loudest, and their calls", loud, calls); show("busiest, and their largest output", calls, loud); std::println("\n| Silenced | how many | loss, nats per token | repeated | what it writes |\n|---|---|---|---|---|"); for (const auto& x : *r["tests"].array()) { auto s = *x["text"].str(); std::ranges::replace(s, '\n', ' '); std::println("| {} | {} | {:.3f} | {:.0f} % | {} |", *x["kind"].str(), static_cast<u64>(*x["count"].number()), *x["loss"].number(), *x["again"].number() * 100, s); } save(dump(r));
}

} // namespace halo
