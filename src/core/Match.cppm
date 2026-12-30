// Author: UnusMundusWave
//
// Halo — match: is a model computed as its reference implementation does? The tools/reference_*.py write what the reference finds on a few texts; this reads it and compares.
// A model enters Halo when this passes: tokens, likeliest words, state after every write, attention, and the words it writes without chance.
module;
#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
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
import halo.picture;
import halo.model;
import halo.muse;
import halo.session;
import halo.tokenizer;

export namespace halo {

inline void planCommand(const Plan& p) {
    std::println("{} ({}): {} blocks, a state of {} values, {} words, {} stream{}, {} heads", p.title, p.architecture, p.blocks, p.width, p.words, p.streams, p.streams > 1 ? "s" : "", p.heads);
    if (p.experts) std::println("{} experts per layer, {} at work for a token", p.experts, p.chosen); std::println("{}", p.letters());
    std::string l; for (const Part k : {Part::Table, Part::Attention, Part::Memory, Part::Dense, Part::Experts}) if (const usize n = p.count(k)) l += std::format("{}{} {}", l.empty() ? "" : ", ", n, name(k)); std::println("{} writes ({}), so {} points to read", p.writes.size(), l, p.points());
}

/// Writes the experts chosen for every token of the texts: [text][block][token][experts at work]. The reference reads them, to follow the same way at a tie.
inline void choicesCommand(Model& m, const std::string& texts, const std::string& out) {
    const auto b = readFile(texts); const auto all = parseJson(std::string(b.begin(), b.end())); ensure(all.array() != nullptr, "{}: a list expected", texts); const usize ten = m.plan().chosen; ensure(ten > 0, "this model has no experts"); JsonArray o; ProbeLevels v; v.routes = true; m.look(v);
    for (const auto& x : *all.array()) {
        std::vector<u32> ids; for (const auto& i : *x["ids"].array()) ids.push_back(static_cast<u32>(*i.natural())); m.reset(); std::vector<JsonArray> blocks; Frame f;
        for (usize i = 0; i < ids.size(); i += m.batch()) { m.step(std::span(ids).subspan(i, std::min(m.batch(), ids.size() - i)), 0); while (m.frame(f)) { blocks.resize(f.layers); for (usize l = 0; l < f.layers; ++l) for (usize n = 0; n < f.t; ++n) { JsonArray e; for (usize k = 0; k < ten; ++k) e.push_back(static_cast<u64>(f.experts[(l * f.t + n) * ten + k])); blocks[l].push_back(std::move(e)); } } }
        JsonArray w; for (auto& l : blocks) w.push_back(std::move(l)); o.push_back(std::move(w));
    }
    m.look({}); const auto s = dump(Json(std::move(o))); std::ofstream(out, std::ios::binary) << s; std::println("{}: the experts of {} texts", out, all.array()->size());
}

inline void draftsCommand(Muse& m, const std::string& texts, const std::string& seen, const std::string& out, usize every) {
    const auto b = readFile(texts); const auto all = parseJson(std::string(b.begin(), b.end())); ensure(all.array() != nullptr, "{}: a list expected", texts); const usize D = m.plan().width; std::vector<std::vector<u32>> ids; usize total = 0, at = 0; for (const auto& x : *all.array()) { auto& v = ids.emplace_back(); for (const auto& i : *x["ids"].array()) v.push_back(static_cast<u32>(*i.natural())); total += v.size(); }
    std::ifstream f(seen, std::ios::binary); std::vector<float> one(D); f.seekg(0, std::ios::end); const usize blocks = static_cast<usize>(f.tellg()) / 4 / D / total; ensure(blocks > 0, "{}: nothing to read", seen); JsonArray o;
    for (const auto& v : ids) {
        m.reset(); JsonArray rows; usize read = 0; for (usize p = every; p + 1 < v.size(); p += every) {
            std::vector<float> y((p - read) * blocks * D); for (usize k = 0; k < blocks; ++k) for (usize i = read; i < p; ++i) { f.seekg(static_cast<std::streamoff>(((k * total + at + i) * D) * 4)); f.read(reinterpret_cast<char*>(&y[((i - read) * blocks + k) * D]), static_cast<std::streamsize>(D * 4)); } ensure(f.good(), "{}: too short", seen); m.follow(y); read = p;
            JsonArray r; for (const u32 k : m.guess(v[p], m.drafts())) r.push_back(static_cast<u64>(k)); rows.push_back(std::move(r));
        }
        at += v.size(); o.push_back(std::move(rows));
    }
    std::ofstream(out, std::ios::binary) << dump(Json(std::move(o))); std::println("{}: the drafts after every {} words of {} texts", out, every, ids.size());
}

/// Throws when one of the figures leaves its bound. `loose`: largest gap allowed on a log-probability; on a state, relative to its size.
/// The reference gives the tokens, the ten likeliest words, the state after every write, and what is chosen without chance: a text (`greedy`), or the word after each token (`next`, with its `lead` over the second).
/// A text may show `images`, PNG or JPEG files: its tokens hold the mark of an image for each of its squares.
/// With the first blocks only, the states after their writes are compared. `detail`: the gap after each write: the first large one names the part to look at.
inline void matchCommand(Model& m, const Tokenizer& t, const std::string& ref, double loose, bool detail = false) {
    const auto b = readFile(ref + ".json"); const auto all = parseJson(std::string(b.begin(), b.end())); ensure(all.array() != nullptr, "{}.json: a list expected", ref); const auto raw = readFile(ref + ".f32"); const auto& p = m.plan(); const usize D = p.width, points = p.writes.size(), texts = all.array()->size();
    std::vector<float> want(raw.size() / 4); std::memcpy(want.data(), raw.data(), raw.size()); const usize held = want.size() / texts / D; ensure(texts > 0 && want.size() == texts * held * D && held >= points, "{}.f32: {} values for {} texts and {} writes", ref, want.size(), texts, points); const bool whole = held == points; usize bad = 0, k = 0;
    const auto natural = [](const Json& j) { std::vector<u32> v; if (j.array()) for (const auto& x : *j.array()) v.push_back(static_cast<u32>(*x.natural())); return v; }; const auto real = [](const Json& j) { std::vector<double> v; if (j.array()) for (const auto& x : *j.array()) v.push_back(*x.number()); return v; };
    const auto layer = std::ranges::find(p.writes, Part::Attention, &Write::part)->block; const auto best = [](std::span<const float> y) { return static_cast<u32>(std::ranges::max_element(y) - y.begin()); };
    for (const auto& x : *all.array()) {
        const auto plain = natural(x["ids"]), top = natural(x["top"]), greedy = natural(x["greedy"]), next = natural(x["next"]); const auto log = real(x["log"]), lead = real(x["lead"]); const bool cut = t.encode(*x["text"].str(), x["special"].boolean() && *x["special"].boolean()) == plain; auto ids = plain; std::vector<std::shared_ptr<Picture>> shown; if (const auto* files = x["images"].array()) { auto* album = m.album(); ensure(album != nullptr, "this text shows images: --mmproj expected"); usize at = 0; for (const auto& f : *files) { shown.push_back(album->open(bytesOf(std::span<const char>(readFile(*f.str()))))); const auto& squares = shown.back()->tokens; at = static_cast<usize>(std::find(ids.begin() + static_cast<std::ptrdiff_t>(at), ids.end(), album->mark) - ids.begin()); ensure(at + squares.size() <= ids.size() && std::ranges::equal(squares, std::span(ids).subspan(at, squares.size()), [&](u32 a, u32 b) { return b == (isPicture(a) ? album->mark : a); }), "{}: {} squares expected", *f.str(), squares.size()); std::ranges::copy(squares, ids.begin() + static_cast<std::ptrdiff_t>(at)); at += squares.size(); } } const usize step = m.batch();
        const usize watched = p.architecture == "gpt2" ? 5 : layer; ProbeLevels v; v.path = v.lens = v.choices = v.norms = v.routes = true; v.threads = static_cast<int>(watched); m.look(v); m.reset(); std::vector<float> y; for (usize i = 0; i < ids.size(); i += step) { const auto l = m.step(std::span(ids).subspan(i, std::min(step, ids.size() - i)), 1); y.assign(l.begin(), l.end()); } Frame f; bool got = false; while (m.frame(f)) got = true; ensure(got, "the probe returned nothing");
        const float high = std::ranges::max(y); double z = 0; for (const float a : y) z += std::exp(static_cast<double>(a) - high); double words = 0; if (whole) for (usize i = 0; i < top.size(); ++i) words = std::max(words, std::abs(y[top[i]] - high - std::log(z) - log[i])); const bool first = !whole || best(y) == top[0];
        double state = 0; usize worst = 0; std::string gaps; for (usize w = 0; w < points; ++w) { const float *a = &f.path[p.writes[w].row * D], *r = &want[(k * held + w) * D]; double d = 0, n = 0; for (usize i = 0; i < D; ++i) { d += (a[i] - r[i]) * (a[i] - r[i]); n += r[i] * r[i]; } const double g = std::sqrt(d / n); if (!(g <= state)) { state = g; worst = w; } if (detail) gaps += std::format(" {}{}:{:.1g}", name(p.writes[w].part)[0], p.writes[w].block, g); }
        double eye = 0; if (const auto* heads = x["attention"].array(); heads && !heads->empty() && !f.threads.empty()) for (usize h = 0; h < p.heads; ++h) for (usize i = 0; i < std::min(Frame::THREADS, ids.size()); ++i) { const auto& w = f.threads[h * Frame::THREADS + i]; eye = std::max(eye, std::abs(w.weight - *(*(*heads)[h].array())[w.pos].number())); }
        // the last word of the lens and the choices are read by the probes: they must be the engine's own
        const bool lens = f.lens[(p.blocks - 1) * Frame::LENS].index == best(y) && f.choices[(f.choices.size() / Frame::LENS - 1) * Frame::LENS].index == best(y); m.look({}); usize same = 0, asked = 0;
        if (whole && !greedy.empty()) { std::vector<u32> said; Session s(m, 0); s.run(ids, greedy.size(), {}, ~0u, nullptr, [&](u32 i) { said.push_back(i); return true; }); same = static_cast<usize>(std::ranges::mismatch(said, greedy).in1 - said.begin()); asked = greedy.size(); }
        if (whole && !next.empty()) { m.reset(); const usize from = ids.size() > 256 ? ids.size() - 64 : 0; for (usize i = 0; i < from; i += step) m.step(std::span(ids).subspan(i, std::min(step, from - i)), 0); for (usize i = from; i < ids.size(); ++i) { const auto l = m.step(std::span(ids).subspan(i, 1), 1); if (lead[i] > loose * 4) { ++asked; same += best(l) == next[i]; } } } // one token at a time, as when it writes; a tie is nobody's mistake
        const bool ok = cut && first && lens && words < loose && state < loose && eye < loose && same == asked && real(x["apart"]).empty(); bad += !ok;
        std::println("{} {:<34} tokens {}; ten first words within {:.1g}; states within {:.1g} (worst after write {}); attention within {:.1g}; {} of {} words alike", ok ? "right" : "WRONG", "“" + t.text(std::span(plain).first(std::min<usize>(plain.size(), 7))) + "”", cut ? "alike" : "DIFFERENT", words, state, worst + 1, eye, same, asked); ++k; if (const auto even = real(x["ties"]), off = real(x["apart"]); !even.empty() || !off.empty()) std::println("    experts: {} ties of {} choices, {:.1g} apart at most; {} other disagreements", even.size(), p.count(Part::Experts) * ids.size(), even.empty() ? 0. : std::ranges::max(even), off.size()); if (detail) std::println("   {}", gaps);
    }
    ensure(bad == 0, "{} text(s) differ from the reference", bad); std::println("{} writes in {} blocks, on {} texts: computed as in the reference", points, p.blocks, texts);
}

} // namespace halo
