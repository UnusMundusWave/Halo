// Author: UnusMundusWave
//
// Halo — demo: a source without a model, for the work on the interface and its tests. Every figure is made up, and the interface says so.
module;
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <format>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
export module halo.demo;
import halo.util;
import halo.tokenizer;
import halo.json;
import halo.engine;
import halo.session;
import halo.host;
import halo.source;
import halo.sense;
import halo.galaxy;
import halo.districts;

export namespace halo {

/// The shapes the simulated data can take: one per architecture, so that the views can be tried and tested on each of them.
inline Description shapeOf(std::string_view name) {
    Description d{.simulated = true, .ready = true, .model = "Demonstration without a model", .device = "no GPU used", .formats = "simulated data", .ctx = 32768, .drafts = 3, .signs = {34, 35, Signs::NONE, Signs::NONE}};
    if (name == "gpt2") { d.kinds.assign(12, 4); d.units.assign(12, 3072); d.ctx = 1024; d.drafts = 0; d.memory = "memory"; d.width = 768; d.words = 50257; d.experts = d.chosen = 0; d.heads = 12; d.streams = 1; d.probes = "norms,timings,words,choices,units,latent,path,attention,pushes"; d.meaning = d.chats = false; }
    else if (name == "qwen4exp") { for (usize i = 0; i < 48; ++i) d.kinds.push_back(i % 4 == 3 ? 1 : 0); d.units.assign(48, 640); d.drafts = 4; d.memory = "memory"; d.width = 2560; d.words = 248320; d.heads = 24; d.streams = 4; d.memoryHeads = 48; d.memoryLines = 128; d.probes = "routes,norms,timings,words,choices,units,state,indexer,latent,path,attention,streams"; d.meaning = true; }
    else { ensure(name.empty() || name == "nemochonk", "no simulated data for “{}”: nemochonk, gpt2 or qwen4exp", name); for (usize i = 0; i < 40; ++i) { d.kinds.push_back(i < 2 || i >= 38 ? 2 : i == 2 || i == 6 || i == 11 || i == 16 || i == 21 || i == 26 || i == 31 || i == 35 ? 3 : i == 3 || i == 7 || i == 12 || i == 17 || i == 22 || i == 27 || i == 32 || i == 36 ? 1 : 0); d.units.push_back(d.kinds[i] < 2 ? 4096 : d.kinds[i] == 2 ? 12288 : 0); } }
    return d;
}

class Demo : public Source {
public:
    /// `pace`: 1 for about 50 tokens per second, 0 for as fast as possible (tests).
    /// `begins`: as for the host, on the thread of the source.
    explicit Demo(double pace = 1, std::function<void(const Job&, u64)> begins = {}, std::string_view shape = {}) : shape_(shapeOf(shape)), BLOCKS(shape_.kinds.size()), D(shape_.width), LAYERS(static_cast<usize>(std::ranges::count_if(shape_.kinds, [](u32 k) { return k < 2; }))), EXPERTS(shape_.experts), PER(shape_.chosen), drafts_(std::min<usize>(2, shape_.drafts)), pace_(pace), begins_(std::move(begins)), gdp_(shape_.memoryHeads * shape_.memoryLines, 0.f) {
        words_ = {"</s>", "<s>"}; words_.resize(100); /* like the real vocabulary: control tokens first */ for (const auto& w : cut(text_)) id(w); thread_ = std::jthread([this](std::stop_token s) { loop(s); });
    }
    ~Demo() override { thread_.request_stop(); wake_.notify_all(); }

    Description describe() override { return shape_; }
    bool frame(Frame& f) override { const std::scoped_lock l(m_); if (ready_.empty()) return false; f = std::move(ready_.front()); ready_.pop_front(); return true; }
    u64 lost() override { return lost_; }
    void look(const ProbeLevels& v) override { const std::scoped_lock l(m_); levels_ = v; }
    void drafts(usize n) override { drafts_ = std::min<usize>(n, shape_.drafts); }
    void submit(Job j) override { { const std::scoped_lock l(m_); jobs_.push_back(std::move(j)); } wake_.notify_all(); }
    std::vector<u32> encode(const Json& b) override { std::vector<u32> o{1}; const auto* a = b["messages"].array(); ensure(a && !a->empty(), "no message"); const std::scoped_lock l(m_); for (const auto& m : *a) if (const auto* s = m["content"].str()) for (const auto& w : cut(*s)) o.push_back(id(w)); return o; }
    std::string word(u32 i) override { const std::scoped_lock l(m_); return i < words_.size() ? words_[i] : std::string("?"); }
    u32 eos() override { return 0; }
    std::vector<u32> tokens(const std::string& s) override { const std::scoped_lock l(m_); std::vector<u32> o; for (const auto& w : cut(s)) o.push_back(id(w)); return o; }
    std::vector<float> wordVector(u32 i) override { return noise(i * 7919ull + 1); }
    void study(std::function<void(usize, usize)> progress, std::function<void(std::shared_ptr<const Sense>, const std::string&)> done) override { { const std::scoped_lock l(m_); chores_.push_back([this, progress = std::move(progress), done = std::move(done)] { learn(progress, done); }); } wake_.notify_all(); }
    /// Made-up units: a few groups of neighbours in each block.
    std::vector<float> patterns(usize block) override { const usize n = PER ? (shape_.kinds[block] < 2 ? EXPERTS : 0) : shape_.units[block]; std::vector<float> o; o.reserve(n * D); for (usize k = 0; k < n; ++k) { auto v = noise(block * 100003ull + k + 700000); addTo(v.data(), .5f, noise(block * 31 + k % 7 + 710000).data(), D); const float s = 1 / std::sqrt(dotOf(v.data(), v.data(), D)); for (float& x : v) x *= s; o.insert(o.end(), v.begin(), v.end()); } return o; }
    void steer(usize block, std::vector<float> v) override { const std::scoped_lock l(m_); pushAt_ = block; push_ = std::move(v); }
    void aim(usize, std::vector<float>) override {}
    void domains(std::function<void(usize, usize)> progress, std::function<void(std::shared_ptr<const Districts>, const std::string&)> done) override { { const std::scoped_lock l(m_); chores_.push_back([this, progress = std::move(progress), done = std::move(done)] { sort(progress, done); }); } wake_.notify_all(); }
    void stars(usize block, std::function<void(usize, usize)> progress, std::function<void(std::shared_ptr<const Galaxy>, const std::string&)> done) override { { const std::scoped_lock l(m_); chores_.push_back([this, block, progress = std::move(progress), done = std::move(done)] { scatter(block, progress, done); }); } wake_.notify_all(); }

private:
    const Description shape_; const usize BLOCKS, D, LAYERS, EXPERTS, PER; // LAYERS: the blocks with experts
    const std::string text_ = shape_.streams == 3 ? std::string(TEXT) : std::format("This is a demonstration: no model is running and every measurement is simulated. Each token goes through {} blocks.{} The curves rise and fall. Each head reads some of the words that came before. The cloud shows the hidden states: two tokens close together there have a similar meaning. ", BLOCKS, PER ? std::format(" In {} of them, a router picks {} experts out of {}.", LAYERS, PER, EXPERTS) : std::string());
    static constexpr std::string_view TEXT = "This is a demonstration: no model is running and every measurement is simulated. Each token goes through forty blocks. In twenty-eight of them, a router picks ten experts out of five hundred and twelve. The paths light up, then fade, like a city seen at night. When the subject changes, other districts light up. The cloud shows the hidden states: two tokens close together there have a similar meaning. ";
    std::mutex m_; std::condition_variable wake_; std::deque<Job> jobs_; std::deque<Frame> ready_; std::vector<std::string> words_; std::unordered_map<std::string, u32> ids_; ProbeLevels levels_; std::atomic<u64> lost_ = 0; std::atomic<usize> drafts_; double pace_; std::function<void(const Job&, u64)> begins_; u64 seq_ = 0, r_ = 88172645463325252ull; std::vector<float> gdp_; std::deque<std::function<void()>> chores_; usize pushAt_ = 0; std::vector<float> push_; std::jthread thread_;

    static std::vector<std::string> cut(std::string_view s) { std::vector<std::string> o; std::string w; for (const char c : s) { if ((c == ' ' || c == '\n') && !w.empty()) { o.push_back(std::move(w)); w.clear(); } w += c; } if (!w.empty()) o.push_back(std::move(w)); return o; }
    u32 id(const std::string& w) { const auto [i, fresh] = ids_.try_emplace(w, static_cast<u32>(words_.size())); if (fresh) words_.push_back(w); return i->second; }
    u64 bits() { r_ ^= r_ << 13; r_ ^= r_ >> 7; r_ ^= r_ << 17; return r_; }
    float uniform() { return static_cast<float>(bits() >> 40) / static_cast<float>(1 << 24); }
    float bell() { return (uniform() + uniform() + uniform() + uniform() - 2) * 1.7f; }
    static u64 mix(u64 a) { a ^= a >> 33; a *= 0xff51afd7ed558ccdull; a ^= a >> 33; a *= 0xc4ceb9fe1a85ec53ull; return a ^ a >> 33; }

    std::vector<float> noise(u64 seed) const { std::vector<float> o(D); u64 r = mix(seed) | 1; for (auto& x : o) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; x = static_cast<float>(r >> 40) / (1 << 23) - 1; } return o; }
    /// Made-up states in which many analogies hold, more so in the middle blocks.
    void learn(const std::function<void(usize, usize)>& progress, const std::function<void(std::shared_ptr<const Sense>, const std::string&)>& done) {
        const usize n = Sense::words().size(); std::vector<std::vector<float>> h; for (usize w = 0; w < n; ++w) h.push_back(noise(w + 5000)); std::vector<bool> set(n); for (usize a = 0; a < Sense::AXES; ++a) { const auto u = noise(900 + a); for (usize k = 0; k < 20; ++k) for (usize i = 0; i < D; ++i) h[Sense::ofAxis(a)[k]][i] += (k < 10 ? -.7f : .7f) * u[i]; }
        for (usize q = 0; q < Sense::COUNT; ++q) { const auto& x = Sense::of(q); for (usize k = 0; k < 3; ++k) set[x[k]] = true; if (set[x[3]]) continue; set[x[3]] = true; const auto e = noise(70000 + q); for (usize i = 0; i < D; ++i) h[x[3]][i] = h[x[0]][i] - h[x[1]][i] + h[x[2]][i] + (q % 4 == 3 ? 3.f : 1.1f) * e[i]; }
        auto s = std::make_shared<Sense>(BLOCKS, 18, std::vector<float>(shape_.streams, 1.f / static_cast<float>(shape_.streams)), std::vector<float>(D, 1.f), true); std::vector<float> path(BLOCKS * 2 * D), flows(shape_.streams * D); for (usize i = 0; i < Sense::count(); ++i) {
            if (i < n) for (usize b = 0; b < BLOCKS; ++b) { const float d = (static_cast<float>(b) - 23) / 11, k = .08f + .9f * std::exp(-d * d); const auto e = noise(b * 100003ull + i + 17); for (usize j = 0; j < D; ++j) path[(b * 2 + 1) * D + j] = k * h[i][j] + (1 - k) * 2.2f * e[j]; }
            else { const usize p = i - n; const auto u = noise(400 + p / 8), e = noise(300000 + p); for (usize j = 0; j < D; ++j) flows[j] = (p % 8 < 4 ? .8f : -.8f) * u[j] + .5f * e[j]; } s->take(i, path, flows); if (i % 16 == 0) { rest(60); progress(i, Sense::count()); }
        }
        s->conclude(); done(std::move(s), {});
    }
    /// Made-up routes: some experts prefer one domain, most of them do not.
    void sort(const std::function<void(usize, usize)>& progress, const std::function<void(std::shared_ptr<const Districts>, const std::string&)>& done) {
        auto d = std::make_shared<Districts>(LAYERS, true); for (usize i = 0; i < Districts::texts(); ++i) { const usize n = 160, own = i % Districts::COUNT; std::vector<u32> e; std::vector<float> w; for (usize l = 0; l < LAYERS; ++l) for (usize t = 0; t < n; ++t) for (usize k = 0; k < 10; ++k) { const u64 r = bits(); e.push_back(static_cast<u32>(k < 4 ? mix(own * 977 + l * 31 + r % 40) % 512 : r % 512)); w.push_back(.1f); } d->take(i, n, e, w); rest(80); progress(i + 1, Districts::texts()); } d->conclude(); done(std::move(d), {});
    }
    /// Made-up states of the galaxy: one direction per theme, one shift per relation, a circle or a coil per series.
    void scatter(usize block, const std::function<void(usize, usize)>& progress, const std::function<void(std::shared_ptr<const Galaxy>, const std::string&)>& done) {
        std::vector<std::string> plain; for (usize i = 0; i < 1500; ++i) plain.push_back(std::format("word{}", i)); auto g = std::make_shared<Galaxy>(block, plain, true, D); std::vector<std::vector<float>> x; for (usize i = 0; i < g->count(); ++i) { x.push_back(noise(i * 31 + 600000)); const auto t = Galaxy::themeOf(i); if (t != Galaxy::DUST) addTo(x[i].data(), 1.1f, noise(610000 + t).data(), D); }
        for (usize r = 0; r < std::size(RELATIONS); ++r) { const auto d = noise(620000 + r); for (const auto& [a, b] : Galaxy::pairsOf(r)) { x[b] = x[a]; addTo(x[b].data(), 1.2f, d.data(), D); addTo(x[b].data(), .5f, noise(630000 + b).data(), D); } }
        for (usize s = 0; s < std::size(SERIES); ++s) { const auto& v = Galaxy::seriesOf(s); const auto a = noise(640000 + s * 3), b = noise(640001 + s * 3), c = noise(640002 + s * 3); for (usize i = 0; i < v.size(); ++i) { const float turn = 6.2832f * static_cast<float>(i) / static_cast<float>(SERIES[s].closed ? v.size() : 10); std::vector<float> p(D); addTo(p.data(), 1.3f * std::cos(turn), a.data(), D); addTo(p.data(), 1.3f * std::sin(turn), b.data(), D); if (!SERIES[s].closed) addTo(p.data(), 3 * static_cast<float>(i) / static_cast<float>(v.size()) - 1.5f, c.data(), D); addTo(p.data(), .2f, noise(650000 + v[i]).data(), D); x[v[i]] = std::move(p); } }
        for (usize i = 0; i < x.size(); ++i) { g->take(i, x[i]); if (i % 400 == 0) { rest(60); progress(i, x.size()); } } g->conclude(); done(std::move(g), {});
    }
    /// From the token read, through a subject, to the word that follows.
    /// A word that is neither the goal nor one of the `done` last ones: a list of ten never holds the same word twice.
    u32 other(u32 goal, std::span<const Unit> list, usize done) { for (;;) { const auto x = static_cast<u32>(100 + bits() % (words_.size() - 100)); if (x != goal && std::ranges::none_of(list.last(done), [&](const Unit& u) { return u.index == x; })) return x; } }
    void walk(Frame& f, usize theme, u32 from, u32 to) {
        const auto a = wordVector(from), m = noise(theme + 42000), z = wordVector(to); std::vector<float> v; usize at; { const std::scoped_lock l(m_); v = push_; at = pushAt_; } const auto smooth = [](float x) { x = std::clamp(x, 0.f, 1.f); return x * x * (3 - 2 * x); }; f.path.resize(BLOCKS * 2 * D);
        for (usize k = 0; k < BLOCKS * 2; ++k) { const float b = static_cast<float>(k) * 20 / static_cast<float>(BLOCKS), g = 1 - smooth(b / 17), h = std::exp(-(b - 21) * (b - 21) / 70), w = smooth((b - 21) / 17), turn = .28f * std::sin(b * 1.7f + static_cast<float>(from % 7)); const float* e = v.empty() || k / 2 < at ? nullptr : v.data(); for (usize i = 0; i < D; ++i) f.path[k * D + i] = g * a[i] + (h + turn) * m[i] + w * z[i] + (e ? .2f * e[i] : 0); }
    }

    Frame make(std::span<const u32> t, usize pos, usize accepted, bool speculative, usize theme, const ProbeLevels& v, std::span<const u32> after) {
        Frame f; f.seq = ++seq_; f.pos = pos; f.t = t.size(); f.accepted = accepted; f.layers = LAYERS; f.blocks = BLOCKS; f.width = D; f.heads = shape_.heads; f.streams = shape_.streams; f.speculative = speculative; f.levels = v; f.tokens.assign(t.begin(), t.end()); f.lensToken = speculative ? 0 : t.size() - 1; const usize n = t.size();
        if (v.routes) { f.experts.resize(LAYERS * n * PER); f.weights.resize(LAYERS * n * PER); for (usize l = 0; l < LAYERS; ++l) for (usize k = 0; k < n; ++k) { float s = 0; for (usize e = 0; e < PER; ++e) { const usize at = (l * n + k) * PER + e; const u64 h = e < 6 ? mix(theme * 1000003 + l * 977 + e) : e < 8 ? mix(l * 31 + e) : mix(t[k] * 7919ull + l * 131 + e * 17 + bits() % 3); u32 x = static_cast<u32>(h % EXPERTS); for (usize b = 0; b < e; ++b) if (f.experts[at - e + b] == x) { x = (x + 1) % EXPERTS; b = ~usize{0}; } f.experts[at] = x; s += f.weights[at] = std::exp(-0.35f * static_cast<float>(e) + 0.4f * bell()); } for (usize e = 0; e < PER; ++e) f.weights[(l * n + k) * PER + e] /= s; } }
        if (v.norms) for (usize b = 0; b < BLOCKS; ++b) for (usize k = 0; k < n; ++k) { const float d = static_cast<float>(b) / BLOCKS, g = std::exp(1.2f * d + 0.12f * bell() + (shape_.kinds[b] == 1 ? .15f : 0) + .25f * std::sin(static_cast<float>(t[k] % 13))); for (usize r = 0; r < shape_.streams; ++r) f.norms.push_back(g * (r == 0 ? 1 : (r == 1 ? .7f : .4f / static_cast<float>(r - 1)) * (1 + .1f * bell()))); f.norms.push_back(g * 78); }
        if (v.units >= 0) { for (usize i = 0; i < 32; ++i) f.units.push_back({static_cast<u32>(mix(theme * 7 + i * 13 + (i > 20 ? bits() : 0)) % std::max(1u, shape_.units[static_cast<usize>(v.units) % BLOCKS])), (i % 5 == 4 ? -1.f : 1.f) * 6 * std::exp(-.07f * static_cast<float>(i)) * (1 + .15f * bell())}); if (PER) for (usize i = 0; i < PER * 8; ++i) f.expertUnits.push_back({static_cast<u32>(mix(theme * 3 + i) % 4096), 3 * std::exp(-.2f * static_cast<float>(i % 8)) * (1 + .1f * bell())}); }
        if (v.pushes) for (usize b = 0; b < BLOCKS; ++b) { float all = 60 + 10 * bell(); for (usize i = 0; i < Frame::PUSHES; ++i) f.pushes.push_back({static_cast<u32>(mix(theme * 7 + b * 131 + i * 13 + (i > 8 ? bits() : 0)) % std::max(1u, shape_.units[b])), 2.2f * std::exp(-.12f * static_cast<float>(i)) * (1 + .1f * bell())}); f.pushed.push_back(all); }
        if (v.gdp >= 0 && !gdp_.empty()) { const usize lines = std::max<usize>(1, shape_.memoryLines); for (usize i = 0; i < gdp_.size(); ++i) gdp_[i] = .93f * gdp_[i] + .35f * bell() * std::sin(static_cast<float>(i / lines) + static_cast<float>(theme)); f.gdp.assign(gdp_.begin(), gdp_.end()); }
        if (v.indexer >= 0 && pos > 2048) for (usize i = 0; i < 2048; ++i) f.kept.push_back(static_cast<u32>(i * (pos - 1) / 2048));
        if (v.latent >= 0) for (usize k = 0; k < n; ++k) for (usize i = 0; i < D; ++i) f.latent.push_back((static_cast<float>(mix(theme * 5087 + i) % 2001) / 1000 - 1) + .35f * (static_cast<float>(mix(t[k] * 104729ull + i) % 2001) / 1000 - 1) + .2f * std::sin(static_cast<float>(pos + k) * .11f + static_cast<float>(i % 7)));
        if (v.lens) { const u32 goal = after.empty() ? t[f.lensToken] : after[0]; for (usize b = 0; b < BLOCKS; ++b) { const float sure = 1 / (1 + std::exp(-(static_cast<float>(b) - .6f * static_cast<float>(BLOCKS) + 6 * bell()) * .4f)); float left = 1; for (usize w = 0; w < Frame::LENS; ++w) { const bool top = w == (sure > .3f ? 0u : 3u); const float p = left * (top ? sure : .45f); left -= p; f.lens.push_back({top ? goal : other(goal, f.lens, w), std::log(std::max(p, 1e-6f))}); } } }
        if (v.choices) for (usize k = n <= 4 ? 0 : n - 1; k < n; ++k) { f.choiceFrom = n <= 4 ? 0 : n - 1; const usize j = k - f.choiceFrom; const u32 goal = j < after.size() ? after[j] : 0; const float sure = uniform() < .22f ? .4f + .2f * uniform() : .9f + .09f * uniform(); float left = 1; for (usize w = 0; w < Frame::LENS; ++w) { const float p = left * (w == 0 ? sure : .5f); left -= p; f.choices.push_back({w == 0 ? goal : other(goal, f.choices, w), std::log(std::max(p, 1e-6f))}); } }
        if (v.path) walk(f, theme, t[f.lensToken], after.empty() ? t[f.lensToken] : after[0]);
        if (v.threads >= 0) { const usize here = pos + f.lensToken; for (usize h = 0; h < shape_.heads; ++h) { float left = 1; for (usize k = 0; k < Frame::THREADS; ++k) { const usize back = k == 0 ? h % 5 : static_cast<usize>(mix(h * 97 + k * 13 + here) % 60); const float w = left * (.25f + .4f * uniform()); left -= w; const u64 c = mix(h * 31 + (here - std::min(back, here)) * 7); f.threads.push_back({static_cast<u32>(here - std::min(back, here)), here < k ? 0.f : w, {w * (static_cast<float>(c % 200) / 100 - 1), w * (static_cast<float>(c / 256 % 200) / 100 - 1), w * (static_cast<float>(c / 65536 % 200) / 100 - 1)}}); } } }
        if (v.timings) { const std::array<std::pair<std::string_view, float>, 7> s{{{"GDP mixing", 6.1f}, {"experts", 5.4f}, {"attention", 2.6f}, {"router", .9f}, {"projections", 3.2f}, {"head", 1.7f}, {"drafts", 1.9f}}}; const auto part = [&](std::string_view k) { return shape_.streams == 3 || k == "attention" || k == "head" || (k == "projections" && !PER) || (k == "experts" && PER) || (k == "GDP mixing" && PER); }; for (const auto& [k, ms] : s) if (part(k)) f.info.add(shape_.streams != 3 && k == "GDP mixing" ? "memory" : k, ms * 1000 * (1 + .06f * bell()) * (n > 4 ? static_cast<float>(n) / 24 + 1 : 1)); for (usize k = 0; k < 4; ++k) f.info.kept[k] = shape_.drafts && k < n && n <= 4 ? 40 + static_cast<u32>(bits() % 900) : 0; }
        return f;
    }
    void publish(Frame f) { const std::scoped_lock l(m_); if (!f.levels.any()) return; if (ready_.size() >= 16) { ready_.pop_front(); ++lost_; } ready_.push_back(std::move(f)); }
    void rest(double ms) const { if (pace_ > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms * pace_)); }

    void loop(std::stop_token stop) {
        for (;;) {
            Job j; std::function<void()> chore; { std::unique_lock l(m_); wake_.wait(l, [&] { return stop.stop_requested() || !jobs_.empty() || !chores_.empty(); }); if (stop.stop_requested()) return; if (!chores_.empty()) { chore = std::move(chores_.front()); chores_.pop_front(); } else { j = std::move(jobs_.front()); jobs_.pop_front(); } } if (chore) { chore(); continue; }
            const auto off = [&] { return stop.stop_requested() || *j.cancelled; }; const auto levels = [&] { const std::scoped_lock l(m_); return levels_; }; if (begins_) begins_(j, seq_); if (j.started) j.started(); Stats st; st.prompt = j.prompt.size(); st.stop = "stop"; usize pos = 0;
            u64 seed = 0; for (const u32 t : j.prompt) seed = mix(seed + t); usize theme = seed % 97; for (usize i = 0; i < j.prompt.size() && !off(); i += 512) { const auto part = std::span(j.prompt).subspan(i, std::min<usize>(512, j.prompt.size() - i)); rest(12 + static_cast<double>(part.size()) * .8); publish(make(part, pos, part.size(), false, theme, levels(), {})); pos += part.size(); }
            std::vector<u32> say; { const std::scoped_lock l(m_); for (const auto& w : cut(text_)) say.push_back(id(w)); } say.push_back(0); st.promptS = .02 + static_cast<double>(st.prompt) / 1200; usize at = 0; const auto t0 = std::chrono::steady_clock::now();
            while (at + 1 < say.size() && st.gen < j.max && !off()) {
                const usize nd = std::min({drafts_.load(), say.size() - 1 - at, j.max - st.gen}), row = std::min(nd + 1, say.size() - at); usize a = 0; while (a + 1 < row && uniform() < (a == 0 ? .75f : .55f)) ++a; rest(24 + 3 * static_cast<double>(nd));
                const auto part = std::span<const u32>(say).subspan(at, row); publish(make(part, pos, a + 1, nd > 0, theme, levels(), std::span<const u32>(say).subspan(std::min(at + 1, say.size()))));
                for (usize i = 0; i <= a && st.gen < j.max; ++i) { ++st.gen; if (!j.token(part[i])) *j.cancelled = true; const std::scoped_lock l(m_); if (words_[part[i]].ends_with('.')) theme = (theme * 31 + 7) % 97; } at += a + 1; pos += a + 1; st.drafted += nd; st.accepted += a;
            }
            if (*j.cancelled) st.stop = "abort"; else if (st.gen >= j.max) st.stop = "length"; st.genS = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); j.done(st, {});
        }
    }
};

} // namespace halo
