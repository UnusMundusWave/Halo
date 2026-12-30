// Author: UnusMundusWave
//
// Halo — feed: reads the steps of the engine and the tokens of the answers, and sends them to the page: one message at most every
// 34 ms, whatever the engine does. Nothing here is on the engine thread, except the short callbacks that queue a token: they only take
// `m_`, which is never held during a computation. What the steps bring is under `d_`, held by the feed and by the calls of the page.
module;
#include "Window.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
export module halo.feed;
import halo.util;
import halo.json;
import halo.tokenizer;
import halo.model;
import halo.session;
import halo.host;
import halo.server;
import halo.source;
import halo.sense;
import halo.galaxy;
import halo.districts;
import halo.pca;
import halo.roads;

export namespace halo {

/// Cuts tokens into pieces of answer or reasoning that never split a character; the page shows them as they come.
class Pieces {
public:
    explicit Pieces(const Signs& s = {}, Tail tail = Tail::None) : thinking_(tail == Tail::Open), signs_(s), heads_(tail) {}
    struct Piece { u8 kind; std::string text; };
    /// `bytes`: what the token is worth; `control`: it is not text.
    std::optional<Piece> push(u32 id, std::string_view bytes, bool control) {
        if (heads_.push(id, bytes, control, signs_)) { if (id == signs_.header) thinking_ = heads_.inner(); return {}; } if (id == signs_.think || id == signs_.thinkEnd) { thinking_ = id == signs_.think; return {}; } if (control) return {}; buf_ += bytes; usize n = 0; bool ok, cut; while (n < buf_.size()) { const usize k = utf8Step(buf_, n, ok, cut); if (!ok && cut) break; n += k; }
        if (n == 0) return {}; Piece p{static_cast<u8>(thinking_), utf8Lossy(std::string_view(buf_).substr(0, n))}; buf_.erase(0, n); return p;
    }
private:
    bool thinking_; Signs signs_; std::string buf_; Heads heads_;
};

class Feed {
public:
    static constexpr usize KEEP = 1024;
    static constexpr auto TICK = std::chrono::milliseconds(34), REFINE = std::chrono::milliseconds(400);
    using Control = std::function<std::pair<std::string, bool>(u32)>; // bytes of a token, and whether it is a control token

    Feed(Source& s, Control bytes, std::string folder) : source_(s), bytes_(std::move(bytes)), folder_(std::move(folder)), shape_(s.describe()), D(shape_.width), pca_(D, KEEP) {}
    ~Feed() { close(); }

    void open(app::Pages p) { pages_ = std::move(p); thread_ = std::jthread([this](std::stop_token s) { loop(s); }); }
    /// Returns once nothing uses the page any more.
    void close() { closing_ = true; if (drawer_.joinable()) drawer_.join(); if (thread_.joinable()) { thread_.request_stop(); thread_.join(); } { const std::scoped_lock l(m_); if (current_) *current_ = true; } const std::scoped_lock l(d_); file_.reset(); }

    /// Called on the engine thread at the beginning of every generation, from the page or from the API.
    void begins(const Job& j, u64 published) { const std::scoped_lock l(m_); starts_.push_back({published, ++runs_, j.fromPage}); }

    // --- called by the page ------------------------------------------------------------------------------------------------
    app::Calls calls() {
        return {.status = [this] { return status(); }, .send = [this](const std::string& r) { return guarded([&] { return send(r); }); }, .stop = [this] { const std::scoped_lock l(m_); if (current_) *current_ = true; },
                .look = [this](const std::string& s) { return guarded([&] { const auto v = levelsOf(s); source_.look(v); const std::scoped_lock l(d_); if (v.threads != aimed_) { aimed_ = v.threads; due_ = true; } if (v.latent != block_) { block_ = v.latent; pca_.clear(); points_.clear(); moved_ = true; } return std::string{}; }); },
                .drafts = [this](u32 n) { source_.drafts(n); }, .freeze = [this](bool on) { const std::scoped_lock l(d_); pca_.freeze(on); moved_ = true; },
                .words = [this](const std::vector<u32>& ids) { std::vector<std::string> o; for (const u32 i : ids) o.push_back(i < shape_.words ? source_.word(i) : std::string("?")); return o; },
                .study = [this] { return guarded([&] { return study(); }); }, .sense = [this] { const std::scoped_lock l(d_); return sense_ ? sense_->describe() : std::string{}; }, .sky = [this] { return guarded([&] { return sky(); }); },
                .places = [this](const std::vector<u32>& ids) { std::vector<float> o; const auto map = common(); for (const u32 i : ids) { const auto p = map ? map->place(direction(i)->data()) : std::array<float, 3>{}; o.insert(o.end(), p.begin(), p.end()); } return o; },
                .stars = [this](u32 b) { return guarded([&] { return stars(b); }); },
                .domains = [this] { return guarded([&] { return domains(); }); }, .districts = [this] { const std::scoped_lock l(d_); return districts_ ? districts_->describe() : std::string{}; }, .shares = [this] { const std::scoped_lock l(d_); return districts_ ? districts_->shares() : std::vector<float>{}; },
                .branch = [this](u32 run, u32 pos, u32 id, u32 n) { return guarded([&] { return branch(run, pos, id, n); }); },
                .roads = [this](u32 run, u32 pos, const std::vector<u32>& words, u32 n) { return guarded([&] { return roads(run, pos, words, n); }); }, .parting = [this] { const std::scoped_lock l(d_); return parting_; }, .maps = [this] { return maps(); },
                .galaxy = [this] { const std::scoped_lock l(d_); return galaxy_ ? galaxy_->describe() : std::string{}; }, .shot = [this](u32 kind, u32 i) { return shot(kind, i); },
                .steer = [this](const std::vector<float>& k) { return guarded([&] { return steer(k); }); }, .record = [this](bool on) { return guarded([&] { return record(on); }); }};
    }

private:
    struct Start { u64 after; u32 run; bool fromPage; };
    struct Point { u32 run, pos, id; };
    using Vector = std::shared_ptr<const std::vector<float>>;
    struct Word { Vector direction; float length = 0; };
    using Clock = std::chrono::steady_clock;
    struct Notice { std::string json; bool last; }; // something to announce to the page; `last`: only once the whole text is sent
    Source& source_; Control bytes_; std::string folder_; const Description shape_; const usize D; app::Pages pages_; std::mutex m_, d_, w_; std::shared_ptr<std::atomic<bool>> current_; std::deque<Start> starts_; u32 runs_ = 0, asked_ = 0; usize memory_ = 0; std::deque<Notice> events_; app::Text text_; Pieces pieces_; Pca pca_; std::deque<Point> points_; int block_ = -1; bool moved_ = false, stale_ = false; std::unique_ptr<RouteRecording> file_; Clock::time_point recording_;
    /// Tokens of the last answers asked by the page, so that a branch can start from any of them. Memory only.
    struct Told { u32 run = 0; usize prompt = 0; Sampling sampling; std::vector<u32> ids; Pieces pieces(usize upTo, const Control& c, const Signs& s) const { Pieces p(s, tailOf(std::span(ids).first(prompt), s)); for (usize i = prompt; i < upTo && i < ids.size(); ++i) { const auto [b, k] = c(ids[i]); p.push(ids[i], b, k); } return p; } };
    std::deque<Told> told_; u32 branches_ = 0; std::shared_ptr<const Districts> districts_; bool sorting_ = false;
    struct Thought { u32 run, pos; std::vector<float> state; std::vector<std::pair<float, usize>> nearest; };
    static constexpr usize TRAIL = 40; std::shared_ptr<const Galaxy> galaxy_; std::unique_ptr<Galaxy::View> view_; std::deque<Thought> thoughts_; std::vector<float> usual_; usize heard_ = 0; u32 heardRun_ = 0, watched_ = 0; bool thinking_ = false;
    /// Two texts that leave the same place: the state of each of their words after every write, of length 1.
    struct Pair { u32 number = 0, at = 0; std::array<u32, 2> runs{}; std::array<usize, 2> words{}; std::array<std::vector<float>, 2> states; usize writes = 0; bool over = false; std::string error; };
    std::optional<Pair> pair_; u32 pairs_ = 0; std::vector<float> parting_, maps_; bool drawing_ = false; std::atomic<bool> closing_ = false; std::jthread drawer_;
    app::Steps steps_; u32 number_ = 0, walks_ = 0; Clock::time_point refined_{};
    std::shared_ptr<const Sense> sense_; bool studying_ = false, due_ = false; int aimed_ = -1; std::shared_ptr<const Pca> map_; std::string sky_; std::unordered_map<u32, Word> vectors_; std::unique_ptr<Pca> own_; app::Paths paths_; std::string said_, trouble_; std::jthread thread_;

    template <typename F> static std::string guarded(F&& f) { try { return f(); } catch (const std::exception& e) { return std::string("error: ") + e.what(); } }
    static u32 u(usize x) { return static_cast<u32>(x); }

    std::string status() {
        const auto d = source_.describe(); JsonArray k, w; for (const u32 x : d.kinds) k.push_back(static_cast<u64>(x)); for (const u32 x : d.units) w.push_back(static_cast<u64>(x)); const std::scoped_lock l(m_, d_);
        return dump(JsonObject{{"simulated", d.simulated}, {"ready", d.ready}, {"model", d.model}, {"device", d.device}, {"formats", d.formats}, {"error", d.error.empty() ? trouble_ : d.error}, {"ctx", static_cast<u64>(d.ctx)}, {"drafts", static_cast<u64>(d.drafts)}, {"done", static_cast<u64>(d.done)}, {"total", static_cast<u64>(d.total)}, {"gib", d.gib}, {"kinds", std::move(k)}, {"width", static_cast<u64>(d.width)}, {"words", static_cast<u64>(d.words)}, {"experts", static_cast<u64>(d.experts)}, {"chosen", static_cast<u64>(d.chosen)}, {"heads", static_cast<u64>(d.heads)}, {"streams", static_cast<u64>(d.streams)}, {"memoryHeads", static_cast<u64>(d.memoryHeads)}, {"memoryLines", static_cast<u64>(d.memoryLines)}, {"probes", d.probes}, {"memory", d.memory}, {"units", std::move(w)}, {"meaning", d.meaning}, {"chats", d.chats}, {"busy", current_ != nullptr}, {"recording", file_ != nullptr}, {"studied", sense_ != nullptr}, {"starry", galaxy_ != nullptr}});
    }
    /// `request`: an OpenAI conversation with its settings. The run number is the one its events carry.
    std::string send(const std::string& request) {
        const auto b = parseJson(request); const auto d = source_.describe(); ensure(d.ready, "{}", d.error.empty() ? "the model is loading" : d.error); Job j; j.fromPage = true; j.prompt = source_.encode(b); ensure(j.prompt.size() + 5 < d.ctx, "conversation of {} tokens, context of {}", j.prompt.size(), d.ctx);
        const auto f = [&](const char* k, double x) { return static_cast<float>(b[k].number().value_or(x)); }; j.sampling = {f("temperature", 0), f("top_p", 1), f("min_p", 0), b["seed"].natural().value_or(1)}; j.max = b["max_tokens"].natural().value_or(1 << 20); j.eos = source_.eos();
        const std::scoped_lock l(m_); ensure(!current_, "an answer is already in progress"); current_ = j.cancelled; const u32 n = ++asked_; const usize prompt = j.prompt.size(); told_.push_back({0, prompt, j.sampling, j.prompt}); if (told_.size() > 6) told_.pop_front(); pieces_ = Pieces(shape_.signs, tailOf(j.prompt, shape_.signs)); text_ = {}; text_.run = n; auto count = std::make_shared<usize>(prompt);
        j.started = [this, n, prompt] { { const std::scoped_lock g(m_); told_.back().run = runs_; } event(JsonObject{{"kind", "start"}, {"ask", static_cast<u64>(n)}, {"run", static_cast<u64>(lastRun())}, {"prompt", static_cast<u64>(prompt)}}); };
        j.token = [this, count](u32 t) { const auto [bytes, control] = bytes_(t); const std::scoped_lock g(m_); told_.back().ids.push_back(t); const usize p = (*count)++; if (auto x = pieces_.push(t, bytes, control)) { text_.positions.push_back(u(p)); text_.kinds.push_back(x->kind); text_.pieces.push_back(std::move(x->text)); } return true; };
        j.done = [this, n](const Stats& s, const std::string& e) {
            event(JsonObject{{"kind", "done"}, {"ask", static_cast<u64>(n)}, {"error", e}, {"stop", std::string(s.stop)}, {"prompt", static_cast<u64>(s.prompt)}, {"reused", static_cast<u64>(s.reused)}, {"promptS", s.promptS}, {"generated", static_cast<u64>(s.gen)}, {"genS", s.genS}, {"drafted", static_cast<u64>(s.drafted)}, {"accepted", static_cast<u64>(s.accepted)}}, true); const std::scoped_lock g(m_); current_.reset();
        };
        source_.submit(std::move(j)); return std::to_string(n);
    }
    u32 lastRun() { const std::scoped_lock l(m_); return runs_; }
    /// `last`: the end of an answer, which waits until its whole text is sent. The others go before the text: the page needs the start to tie each word to its token.
    void event(Json j, bool last = false) { const std::scoped_lock l(m_); events_.push_back({dump(j), last}); }
    /// Only on demand: this is the only file the interface ever writes.
    std::string record(bool on) {
        const auto d = source_.describe(); ensure(d.ready, "the model is loading"); usize layers = 0; for (const u32 k : d.kinds) layers += k < 2; const std::scoped_lock l(d_); if (!on) { const auto n = file_ ? file_->count() : 0; file_.reset(); return std::format("{} lines written", n); }
        std::filesystem::create_directories(folder_); const std::time_t t = std::time(nullptr); std::tm c{};
#ifdef _WIN32
        localtime_s(&c, &t);
#else
        localtime_r(&t, &c);
#endif
        char s[32]; std::strftime(s, sizeof s, "%Y%m%d-%H%M%S", &c); const auto path = (std::filesystem::path(folder_) / std::format("routes-{}{}.jsonl", d.simulated ? "simulees-" : "", s)); file_ = std::make_unique<RouteRecording>(path.string(), layers); recording_ = Clock::now(); return std::filesystem::absolute(path).string();
    }

    // --- directions that have a meaning --------------------------------------------------------------------------------------
    std::string study() {
        ensure(source_.describe().ready, "the model is loading"); ensure(shape_.meaning, "this study is not available for this model"); { const std::scoped_lock l(d_); if (sense_ || studying_) return {}; studying_ = true; }
        source_.study([this](usize i, usize n) { if (i % 8 == 0) event(JsonObject{{"kind", "study"}, {"done", static_cast<u64>(i)}, {"total", static_cast<u64>(n)}, {"over", false}, {"error", ""}}); },
                      [this](std::shared_ptr<const Sense> s, const std::string& e) { { const std::scoped_lock l(d_); studying_ = false; sense_ = std::move(s); due_ = true; } event(JsonObject{{"kind", "study"}, {"done", 1}, {"total", 1}, {"over", true}, {"error", e}}); });
        return {};
    }
    std::string domains() {
        ensure(source_.describe().ready, "the model is loading"); { const std::scoped_lock l(d_); if (districts_ || sorting_) return {}; sorting_ = true; }
        source_.domains([this](usize i, usize n) { event(JsonObject{{"kind", "domains"}, {"done", static_cast<u64>(i)}, {"total", static_cast<u64>(n)}, {"over", false}, {"error", ""}}); },
                        [this](std::shared_ptr<const Districts> x, const std::string& e) { { const std::scoped_lock l(d_); sorting_ = false; districts_ = std::move(x); } event(JsonObject{{"kind", "domains"}, {"done", 1}, {"total", 1}, {"over", true}, {"error", e}}); }); return {};
    }
    /// What the model would have written with another word at this place: same beginning, this word, then its own choices.
    std::string branch(u32 run, u32 pos, u32 id, u32 count) {
        ensure(id < shape_.words && count >= 1 && count <= 400, "branch of {} tokens", count); Job j; j.fromPage = true; j.max = count; j.eos = source_.eos(); const std::scoped_lock l(m_); ensure(!current_, "an answer is already in progress"); const auto i = std::ranges::find(told_, run, &Told::run); ensure(i != told_.end() && pos < i->ids.size() && pos + 1 >= i->prompt, "this answer is no longer in memory");
        j.prompt.assign(i->ids.begin(), i->ids.begin() + pos + 1); j.prompt.push_back(id); j.sampling = i->sampling; current_ = j.cancelled; const u32 n = ++branches_; auto pieces = std::make_shared<Pieces>(i->pieces(pos + 1, bytes_, shape_.signs)); auto text = std::make_shared<std::string>(); auto sent = std::make_shared<Clock::time_point>();
        const auto say = [this, n, text](bool over, const std::string& e) { const u32 r = lastRun(); event(JsonObject{{"kind", "branch"}, {"branch", static_cast<u64>(n)}, {"run", static_cast<u64>(r)}, {"text", std::exchange(*text, {})}, {"over", over}, {"error", e}}); }; if (const auto [b, c] = bytes_(id); auto x = pieces->push(id, b, c)) *text += x->text;
        j.token = [this, pieces, text, sent, say](u32 t) { const auto [b, c] = bytes_(t); if (auto x = pieces->push(t, b, c)) *text += x->text; if (const auto now = Clock::now(); now - *sent > TICK * 2) { *sent = now; say(false, {}); } return true; }; j.done = [this, say](const Stats&, const std::string& e) { say(true, e); const std::scoped_lock g(m_); current_.reset(); };
        source_.submit(std::move(j)); return std::to_string(n);
    }
    /// The same beginning, then each of two words and what the model writes after it, word by word. Their states are kept until the next pair.
    std::string roads(u32 run, u32 pos, const std::vector<u32>& words, u32 count) {
        ensure(words.size() == 2 && words[0] != words[1] && words[0] < shape_.words && words[1] < shape_.words && count >= 8 && count <= 100, "two words and 8 to 100 tokens expected"); std::array<Job, 2> jobs; const auto off = jobs[0].cancelled; u32 n; {
            const std::scoped_lock l(m_, d_); ensure(!current_, "an answer is already in progress"); const auto i = std::ranges::find(told_, run, &Told::run); ensure(i != told_.end() && pos < i->ids.size() && pos + 1 >= i->prompt, "this answer is no longer in memory"); current_ = off; n = ++pairs_; pair_ = Pair{.number = n, .at = pos}; parting_.clear();
            for (usize k = 0; k < 2; ++k) { auto& j = jobs[k]; j.cancelled = off; j.fromPage = j.plain = true; j.max = count; j.eos = source_.eos(); j.sampling = i->sampling; j.prompt.assign(i->ids.begin(), i->ids.begin() + pos + 1); j.prompt.push_back(words[k]); }
        }
        const auto say = [this, n](usize side, bool over) { event(JsonObject{{"kind", "roads"}, {"pair", static_cast<u64>(n)}, {"side", static_cast<u64>(side)}, {"run", static_cast<u64>(lastRun())}, {"over", over}, {"error", ""}}); };
        for (usize k = 0; k < 2; ++k) {
            jobs[k].started = [this, k, say] { { const auto r = lastRun(); const std::scoped_lock l(d_); if (pair_) pair_->runs[k] = r; } say(k, false); }; jobs[k].token = [](u32) { return true; };
            jobs[k].done = [this, k, off](const Stats& s, const std::string& e) { { const std::scoped_lock l(d_); if (pair_) { if (pair_->error.empty()) pair_->error = !e.empty() ? e : s.stop == "abort" ? "stopped" : ""; if (k == 1) pair_->over = true; } } if (k == 1) { const std::scoped_lock l(m_); if (current_ == off) current_.reset(); } };
        }
        for (auto& j : jobs) source_.submit(std::move(j)); return std::to_string(n);
    }
    /// Under `d_`. `f`: a step of one of the two runs.
    void gather(const Frame& f, u32 run) {
        if (!pair_ || f.path.empty() || run == 0 || f.pos + f.lensToken <= pair_->at) return; const auto k = std::ranges::find(pair_->runs, run) - pair_->runs.begin(); if (k == 2) return; pair_->writes = f.blocks * 2; ++pair_->words[static_cast<usize>(k)]; auto& to = pair_->states[static_cast<usize>(k)];
        for (usize w = 0; w < f.blocks * 2; ++w) { const float* x = &f.path[w * D]; const float s = 1 / std::sqrt(std::max(dotOf(x, x, D), 1e-20f)); for (usize i = 0; i < D; ++i) to.push_back(x[i] * s); }
    }
    /// Once both texts are written and their last steps are read: the comparison, and the news of it.
    void compare() {
        Pair p; { const std::scoped_lock l(d_); if (!pair_ || !pair_->over) return; p = std::move(*pair_); pair_.reset(); } std::vector<float> o;
        if (p.error.empty()) try { ensure(p.words[0] >= 3 && p.words[1] >= 3, "one of the two texts ends too early to be compared"); auto all = std::move(p.states[0]); all.insert(all.end(), p.states[1].begin(), p.states[1].end()); const auto x = part(all, D, p.writes, p.words[0], p.words[1]); o = {static_cast<float>(p.number), static_cast<float>(x.writes), static_cast<float>(x.a), static_cast<float>(x.b)}; for (const auto* v : {&x.along, &x.gap, &x.low, &x.mid, &x.high, &x.right, &x.rightLow, &x.rightHigh}) o.insert(o.end(), v->begin(), v->end()); } catch (const std::exception& e) { p.error = e.what(); }
        { const std::scoped_lock l(d_); parting_ = std::move(o); } event(JsonObject{{"kind", "roads"}, {"pair", static_cast<u64>(p.number)}, {"side", 1}, {"run", static_cast<u64>(p.runs[1])}, {"over", true}, {"error", p.error}});
    }
    /// The units of every block, on the two directions that spread them most. Computed once, apart.
    std::vector<float> maps() {
        const auto d = source_.describe(); if (!d.ready) return {}; const std::scoped_lock l(d_); if (!maps_.empty() || drawing_) return maps_; drawing_ = true;
        drawer_ = std::jthread([this, blocks = d.kinds.size()] {
            std::vector<std::vector<float>> all(blocks); std::vector<float> kept(blocks); std::string trouble;
            try { for (usize b = 0; b < blocks && !closing_; ++b) {
                const auto v = source_.patterns(b); if (v.empty()) continue; const usize n = v.size() / D; Pca p(D, n); for (usize k = 0; k < n; ++k) p.add({&v[k * D], D}); p.refine(40); const auto x = p.points(); const auto s = p.shares(); kept[b] = s[0] + s[1];
                std::array<float, 2> top{1e-9f, 1e-9f}; for (usize k = 0; k < n; ++k) for (usize a = 0; a < 2; ++a) top[a] = std::max(top[a], std::fabs(x[k * 3 + a])); for (usize k = 0; k < n; ++k) for (usize a = 0; a < 2; ++a) all[b].push_back(x[k * 3 + a] / top[a]);
            } } catch (const std::exception& e) { trouble = e.what(); }
            usize count = 0, units = 0; for (const auto& v : all) { count += !v.empty(); units = std::max(units, v.size() / 2); } std::vector<float> o{static_cast<float>(count), static_cast<float>(units)}; for (usize b = 0; b < blocks; ++b) if (!all[b].empty()) { o.push_back(static_cast<float>(b)); o.push_back(kept[b]); all[b].resize(units * 2); o.insert(o.end(), all[b].begin(), all[b].end()); }
            { const std::scoped_lock g(d_); maps_ = std::move(o); drawing_ = false; } event(JsonObject{{"kind", "maps"}, {"over", true}, {"error", trouble}});
        });
        return {};
    }
    /// Block 255: the best one of the study.
    std::string stars(u32 block) {
        ensure(source_.describe().ready, "the model is loading"); usize b; { const std::scoped_lock l(d_); ensure(sense_ != nullptr, "the study of meaning has not been run"); if (studying_) return {}; b = block == 255 ? sense_->bestAnalogies() : block; ensure(b < sense_->blocks(), "no such block"); if (galaxy_ && galaxy_->block() == b) return {}; studying_ = true; }
        source_.stars(b, [this](usize i, usize n) { event(JsonObject{{"kind", "stars"}, {"done", static_cast<u64>(i)}, {"total", static_cast<u64>(n)}, {"over", false}, {"error", ""}}); },
                      [this](std::shared_ptr<const Galaxy> g, const std::string& e) { { const std::scoped_lock l(d_); studying_ = false; if (g) { galaxy_ = std::move(g); view_.reset(); thoughts_.clear(); usual_.assign(D, 0); heard_ = 0; } } event(JsonObject{{"kind", "stars"}, {"done", 1}, {"total", 1}, {"over", true}, {"error", e}}); });
        return {};
    }
    std::vector<float> shot(u32 kind, u32 i) {
        std::shared_ptr<const Galaxy> g; std::shared_ptr<const Sense> s; { const std::scoped_lock l(d_); g = galaxy_; s = sense_; } if (!g) return {};
        try { auto x = g->shot(kind, i, s.get()); const std::scoped_lock l(d_); if (galaxy_ == g) { view_ = std::make_unique<Galaxy::View>(std::move(x.view)); watched_ = kind * 1000 + i; thinking_ = true; } return std::move(x.data); } catch (const std::exception&) { return {}; }
    }
    /// The state of the watched token among the words: less the mean of the conversation, as the words are less theirs.
    void think(const Frame& f, u32 run) {
        const std::scoped_lock l(d_); if (!galaxy_ || f.path.empty() || galaxy_->block() >= f.blocks) return; const float* x = f.path.data() + (galaxy_->block() * 2 + 1) * D; if (run != heardRun_) { heardRun_ = run; thoughts_.clear(); } heard_ = std::min<usize>(heard_ + 1, 400); addTo(usual_.data(), -1 / static_cast<float>(heard_), usual_.data(), D); addTo(usual_.data(), 1 / static_cast<float>(heard_), x, D);
        Thought t{run, u(f.pos + f.lensToken), std::vector<float>(x, x + D), {}}; addTo(t.state.data(), -1, usual_.data(), D); if (heard_ > 3) t.nearest = galaxy_->near(t.state.data(), 5); thoughts_.push_back(std::move(t)); if (thoughts_.size() > TRAIL) thoughts_.pop_front(); thinking_ = true;
    }
    bool sendThoughts() {
        app::Thoughts o; { const std::scoped_lock l(d_); if (!thinking_ || !view_ || thoughts_.empty()) return false; thinking_ = false; o.head = {thoughts_.back().run, thoughts_.back().pos, watched_}; for (const auto& t : thoughts_) { const auto p = Galaxy::place(*view_, t.state.data()); o.points.insert(o.points.end(), p.begin(), p.end()); } for (const auto& [c, i] : thoughts_.back().nearest) { o.nearest.push_back(u(i)); o.closeness.push_back(c); } } pages_.thoughts(o); return true;
    }
    /// Gives the attention probe its directions once the study is done and the block is known; takes a fraction of a second, on the thread of the feed.
    void aim() { std::shared_ptr<const Sense> s; int b; { const std::scoped_lock l(d_); if (!due_ || !sense_ || aimed_ < 0) return; due_ = false; s = sense_; b = aimed_; } if (static_cast<usize>(b) < s->blocks()) source_.aim(static_cast<usize>(b), s->aims(static_cast<usize>(b))); }
    std::string steer(const std::vector<float>& k) {
        std::shared_ptr<const Sense> s; { const std::scoped_lock l(d_); s = sense_; } ensure(s != nullptr, "the study of meaning has not been run"); ensure(k.size() == Sense::STYLES && std::ranges::all_of(k, [](float x) { return std::abs(x) <= 20; }), "steering strengths");
        source_.steer(s->pushBlock(), std::ranges::any_of(k, [](float x) { return x != 0; }) ? s->steering(k) : std::vector<float>{}); return {};
    }
    /// Row of the output head of a word: its direction, of length 1, and its length.
    Vector direction(u32 id) { return row(id).direction; }
    Word row(u32 id) {
        { const std::scoped_lock l(w_); if (const auto i = vectors_.find(id); i != vectors_.end()) return i->second; } std::vector<float> v(D); if (id < shape_.words) v = source_.wordVector(id); double n = 0; for (const float x : v) n += static_cast<double>(x) * x; if (n > 0) for (auto& x : v) x = static_cast<float>(x / std::sqrt(n));
        const std::scoped_lock l(w_); if (vectors_.size() >= 3000) vectors_.clear(); return vectors_.insert_or_assign(id, Word{std::make_shared<const std::vector<float>>(std::move(v)), static_cast<float>(std::sqrt(n))}).first->second;
    }
    std::shared_ptr<const Pca> common() { const std::scoped_lock l(d_); return map_; }
    /// The words of the study that are a single token, placed by their row of the output head in the three directions that spread them most.
    /// This basis never changes: two texts are seen in the same space.
    std::string sky() {
        { const std::scoped_lock l(d_); if (map_) return sky_; } ensure(source_.describe().ready, "the model is loading"); std::vector<u32> ids; JsonArray groups, words, tokens, points; std::vector<usize> group(Sense::words().size(), 5); for (usize q = Sense::COUNT; q-- > 0;) for (const usize w : Sense::of(q)) group[w] = ANALOGIES[q].group;
        for (usize w = 0; w < group.size(); ++w) { const auto t = source_.tokens(" " + Sense::words()[w]); if (t.size() != 1 || std::ranges::find(ids, t[0]) != ids.end()) continue; ids.push_back(t[0]); tokens.push_back(static_cast<u64>(t[0])); words.push_back(Sense::words()[w]); groups.push_back(static_cast<u64>(group[w])); }
        ensure(ids.size() > 8, "too few words made of a single token"); auto p = std::make_shared<Pca>(D, ids.size()); for (const u32 i : ids) p->add(*direction(i)); p->refine(60); for (const float x : p->points()) points.push_back(std::round(static_cast<double>(x) * 1e5) / 1e5); const auto share = static_cast<double>(p->shares()[3]);
        const std::scoped_lock l(d_); map_ = std::move(p); return sky_ = dump(JsonObject{{"ids", std::move(tokens)}, {"words", std::move(words)}, {"groups", std::move(groups)}, {"points", std::move(points)}, {"share", share}});
    }
    void walk(const Frame& f, u32 run) {
        std::shared_ptr<const Sense> sense; { const std::scoped_lock l(d_); sense = sense_; } const auto map = common(); auto& p = paths_; if (p.head.empty()) p.head = {0, u(f.blocks), 0, 0}; const u32 pos = u(f.pos + f.lensToken);
        if (!f.threads.empty()) { ++p.head[3]; for (const u32 x : {run, pos, static_cast<u32>(f.levels.threads)}) p.threadTokens.push_back(x); for (const auto& t : f.threads) { p.sources.push_back(t.pos); p.threads.insert(p.threads.end(), {t.weight, t.along[0], t.along[1], t.along[2]}); } }
        if (f.path.empty()) return; const usize n = f.blocks * 2; ++p.head[2]; p.tokens.push_back(run); p.tokens.push_back(pos); const auto state = [&](usize k) { return f.path.data() + k * D; };
        for (usize k = 0; k < n; ++k) { double s = 0; if (k > 0) for (usize i = 0; i < D; ++i) { const double e = static_cast<double>(state(k)[i]) - state(k - 1)[i]; s += e * e; } p.jumps.push_back(static_cast<float>(std::sqrt(s))); }
        for (usize k = 0; k < n; ++k) { const auto x = map ? map->place(state(k), false) : std::array<float, 3>{}; p.comet.insert(p.comet.end(), x.begin(), x.end()); }
        if (!own_) own_ = std::make_unique<Pca>(D, n); for (usize k = 0; k < n; ++k) own_->add({state(k), D}); own_->refine(5); const auto q = own_->points(); p.own.insert(p.own.end(), q.begin(), q.end()); p.share.push_back(own_->shares()[3]);
        if (f.lens.size() == f.blocks * Frame::LENS) { // the likeliest words, at the length of the last state
            double s = 0; for (usize i = 0; i < D; ++i) s += static_cast<double>(state(n - 1)[i]) * state(n - 1)[i]; const auto length = static_cast<float>(std::sqrt(s)); std::vector<float> v(D); for (usize k = 0; k < Frame::LENS; ++k) { const u32 id = f.lens[(f.blocks - 1) * Frame::LENS + k].index; const auto w = direction(id); for (usize i = 0; i < D; ++i) v[i] = (*w)[i] * length; const auto x = own_->place(v.data()); p.goals.push_back(id); p.places.insert(p.places.end(), x.begin(), x.end());
                const auto r = row(id); for (usize h = 0; h < n; ++h) { double z = 0; for (usize i = 0; i < D; ++i) z += static_cast<double>((*r.direction)[i]) * state(h)[i]; p.pulls.push_back(static_cast<float>(z * r.length)); } }
        } else { p.goals.resize(p.goals.size() + Frame::LENS, u(shape_.words)); p.places.resize(p.places.size() + Frame::LENS * 3); p.pulls.resize(p.pulls.size() + Frame::LENS * n); }
        if (sense) for (usize b = 0; b < f.blocks; ++b) { const auto a = sense->needle(b, state(b * 2 + 1)); p.needles.insert(p.needles.end(), a.begin(), a.end()); const auto w = sense->onField(state(b * 2 + 1)); p.field.insert(p.field.end(), w.begin(), w.end()); }
    }

    /// Under `m_`.
    u32 runOf(u64 seq) { while (starts_.size() > 1 && starts_[1].after < seq) starts_.pop_front(); return starts_.empty() || starts_[0].after >= seq ? 0 : starts_[0].run; }
    /// Adds one step to the message being prepared. Rows of refused drafts are only counted.
    void take(const Frame& f) {
        u32 run; { const std::scoped_lock l(m_); run = runOf(f.seq); } if (!f.path.empty() || !f.threads.empty()) walk(f, run); think(f, run);
        const std::scoped_lock l(d_); gather(f, run); auto& s = steps_; const usize n = std::min(f.accepted ? f.accepted : f.t, f.t); if (s.steps.empty()) { s.head = {0, 0, u(f.layers), u(f.blocks), 0, 0}; } s.head[4] += u(n); ++s.head[5];
        for (const u32 x : {run, u(f.pos), u(f.t), u(n), u32{f.speculative}, f.info.kept[0], f.info.kept[1], f.info.kept[2], f.info.kept[3]}) s.steps.push_back(x);
        for (usize k = 0; k < n; ++k) { s.tokens.push_back(run); s.tokens.push_back(u(f.pos + k)); s.tokens.push_back(f.tokens[k]); }
        const double at = file_ ? std::chrono::duration<double>(Clock::now() - recording_).count() : 0;
        for (usize k = 0; k < n; ++k) for (usize b = 0; b < f.layers; ++b) { // decreasing weight, as the router ranks them
            const usize c = shape_.chosen; std::vector<std::pair<float, u32>> e(c); const bool on = !f.experts.empty(); for (usize i = 0; i < c; ++i) { const usize x = (b * f.t + k) * c + i; e[i] = on ? std::pair{f.weights[x], f.experts[x]} : std::pair{0.f, 0xFFFFu}; } if (on) std::ranges::stable_sort(e, std::greater{}, &std::pair<float, u32>::first);
            for (const auto& [w, i] : e) { s.experts.push_back(static_cast<std::uint16_t>(i)); s.weights.push_back(w); } if (file_ && on) { std::vector<u32> x(c); std::vector<float> w(c); for (usize i = 0; i < c; ++i) { w[i] = e[i].first; x[i] = e[i].second; } file_->lookup(at, f.pos + k, b, x, w); }
        }
        for (usize k = 0; k < n; ++k) for (usize b = 0; b < f.blocks; ++b) for (usize i = 0; i <= f.streams; ++i) s.norms.push_back(f.norms.empty() ? 0.f : f.norms[(b * f.t + k) * (f.streams + 1) + i]);
        const usize had = s.stages.size(), rows = s.head[5] - 1; for (const auto& [k, us] : f.info.stages) if (std::ranges::find(s.stages, k) == s.stages.end()) s.stages.emplace_back(k);
        if (const usize w = s.stages.size(); w != had) { std::vector<float> t(rows * w); for (usize r = 0; r < rows; ++r) std::copy_n(s.times.begin() + static_cast<std::ptrdiff_t>(r * had), had, t.begin() + static_cast<std::ptrdiff_t>(r * w)); s.times = std::move(t); } const usize w = s.stages.size(), base = s.times.size(); s.times.resize(base + w); for (const auto& [k, us] : f.info.stages) s.times[base + static_cast<usize>(std::ranges::find(s.stages, k) - s.stages.begin())] = us / 1000;
        const auto units = [](const std::vector<Unit>& v, usize from, usize count, std::vector<u32>& ids, std::vector<float>& x) { if (v.size() < from + count) return; ids.clear(); x.clear(); for (usize i = 0; i < count; ++i) { ids.push_back(v[from + i].index); x.push_back(v[from + i].value); } };
        const bool small = f.t <= Probe::SMALL; const usize last = small ? n - 1 : 0; units(f.units, last * Frame::UNITS, Frame::UNITS, s.unitIds, s.unitValues); units(f.expertUnits, last * 10 * Frame::EXPERT_UNITS, 10 * Frame::EXPERT_UNITS, s.expertUnitIds, s.expertUnitValues);
        if (!memory_ && !f.gdp.empty()) { const auto d = source_.describe(); memory_ = d.memoryHeads * d.memoryLines; } const usize gs = memory_; // the model says it once loaded
        if (gs && f.gdp.size() >= (last + 1) * gs) s.gdp.assign(f.gdp.begin() + static_cast<std::ptrdiff_t>(last * gs), f.gdp.begin() + static_cast<std::ptrdiff_t>((last + 1) * gs)); if (f.kept.size() >= (last + 1) * 2048) s.kept.assign(f.kept.begin() + static_cast<std::ptrdiff_t>(last * 2048), f.kept.begin() + static_cast<std::ptrdiff_t>((last + 1) * 2048)); else if (f.levels.indexer >= 0) s.kept.clear();
        if (!f.choices.empty()) for (usize k = f.choiceFrom; k < n; ++k) { s.choiceTokens.push_back(run); s.choiceTokens.push_back(u(f.pos + k)); for (usize w = 0; w < Frame::LENS; ++w) { const auto& x = f.choices[(k - f.choiceFrom) * Frame::LENS + w]; s.choiceIds.push_back(x.index); s.choiceValues.push_back(x.value); } }
        if (f.speculative) for (usize k = n; k < f.t; ++k) for (const u32 x : {u(rows), u(k), f.tokens[k]}) s.refused.push_back(x);
        if (!f.lens.empty()) { s.lensTokens.push_back(run); s.lensTokens.push_back(u(f.pos + f.lensToken)); for (const auto& x : f.lens) { s.lensIds.push_back(x.index); s.lensValues.push_back(x.value); } }
        if (!f.pushes.empty()) { s.pushTokens.push_back(run); s.pushTokens.push_back(u(f.pos + f.lensToken)); for (usize b = 0; b < f.blocks; ++b) { for (usize k = 0; k < Frame::PUSHES; ++k) { const auto& x = f.pushes[b * Frame::PUSHES + k]; s.pushIds.push_back(x.index); s.pushValues.push_back(x.value); } s.pushValues.push_back(f.pushed[b]); } }
        if (const usize from = f.latentFrom; f.levels.latent == block_ && from < n && f.latent.size() >= (n - from) * D) for (usize k = std::max(from, n > KEEP ? n - KEEP : 0); k < n; ++k) { pca_.add(std::span(f.latent).subspan((k - from) * D, D)); points_.push_back({run, u(f.pos + k), f.tokens[k]}); if (points_.size() > KEEP) points_.pop_front(); moved_ = true; }
    }

    // --- one message per tick, each kind in turn -------------------------------------------------------------------------------
    bool sendText() { app::Text t; { const std::scoped_lock l(m_); if (text_.pieces.empty() || (!events_.empty() && !events_.front().last)) return false; t = std::exchange(text_, app::Text{.run = text_.run}); } pages_.text(t); return true; }
    bool sendEvent() { std::string e; { const std::scoped_lock l(m_); if (events_.empty() || (events_.front().last && !text_.pieces.empty())) return false; e = std::move(events_.front().json); events_.pop_front(); } pages_.event(e); return true; }
    bool sendSteps() { if (steps_.steps.empty()) return false; steps_.head[0] = ++number_; steps_.head[1] = static_cast<u32>(source_.lost()); pages_.steps(steps_); steps_ = {}; return true; }
    bool sendPaths() { if (paths_.head.empty()) return false; paths_.head[0] = ++walks_; pages_.paths(paths_); paths_ = {}; return true; }
    bool sendCloud() {
        app::Cloud c; { const std::scoped_lock l(d_); const bool due = pca_.size() > 1 && Clock::now() - refined_ >= REFINE; if (!moved_ && !(stale_ && due)) return false; stale_ = moved_ && !due; if (due) { pca_.refine(pca_.size() < 64 ? 6 : 2); refined_ = Clock::now(); } moved_ = false; const auto s = pca_.shares(); c.head = {pca_.version(), static_cast<u32>(block_), u32{pca_.frozen()}}; c.points = pca_.points(); c.shares.assign(s.begin(), s.end()); for (const auto& p : points_) { c.tokens.push_back(p.run); c.tokens.push_back(p.pos); c.tokens.push_back(p.id); } }
        pages_.cloud(c); return true;
    }
    bool sendStatus() { auto s = status(); if (s == said_) return false; pages_.status(s); said_ = std::move(s); return true; }
    void loop(std::stop_token stop) {
        Frame f; usize turn = 0; auto next = Clock::now(); while (!stop.stop_requested()) {
            try { aim(); bool ended; { const std::scoped_lock l(d_); ended = pair_ && pair_->over; } int read = 0; for (; read < 32 && source_.frame(f); ++read) take(f); if (ended && read == 0) compare(); } catch (const std::exception& e) { paths_ = {}; const std::scoped_lock l(m_); trouble_ = e.what(); } // the answer goes on, and the page says why a view is empty
            bool sent = false; for (usize i = 0; i < 7 && !sent; ++i) { switch (turn++ % 7) { case 0: sent = sendText(); break; case 1: sent = sendSteps(); break; case 2: sent = sendCloud(); break; case 3: sent = sendEvent(); break; case 4: sent = sendPaths(); break; case 5: sent = sendThoughts(); break; default: sent = sendStatus(); } }
            next = std::max(next + TICK, Clock::now()); std::this_thread::sleep_until(next);
        }
    }
};

} // namespace halo
