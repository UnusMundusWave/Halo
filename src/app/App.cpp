// Author: UnusMundusWave
//
// The interface: the engine in the background, the OpenAI server beside it, and the feed that shows both to the page.
#include "App.hpp"
#include "Window.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <print>
#include <span>
#include <string>
#include <utility>
#include <vector>
import halo.util;
import halo.gguf;
import halo.json;
import halo.tokenizer;
import halo.chat;
import halo.models;
import halo.nano;
import halo.host;
import halo.server;
import halo.source;
import halo.demo;
import halo.sense;
import halo.study;
import halo.galaxy;
import halo.districts;
import halo.feed;

namespace {
using namespace halo;

/// The real engine, loaded in the background while the page is already open.
class Live : public Source {
public:
    Live(const app::Options& o, std::function<void(const Job&, u64)> begins) : options_(o), file_(Gguf::open(o.model)), size_(sizeOf(file_)), tok(file_), chat(file_, tok), begins_(std::move(begins)),
        host([this] { return openModel(Gguf::open(options_.model), {.context = options_.ctx, .batch = options_.ub, .layers = options_.layers, .exact = options_.exact, .drafts = options_.drafts > 0, .draft = options_.draft, .eyes = options_.eyes, .squares = options_.squares}, [this](usize i, usize n) { done_ = i; total_ = n; }); }, options_.drafts,
             [this](const Job& j) { begins_(j, host.engine()->published()); }) {}
    Description describe() override {
        Description d{.model = std::filesystem::path(options_.model).stem().string(), .ctx = options_.ctx, .drafts = options_.drafts, .done = done_, .total = total_, .width = size_.width, .words = size_.words, .signs = tok.signs, .meaning = file_.text("general.architecture") == "nemochonk" || file_.text("general.architecture") == "qwen4exp", .chats = chat.answers()}; d.error = host.failure();
        if (auto* e = host.engine()) { const auto& p = e->plan(); d.ready = true; d.ctx = e->context(); d.drafts = std::min(d.drafts, e->drafts()); d.device = e->device(); d.formats = e->formats(); d.gib = e->gib(); d.experts = p.experts; d.chosen = p.chosen; d.heads = p.heads; d.streams = p.streams; d.memoryHeads = p.memoryHeads; d.memoryLines = p.memoryLines; d.probes = p.probes; d.memory = p.memory; d.units = p.units; for (usize i = 0; i < p.blocks; ++i) d.kinds.push_back(p.kind(i)); } return d;
    }
    bool frame(Frame& f) override { const std::scoped_lock l(m_); auto* e = studying_ ? nullptr : host.engine(); return e && e->frame(f); }
    std::vector<u32> tokens(const std::string& s) override { return tok.encode(s, false); }
    std::vector<float> wordVector(u32 i) override { return wordOf(file_, i); }
    std::vector<float> patterns(usize block) override { return patternsOf(file_, block); }
    void steer(usize block, std::vector<float> v) override { host.steer(block, std::move(v)); }
    /// The directions are carried back through the output projection here, off the engine thread, which only receives the result.
    void aim(usize block, std::vector<float> d) override { auto* e = dynamic_cast<Nano*>(host.engine()); if (!e) return; std::vector<float> o; for (usize a = 0; a < 3; ++a) { const auto x = e->fromValues(block, std::span(d).subspan(a * Nano::D, Nano::D)); o.insert(o.end(), x.begin(), x.end()); } host.soon([o = std::move(o)](Model& x) { if (auto* y = dynamic_cast<Nano*>(&x)) y->aim(o); }); }
    void study(std::function<void(usize, usize)> progress, std::function<void(std::shared_ptr<const Sense>, const std::string&)> done) override {
        aloneModel<Sense>([this, progress = std::move(progress)](Model& m, const std::atomic<bool>& off) { return halo::study(m, tok, {}, [&](usize i, usize n) { progress(i, n); return !off; }); }, std::move(done));
    }
    void stars(usize block, std::function<void(usize, usize)> progress, std::function<void(std::shared_ptr<const Galaxy>, const std::string&)> done) override {
        aloneModel<Galaxy>([this, block, progress = std::move(progress)](Model& m, const std::atomic<bool>& off) { return halo::galaxy(m, tok, block, DUST, [&](usize i, usize n) { progress(i, n); return !off; }); }, std::move(done));
    }
    void domains(std::function<void(usize, usize)> progress, std::function<void(std::shared_ptr<const Districts>, const std::string&)> done) override {
        aloneModel<Districts>([this, progress = std::move(progress)](Model& m, const std::atomic<bool>& off) { return halo::districts(m, tok, [&](usize i, usize n) { progress(i, n); return !off; }); }, std::move(done));
    }
    u64 lost() override { auto* e = host.engine(); return e ? e->lostFrames() : 0; }
    void look(const ProbeLevels& v) override { host.look(v); }
    void drafts(usize n) override { host.drafts(std::min(n, options_.drafts)); }
    void submit(Job j) override { host.submit(std::move(j)); }
    /// "none": the reasoning is closed before it starts, as in the API.
    std::vector<u32> encode(const Json& b) override {
        const auto* level = b["reasoning_effort"].str(); if (!level || *level != "none") return tok.encode(chat.render(b), true);
        auto ids = tok.encode(chat.render(JsonObject{{"messages", b["messages"]}, {"reasoning_effort", "low"}, {"enable_thinking", false}}), true); if (tailOf(ids, tok.signs) == Tail::None && tok.signs.think != Signs::NONE) { ids.push_back(tok.signs.think); ids.push_back(tok.signs.thinkEnd); } return ids;
    }
    std::string word(u32 i) override { return i < tok.size() ? utf8Lossy(tok.piece(i)) : std::string("?"); }
    u32 eos() override { return tok.eos; }
    std::string id() const { return idOf(file_); }
private:
    static constexpr usize DUST = 4096; // words without a theme
    app::Options options_; Gguf file_; Size size_; std::mutex m_; bool studying_ = false;
    /// A piece of work that has the engine and its probe for itself.
    template <typename T> void aloneModel(std::function<std::shared_ptr<const T>(Model&, const std::atomic<bool>&)> work, std::function<void(std::shared_ptr<const T>, const std::string&)> done) {
        Job j; auto found = std::make_shared<std::shared_ptr<const T>>(); const auto off = j.cancelled; j.done = [found, done = std::move(done)](const Stats&, const std::string& e) { done(*found, e); };
        j.task = [this, found, off, work = std::move(work)](Model& m) { struct Mine { Live& s; explicit Mine(Live& x) : s(x) { set(true); } ~Mine() { set(false); } void set(bool on) { const std::scoped_lock l(s.m_); s.studying_ = on; } } const mine(*this); *found = work(m, *off); }; host.submit(std::move(j));
    }
    template <typename T> void alone(std::function<std::shared_ptr<const T>(Nano&, const std::atomic<bool>&)> work, std::function<void(std::shared_ptr<const T>, const std::string&)> done) {
        aloneModel<T>([work = std::move(work)](Model& m, const std::atomic<bool>& off) { auto* e = dynamic_cast<Nano*>(&m); ensure(e != nullptr, "this study is not available for this model"); return work(*e, off); }, std::move(done));
    }
public:
    Tokenizer tok; Chat chat;
private:
    std::function<void(const Job&, u64)> begins_; std::atomic<usize> done_ = 0, total_ = 0;
public:
    Host host; // last: its thread uses the rest
};
}

int app::run(const Options& o) {
    Feed* feed = nullptr; const WindowOptions w{.window = o.window, .port = o.uiPort, .root = o.root}; const std::string folder = "recordings";
    if (o.demo) {
        Demo d(o.pace, [&](const Job& j, u64 n) { if (feed) feed->begins(j, n); }, o.shape); Feed f(d, [&](u32 i) { return std::pair{d.word(i), i < 2}; }, folder); feed = &f; return show(f.calls(), w, [&](const Pages& p) { f.open(p); }, [&] { f.close(); });
    }
    Live live(o, [&](const Job& j, u64 n) { if (feed) feed->begins(j, n); }); Feed f(live, [&](u32 i) { return i < live.tok.size() ? std::pair{std::string(live.tok.piece(i)), static_cast<bool>(live.tok.control[i])} : std::pair{std::string(), true}; }, folder); feed = &f;
    const Defaults d{.sampling = {o.temp, o.topP, o.minP, 0, o.topK}, .seed = o.seed, .think = o.think, .model = std::filesystem::path(o.model).filename().string(), .id = live.id()};
    std::unique_ptr<Server> api; try { api = std::make_unique<Server>(live.host, live.tok, live.chat, o.port, d); std::println(stderr, "API on http://127.0.0.1:{}/v1", api->port()); } catch (const std::exception& e) { std::println(stderr, "no API: {}", e.what()); }
    const int code = show(f.calls(), w, [&](const Pages& p) { f.open(p); }, [&] { f.close(); }); api.reset(); return code;
}
