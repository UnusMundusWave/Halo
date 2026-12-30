// Author: UnusMundusWave
//
// Halo — qwen: forward pass of Qwen3.8 Flash Next (architecture qwen4exp) on the GPU, with the weights of the file, bit for bit.
// Four streams of 2560 values. Every part reads a gated mean of the four and writes back into each with a strength of its own: 48 blocks of a mixer
// (a memory, or one block in four an attention whose indexer picks what it reads) then 512 experts, ten at work; and a table of n-grams that writes once, at the entry of block 1.
// The probes read the state after each of these writes through the mixer of the head, that is, as the head would read it.
module;
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef _WIN32
#include <windows.h>
#endif
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <format>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
export module halo.qwen;
export import halo.model;
import halo.util;
import halo.gguf;
import halo.quant;
import halo.vk;
import halo.picture;
import halo.sight;

extern "C++" std::span<const std::uint32_t> haloSpirv(std::string_view name); // cmake/Shaders.cmake

namespace halo {
constexpr usize D = 2560, S = 4 * D, LOW = 320, MOST = 2112, KEEP = 2048, VALUES = 6144, CHANNELS = 10240, STATE = 48 * 128 * 128 * 4, BACK = 9, FEW = 5, PLACES = FEW + 1, ROWS = 8, LAG = 8;
struct Weights { Buf w; usize rows = 0, cols = 0; u32 fmt = 0; };
/// Matrices one under the other; the file may hold them in several formats.
struct Stack { std::vector<Weights> parts; usize rows = 0, cols = 0; };
struct Mixer { Buf gain; Stack down, up; Buf inject; };
struct Memory { Stack in, gates, out; Buf conv, a, dt, gain, state, past; };
struct Attention { Stack in, index, out; Buf qn, kn, iqn, ikn, keys, values, raw, groups; };
struct Block { Mixer first, second; std::optional<Memory> memory; std::optional<Attention> attention; Stack route, shared, sharedDown; Weights gate, up, down; Buf sharedGate; };
/// The layer that writes drafts: a word and the state before it give the next word.
struct Draft { Block block; Mixer exit; Stack word, hidden; Buf wordGain, hiddenGain, emb, states, start, saved, e, h, eLow, hLow, eOut, hOut, hid, scores, best; };
struct Table { Stack in; Buf kn, qn, cn, conv, past; std::array<u64, 3> mix{}; std::vector<u64> sizes, offsets; const Tensor* rows = nullptr; };
/// What the module knows of a conversation that waits; its caches and states stay in their places on the card.
struct Seat { usize place = 0; std::array<usize, Model::SNAPS> placed{}; bool turned = false; usize pos = 0, slot = 0, fed = 0, base = 0; u64 last = 0; std::vector<u32> recent; std::array<u32, 2> before{}; std::array<std::array<u32, 2>, Model::SNAPS> saved{}; };
/// What the last part has computed and not yet written into the streams.
struct Pending { u32 how = 0; u64 y = 0, strength = 0; u32 cut = 1; };
u32 u(usize x) { return static_cast<u32>(x); }
Phase join(Phase a, Phase b) { for (auto& c : b) a.push_back(std::move(c)); return a; }
bool held(const Weights& w) { return w.fmt == 42 || (w.fmt >= 18 && w.fmt <= 23); }
} // namespace halo

export namespace halo {

class Qwen final : public Model {
public:
    struct Options { usize ctx = 8192, batch = 2048, layers = ~usize{0}; std::string draft; bool exact = false; usize seats = 1; std::string eyes; usize squares = 0; float sureness = 0.4f; };

    Qwen(Gguf file, Options o, const std::function<void(usize, usize)>& progress) : g(std::move(file)), ctx_(roundUp(o.ctx, 256)), ub_(roundUp(std::max<usize>(o.batch, 32), 16)), exact_(o.exact), seats_(std::max<usize>(o.seats, 1)), kept_(seats_) {
        const auto n = [&](const char* k) { return g.num(std::format("qwen4exp.{}", k)); }; ensure(g.text("general.architecture") == "qwen4exp", "a Qwen3.8 Flash Next file expected (qwen4exp architecture)");
        ensure(n("embedding_length") == D && n("attention.head_count") == 24 && n("attention.head_count_kv") == 2 && n("attention.key_length") == 256 && n("expert_count") == 512 && n("expert_used_count") == 10 && n("expert_feed_forward_length") == 640 && n("ssm.group_count") == 16 && n("ssm.time_step_rank") == 48 && n("ssm.state_size") == 128 && n("ssm.conv_kernel") == 4 && n("hyper_connection.count") == 4 && n("hyper_connection.low_rank") == LOW && n("attention.indexer.top_k") == KEEP && n("attention.indexer.head_count") == 4 && n("attention.indexer.key_length") == 128 && n("rope.dimension_count") == 64, "dimensions other than those of Qwen3.8 Flash Next");
        const usize all = n("block_count"), count = std::min(all, o.layers), table = g.get("qwen4exp.ple.layers")->a()->at(0).u().value(); auto& p = plan_; p = {.architecture = "qwen4exp", .title = g.text("general.name"), .width = D, .words = g.t("output.weight").rows(), .blocks = count, .context = ctx_, .heads = 24, .streams = 4, .experts = 512, .chosen = 10, .memoryHeads = 48, .memoryLines = 128, .probes = "routes,norms,timings,words,choices,units,state,indexer,latent,path,attention,streams"};
        if (!o.eyes.empty()) eyes_.emplace(gpu, o.eyes, D, o.squares, u(g.num("qwen4exp.ple.image_token_id"))); usize need = 0; for (const auto& [k, t] : g.tensors) if (!k.starts_with("per_layer") && !k.starts_with("token_embd")) if (const auto b = blockOf(k); !b || *b < count) need += t.rowBytes() * t.rows(); const usize room = gpu.freeVram(); ensure(need + (usize{2} << 30) < room, "{:.1f} GB of weights, {:.1f} GB free on the GPU: close what else uses it", static_cast<double>(need) / 1e9, static_cast<double>(room) / 1e9);
        head_ = load({"output.weight"}); exit_ = mixer("output_hc", false);
        for (usize i = 0; i < count; ++i) { progress(i, count); if (i == table) { loadTable(i); p.writes.push_back({i, Part::Table, 2 * count}); } blocks_.push_back(loadBlock(i)); p.writes.push_back({i, blocks_[i].attention ? Part::Attention : Part::Memory, 2 * i}); p.writes.push_back({i, Part::Experts, 2 * i + 1}); p.units.push_back(640); }
        ensure(o.sureness >= 0.f && o.sureness <= 1.f && std::isfinite(o.sureness), "--sureness must be between 0 and 1"); sureness = o.sureness;
        progress(count, count); at_ = table; allocate(g.real("qwen4exp.rope.freq_base")); if (!o.draft.empty()) loadDraft(o.draft); for (usize k = seats_; k-- > 0;) { seat(k); reset(); } if (count > table) warm();
    }
    ~Qwen() override {
        { const std::scoped_lock l(early_.m); early_.stop = true; early_.queue.clear(); }
        early_.cv.notify_all();
        if (early_.worker.joinable()) early_.worker.join();
        if (next_.done.valid()) next_.done.wait();
    }
    const Plan& plan() const override { return plan_; }
    usize context() const override { return ctx_; }
    usize batch() const override { return exact_ ? FEW : ub_; }

    Album* album() override { return eyes_ ? &eyes_->album : nullptr; }
    void reset() override { pos = fed_ = base_ = place_ = 0; slot_ = 0; held_.reset(); if (draft_) std::memset(draft_->states.map + here(draft_->states), 0, S * 4); before_ = {ends_, ends_}; for (const auto& b : blocks_) if (b.memory) std::memset(b.memory->state.map + here(b.memory->state), 0, STATE); }
    std::span<const float> step(std::span<const u32> tokens, usize nlog, Profile* prof = nullptr) override {
        const usize t = tokens.size(); ensure(t >= 1 && t <= ub_ && nlog <= std::min(t, FEW), "batch of {} tokens", t); ensure(pos + t <= ctx_, "context full ({} tokens)", ctx_); ensure(std::ranges::all_of(tokens, [&](u32 k) { return k < plan_.words || (eyes_ && isPicture(k)); }), "token outside the vocabulary"); if (eyes_) eyes_->look(tokens, false);
        const auto before = [&](std::array<u32, 2> b) { for (const u32 k : tokens) b = {k, b[0]}; return b; };
        bool soon = std::ranges::equal(early_.tokens, tokens); if (!soon) { early(tokens); if (!ahead(tokens)) { soon = t <= FEW; if (soon) for (const u32 k : tokens) early(k); else fetch(tokens, before_, b_.emb, b_.grams); } } if (read_ + t <= coming_.size() && std::ranges::equal(tokens, std::span(coming_).subspan(read_, t))) { read_ += t; if (coming_.size() > read_) foresee(before(before_), t); } else coming_.clear();
        watched_ = levels_.any() ? (spec_ ? 0 : t - 1) : ~usize{0}; heavy_ = t > 16; prof_ = prof; if (levels_.timings && !prof) { times_.clear(); prof_ = &times_; } const auto P = [](u64 a) { return Pc().p(a); };
        const bool wide = t > FEW; const auto low = [&](const Buf& b) { return wide ? b.addr : 0; };
        if (draft_ && fed_ < pos) catchUp(); if (draft_) { if (pos > base_) phase("copy", {copy(state(pos), state(base_), S)}); base_ = pos; recent_.assign(tokens.begin(), tokens.end()); } base0_ = pos; place0_ = place_; place_ = lay(tokens, 0); came_ = before_; st_ = b_.st.addr;
        phase("streams", {cmd("start", P(b_.emb.addr).p(st_), t)}); Pending w; usize points = 0;
        for (usize i = 0; i < blocks_.size(); ++i) {
            const auto& l = blocks_[i];
            if (table_ && i == at_) {
                Phase first = streams(w, nullptr, t); if (wide) { first.push_back(half(b_.grams.addr, b_.gramsLow.addr, D, t)); phase("table", std::move(first)); first.clear(); } phase("table", join(std::move(first), prod(table_->in, b_.grams.addr, low(b_.gramsLow), D, b_.y.addr, 5 * D, t))); capture(points, t);
                phase("table", {cmd("table", P(b_.y.addr).p(st_).p(table_->kn.addr).p(table_->qn.addr).p(table_->cn.addr).p(b_.wide.addr).p(own(table_->past)).u(u(pos)).u(u(ub_ + 16)), t)});
                phase("table", {cmd("table_conv", P(table_->conv.addr).p(own(table_->past)).p(b_.wide.addr).u(u(pos)).u(u(ub_ + 16)).u(u(S)), S / 256, t)});
                w = {2, b_.wide.addr, 0};
            }
            read(l.first, w, points, t, false); if (l.memory) remember(*l.memory, t, static_cast<int>(i)); else attend(*l.attention, pos, t, static_cast<int>(i));
            w = {1, b_.mixed.addr, b_.strength.addr, cuts(t, 2)}; read(l.second, w, points, t); work(l, t, static_cast<int>(i)); w.cut = 1;
            const bool doSteer = i == steerBlock_, doLat = static_cast<int>(i) == levels_.latent;
            if (doSteer || doLat) {
                phase("streams", streams(w, doLat && !doSteer ? &exit_ : nullptr, t));
                if (doSteer) { phase("streams", {{pipe("steer", {u(S / 4)}), Pc().p(st_).p(steer_.addr).f(std::span(&steerStrength_, 1)), u(t), 1}}); if (doLat) phase("probes", streams({}, &exit_, t)); }
                capture(points, t); if (doLat) gather(exit_, b_.n.addr, b_.lat.addr, 0, t); w = {};
            }
            if (heavy_ && i % 12 == 11) submit();
        }
        const usize keep = std::max<usize>(nlog, 1), from = t - keep; phase("streams", streams(w, &exit_, t)); if (w.how) capture(points, t); gather(exit_, b_.n.addr + from * S * 4, b_.hid.addr, 0, keep); last_ = b_.hid.addr + (keep - 1) * D * 4; Phase end; if (nlog) end = mul(head_, b_.hid.addr, D, b_.logits.addr, plan_.words, nlog); if (draft_) end.push_back(copy(b_.st.addr, state(base_ + 1), t * S)); if (!end.empty()) phase("head", std::move(end));
        if (watched_ != ~usize{0}) states(points, t); if (soon) ready_ = [&] { ensure(early(tokens), "other words were fetched"); }; if (soon && heavy_) { ready_(); ready_ = {}; } submit(); ready_ = {}; if (watched_ != ~usize{0}) publish(tokens, points);
        before_ = before(before_); pos += t; slot_ = (slot_ + (wide ? 1 : t)) % PLACES; if (draft_ && wide) feed(base_, t, b_.emb.addr, state(base_), true); return b_.logits.floats(nlog * plan_.words);
    }
    void expect(std::span<const u32> tokens) override { if (eyes_) eyes_->look(tokens, true); coming_.assign(tokens.begin(), tokens.end()); read_ = 0; }
    std::span<const float> again() override { ensure(pos > 0, "nothing read yet"); phase("head", mul(head_, last_, D, b_.logits.addr, plan_.words, 1)); prof_ = nullptr; submit(); return b_.logits.floats(plan_.words); }
    std::span<const float> logitsOf(usize i) const override { return b_.logits.floats((i + 1) * plan_.words).subspan(i * plan_.words); }
    /// The cache of the attentions is written by position: only the memories, the short past of the convolutions and the last state are to be kept.
    void snapshot(usize k, std::optional<usize> restore) override {
        ensure(k < SNAPS, "snapshot {}", k); if (restore) { pos = fed_ = base_ = *restore; slot_ = 0; before_ = saved_[k]; place_ = placed_[k]; last_ = own(b_.last); } else { saved_[k] = before_; placed_[k] = place_; if (draft_ && fed_ < pos) catchUp(); } Phase v; const auto c = [&](u64 a, u64 b, usize n) { v.push_back(restore ? copy(b, a, n) : copy(a, b, n)); };
        for (const auto& b : blocks_) if (b.memory) { const auto& m = *b.memory; c(own(m.state) + slot_ * STATE, own(m.state) + (PLACES + k) * STATE, STATE / 4); c(own(m.past), own(m.past) + (1 + k) * CHANNELS * 32, CHANNELS * 8); }
        if (table_) for (usize i = 1; i <= std::min(pos, BACK); ++i) c(own(table_->past) + (pos - i) % (ub_ + 16) * S * 4, own(table_->past) + (ub_ + 16 + k * BACK + i - 1) * S * 4, S); c(last_, own(b_.last) + (1 + k) * D * 4, D); if (draft_) c(state(pos), own(draft_->saved) + k * S * 4, S); phase("copy", std::move(v)); prof_ = nullptr; submit();
    }

    usize seats() const override { return seats_; }
    usize batchSeats() const override { return std::min(seats_, FEW); }
    void seat(usize k) override {
        ensure(k < seats_, "conversation {}", k); if (k == seat_) return; if (pos > 0 && last_ != own(b_.last)) { phase("copy", {copy(last_, own(b_.last), D)}); last_ = own(b_.last); }
        const auto change = [&](Seat& s) { std::swap(pos, s.pos); std::swap(slot_, s.slot); std::swap(fed_, s.fed); std::swap(base_, s.base); std::swap(last_, s.last); std::swap(recent_, s.recent); std::swap(before_, s.before); std::swap(saved_, s.saved); std::swap(place_, s.place); std::swap(placed_, s.placed); std::swap(turned_, s.turned); }; change(kept_[seat_]); seat_ = k; change(kept_[k]);
    }
    void stepSeats(std::span<const usize> seats, std::span<const u32> tokens, Profile* prof = nullptr) override { const std::vector<usize> none(seats.size(), 0); specSeats(seats, tokens, none, prof); acceptSeats(none); }
    std::vector<std::vector<u32>> specSeats(std::span<const usize> seats, std::span<const u32> next, std::span<const usize> most, Profile* prof = nullptr) override {
        const usize B = seats.size(); ensure(B >= 1 && B <= batchSeats() && next.size() == B && most.size() == B, "batch of {} seats", B);
        for (usize j = 0; j < B; ++j) {
            ensure(seats[j] < seats_, "conversation {}", seats[j]); for (usize k = 0; k < j; ++k) ensure(seats[k] != seats[j], "duplicate conversation {}", seats[j]);
            const usize p = seats[j] == seat_ ? pos : kept_[seats[j]].pos; ensure(p + 1 + most[j] <= ctx_, "context full ({} tokens)", ctx_); ensure(most[j] < FEW && (most[j] == 0 || draft_), "{} drafts", most[j]); ensure(next[j] < plan_.words || (eyes_ && isPicture(next[j])), "token outside the vocabulary");
        }
        if (eyes_) eyes_->look(next, false); early(std::span<const u32>{}); coming_.clear(); parkSeat(); watched_ = ~usize{0}; heavy_ = spec_ = false; prof_ = prof; if (aside_.empty()) aside_.resize(batchSeats() * FEW * 2 * D);
        std::vector<std::vector<u32>> all(B); const auto add = [&](usize j, u32 k) { auto& v = all[j]; const auto& c = kept_[seats[j]].before; auto* to = reinterpret_cast<u8*>(&aside_[(j * FEW + v.size()) * 2 * D]); ask({k, {v.empty() ? c[0] : v.back(), v.empty() ? c[1] : v.size() == 1 ? c[0] : v[v.size() - 2]}, to, to + D * 4}); v.push_back(k); };
        for (usize j = 0; j < B; ++j) add(j, next[j]);
        usize rows = B; if (draft_) {
            struct Guess { u32 word = 0; float sure = 0; usize row = 0; }; std::vector<Guess> guess(B); auto& d = *draft_; const auto word = [&](usize i, u32 k) { ensure(i < LAG, "write outside the buffer"); copyWord(k, d.emb.map + i * D * 4); };
            for (usize j = 0; j < B; ++j) {
                loadSeat(seats[j]); if (most[j] == 0) { if (pos - fed_ >= FEW - 1) { catchUp(); kept_[seat_].fed = fed_; } continue; }
                const usize n = pos - fed_ + 1; lay({&next[j], 1}, most[j]); for (usize i = 0; i + 1 < n; ++i) word(i, recent_[fed_ - base_ + i]); word(n - 1, next[j]); feed(fed_, n, d.emb.addr, state(fed_), false, j); const auto [k, sure] = likeliest(); guess[j] = {k, sure, n - 1}; kept_[seat_].fed = pos + 1; kept_[seat_].turned = turned_;
            }
            while (rows < ROWS) {
                const auto j = static_cast<usize>(std::ranges::max_element(guess, {}, &Guess::sure) - guess.begin()); auto& x = guess[j]; if (x.sure <= 0 || x.sure < sharedSureness) break; add(j, x.word); ++rows; const usize n = all[j].size(); if (n > most[j]) { x.sure = 0; continue; } if (rows == ROWS) break;
                loadSeat(seats[j]); word(0, x.word); feed(pos + n - 1, 1, d.emb.addr, d.start.addr + (j * LAG + x.row) * S * 4, false, j); const auto [k, sure] = likeliest(); x = {k, x.sure * sure, 0};
            }
        }
        together(seats, all, rows); for (auto& v : all) v.erase(v.begin()); return all;
    }
    void acceptSeats(std::span<const usize> kept) override {
        ensure(kept.size() == lines_.size(), "answers for {} conversations", kept.size()); Phase v;
        for (usize j = 0; j < kept.size(); ++j) {
            const auto& l = lines_[j]; auto& c = kept_[l.seat]; const usize n = kept[j] + 1; ensure(n <= l.words.size(), "{} drafts kept", kept[j]); c.pos = l.pos + n; c.slot = (l.slot + n) % PLACES; c.place = l.place + n; for (usize i = 0; i < n; ++i) c.before = {l.words[i], c.before[0]};
            c.last = ownOf(b_.last, l.seat); v.push_back(copy(b_.hid.addr + (l.from + n - 1) * D * 4, c.last, D));
        }
        phase("copy", std::move(v)); lines_.clear(); loadSeat(seat_);
    }
    void adopt(usize from, usize k, usize n) override {
        ensure(from < seats_ && from != seat_ && k < SNAPS && n <= ctx_, "snapshot {} of conversation {}", k, from); constexpr usize LOT = usize{4} << 20; Phase v; // LOT: bytes of a copy, within what one dispatch may count
        const auto c = [&](const Buf& b, usize off, usize size) { const usize part = b.size / seats_; for (usize i = off; i < off + size; i += LOT) v.push_back(copy(b.addr + from * part + i, b.addr + seat_ * part + i, std::min(LOT, off + size - i) / 4)); };
        const auto cache = [&](const Attention& a) { for (usize h = 0; h < 2; ++h) { c(a.keys, h * ctx_ * 512, n * 512); c(a.values, h * ctx_ * 512, n * 512); } c(a.raw, 0, n * 512); c(a.groups, 0, ceilDiv(n, 4) * 512); };
        for (const auto& b : blocks_) if (b.memory) { c(b.memory->state, (PLACES + k) * STATE, STATE); c(b.memory->past, (1 + k) * CHANNELS * 32, CHANNELS * 32); } else cache(*b.attention);
        if (table_) c(table_->past, (ub_ + 16 + k * BACK) * S * 4, BACK * S * 4); c(b_.last, (1 + k) * D * 4, D * 4); if (draft_) { c(draft_->saved, k * S * 4, S * 4); cache(*draft_->block.attention); } saved_[k] = kept_[from].saved[k]; placed_[k] = kept_[from].placed[k]; if (kept_[from].turned || turned_) { c(b_.turn, 0, n * 256); turned_ = true; } phase("copy", std::move(v)); prof_ = nullptr; submit();
    }

    bool sharedDrafts() const override { return draft_.has_value(); }
    usize drafts() const override { return draft_ ? FEW - 1 : 0; }
    bool paced() const override { return true; }
    /// Writes up to `nd` drafts after `next`, then reads them.
    std::vector<u32> spec(u32 next, usize nd, Profile* prof = nullptr) override {
        auto& d = *draft_; const auto word = [&](usize i, u32 k) { ensure((i + 1) * D * 4 <= d.emb.size, "write outside the buffer"); copyWord(k, d.emb.map + i * D * 4); }; lay({&next, 1}, nd); prof_ = prof; heavy_ = false; std::vector<u32> all{next}; early(next);
        const usize n = pos - fed_ + 1; for (usize i = 0; i + 1 < n; ++i) word(i, recent_[fed_ - base_ + i]); word(n - 1, next); feed(fed_, n, d.emb.addr, state(fed_), false); usize row = n - 1;
        float chain = 1; for (usize i = 0; i < nd; ++i) { const auto [k, sure] = likeliest(); if ((chain *= sure) < sureness) break; all.push_back(k); early(k); if (i + 1 == nd) break; word(0, k); feed(pos + 1 + i, 1, d.emb.addr, d.start.addr + row * S * 4, false); row = 0; }
        fed_ = pos + 1; spec_ = true; step(all, all.size(), prof); spec_ = false; all.erase(all.begin()); return all; // what the layer read after `next` came from its own states: it reads it again, with the true ones
    }
    void accept(std::span<const u32> drafts, usize a) override {
        const usize t = drafts.size() + 1, kept = a + 1; pos = base0_ + kept; slot_ = (slot_ + PLACES - (t - kept)) % PLACES; before_ = came_; place_ = place0_ + kept; for (usize i = 0; i < kept; ++i) before_ = {recent_[i], before_[0]}; last_ = b_.hid.addr + a * D * 4;
        if (held_) { held_->accepted = kept; const std::scoped_lock l(reading_); held_->seq = ++seq_; if (frames_.size() >= 16) { frames_.pop_front(); ++lost_; } frames_.push_back(std::move(*held_)); held_.reset(); }
    }
    float sureness = 0.4f; /// a draft is not written when it and all those before it are less likely than this
    float sharedSureness = 0.6f;

    void look(const ProbeLevels& v) override {
        const std::scoped_lock l(reading_); levels_ = v; frames_.clear(); held_.reset(); if (v.any() && !b_.points.buf) probes();
        const auto valid = [&](int& b, bool attn) { if (b >= static_cast<int>(blocks_.size()) || (b >= 0 && static_cast<bool>(blocks_[static_cast<usize>(b)].attention) != attn)) b = -1; };
        valid(levels_.threads, true); valid(levels_.indexer, true); valid(levels_.gdp, false); if (levels_.flows >= static_cast<int>(blocks_.size())) levels_.flows = -1;
    }
    bool frame(Frame& f) override { const std::scoped_lock l(reading_); if (frames_.empty()) return false; f = std::move(frames_.front()); frames_.pop_front(); return true; }
    u64 published() const override { return seq_; }
    u64 lostFrames() override { const std::scoped_lock l(reading_); return lost_; }
    void steer(usize block, std::span<const float> v, float strength) override { ensure(block < blocks_.size() && v.size() == S, "steering"); if (!steer_.buf) steer_ = gpu.alloc(S * 4, Kind::Vram); steer_.write(0, bytesOf(v)); steerBlock_ = block; steerStrength_ = strength; ++steerId_; }
    void straight() override { if (steerBlock_ != ~usize{0}) { steerBlock_ = ~usize{0}; steerStrength_ = 0; ++steerId_; } }
    u64 steering() const override { return steerId_; }
    std::string device() const override { return gpu.name; }
    double gib() const override { return static_cast<double>(gpu.used) / (1ull << 30); }
    std::string formats() const override { return "as in the file"; }
    std::vector<float> wordVector(u32 id) const override { return g.rows(g.t("output.weight"), id, 1); }

    Gpu gpu; Gguf g;

private:
    struct Buffers { Buf emb, st, n, low, up, x, strength, y, gates, idx, conv, o, on, mixed, g, ids, share, units, sh, hidden, fromShared, q, iq, score, pick, count, seen, hid, last, logits, wide, grams, gramsLow, lowHalf, nLow, xLow, lists, sorted, place, ind, wrote, parts, turn, routes, watchedUnits, list, kept, gdp, lat, points, pn, plow, pup, px, path, rows, scores, best, whole, norms; };
    std::optional<Eyes> eyes_; usize place_ = 0, place0_ = 0; std::array<usize, SNAPS> placed_{}; bool turned_ = false; std::array<float, 32> speed_{};
    Plan plan_; usize ctx_, ub_; bool exact_; usize seats_, seat_ = 0; std::vector<Seat> kept_; usize at_ = 0, slot_ = 0; std::vector<Block> blocks_; Stack head_; Mixer exit_; std::optional<Table> table_; std::optional<Draft> draft_; Buffers b_; Buf steer_; usize steerBlock_ = ~usize{0}; float steerStrength_ = 0; u64 steerId_ = 0; u64 st_ = 0, last_ = 0; usize fed_ = 0, base_ = 0, base0_ = 0; std::vector<u32> recent_; std::array<u32, 2> came_{}; std::vector<u32> coming_; usize read_ = 0; std::map<u32, Buf> groups_; struct Ahead { std::vector<u32> tokens; std::array<u32, 2> before{}; Buf emb, grams; std::future<void> done; } next_; std::function<void()> ready_; std::map<std::pair<std::string, std::vector<u32>>, VkPipeline> pipes_; u32 ends_ = 0; std::array<u32, 2> before_{}; std::array<std::array<u32, 2>, SNAPS> saved_{};
    struct Line { usize seat = 0, from = 0, pos = 0, slot = 0, place = 0; std::vector<u32> words; }; std::vector<Line> lines_; std::vector<float> aside_;
    Phases ph_; Phase beside_; std::vector<std::string_view> labels_; Profile* prof_ = nullptr; Profile times_; usize few_ = FEW; bool heavy_ = false, picked_ = false, indexed_ = false, lowUnits_ = false, spec_ = false; usize watched_ = ~usize{0}; ProbeLevels levels_; std::optional<Frame> held_; std::mutex reading_; std::deque<Frame> frames_; u64 seq_ = 0, lost_ = 0;
    struct EmbCache {
        static constexpr usize SLOTS = 32;
        struct Entry { u32 id = ~0u; u64 age = 0; std::array<float, D> v{}; };
        mutable std::mutex m; mutable u64 tick = 0; mutable std::vector<Entry> entries;
        EmbCache() : entries(SLOTS) {}
        bool find(u32 k, float* out) const {
            const std::scoped_lock l(m);
            for (auto& e : entries) if (e.id == k) { e.age = ++tick; std::memcpy(out, e.v.data(), D * 4); return true; }
            return false;
        }
        void put(u32 k, const float* data) const {
            const std::scoped_lock l(m); usize victim = 0;
            for (usize i = 0; i < SLOTS; ++i) {
                if (entries[i].id == k) { entries[i].age = ++tick; std::memcpy(entries[i].v.data(), data, D * 4); return; }
                if (entries[i].id == ~0u) { victim = i; break; }
                if (entries[i].age < entries[victim].age) victim = i;
            }
            entries[victim].id = k; entries[victim].age = ++tick; std::memcpy(entries[victim].v.data(), data, D * 4);
        }
    } embCache_;
    struct Early {
        struct Job { u32 k = 0; std::array<u32, 2> before{}; u8 *word = nullptr, *grams = nullptr; };
        std::vector<u32> tokens; std::mutex m; std::condition_variable cv, done; std::deque<Job> queue; bool busy = false, stop = false; std::exception_ptr error; std::jthread worker;
    } early_;

    // --- loading ---------------------------------------------------------------------------------------------------------
    static std::optional<usize> blockOf(const std::string& n) { if (!n.starts_with("blk.")) return {}; return std::stoul(n.substr(4)); }
    /// A part of the same size for each conversation, and where the part of the present one begins.
    Buf each(usize bytes) { return gpu.alloc(seats_ * roundUp(bytes, 256), Kind::Vram); }
    usize hereOf(const Buf& b, usize k) const { return b.size / seats_ * k; }
    u64 ownOf(const Buf& b, usize k) const { return b.addr + hereOf(b, k); }
    u64 turnsOf(usize k) const { return eyes_ ? ownOf(b_.turn, k) : b_.turn.addr; }
    usize here(const Buf& b) const { return hereOf(b, seat_); }
    u64 own(const Buf& b) const { return ownOf(b, seat_); }
    void parkSeat() {
        if (pos > 0 && last_ != own(b_.last)) { phase("copy", {copy(last_, own(b_.last), D)}); last_ = own(b_.last); }
        auto& s = kept_[seat_]; s.pos = pos; s.slot = slot_; s.fed = fed_; s.base = base_; s.last = last_; s.recent = recent_; s.before = before_; s.saved = saved_; s.place = place_; s.placed = placed_; s.turned = turned_;
    }
    void loadSeat(usize k) {
        seat_ = k; const auto& s = kept_[k]; pos = s.pos; slot_ = s.slot; fed_ = s.fed; base_ = s.base; last_ = s.last; recent_ = s.recent; before_ = s.before; saved_ = s.saved; place_ = s.place; placed_ = s.placed; turned_ = s.turned;
    }
    Buf vec(const std::string& n) { const auto d = g.all(n); const auto b = gpu.alloc(d.size() * 4, Kind::Vram); b.write(0, bytesOf(d)); return b; }
    Weights one(const std::string& n) { return one(g, n); }
    /// `every`: the experts of the file have that many rows, of which 640 are kept, from the row `first`.
    Weights one(const Gguf& from, const std::string& n, usize every = 0, usize first = 0) {
        const auto& f = from.t(n); const usize rows = every ? f.rows() / every * 640 : f.rows(), rb = f.rowBytes(), tile = rawTile(f.ty, f.cols()), tiles = ceilDiv(rows, 64); Weights m{gpu.alloc(tile * roundUp(tiles, 2), Kind::Vram), rows, f.cols(), rawFormat(f.ty)};
        parallelFor(ceilDiv(tiles, 16), [&](usize c) { const usize r0 = c * 1024, r1 = std::min(rows, r0 + 1024); std::vector<u8> b((r1 - r0) * rb); if (!every) from.readAt(f, r0 * rb, b); else for (usize r = r0; r < r1; r += 64) from.readAt(f, (r / 640 * every + first + r % 640) * rb, std::span(b).subspan((r - r0) * rb, 64 * rb)); for (usize r = r0; r < r1; r += 64) m.w.write(r / 64 * tile, packRaw(f.ty, std::span(b).subspan((r - r0) * rb, std::min<usize>(64, r1 - r) * rb), f.cols())); }); return m;
    }
    Stack load(const std::vector<std::string>& names) { Stack s; for (const auto& n : names) { s.parts.push_back(one(n)); const auto& w = s.parts.back(); ensure(s.cols == 0 || s.cols == w.cols, "{}: {} columns", n, w.cols); s.cols = w.cols; s.rows += w.rows; } return s; }
    Mixer mixer(const std::string& n, bool writes) { Mixer m{vec(n + "_norm.weight"), load({n + "_down.weight"}), load({n + "_up.weight"}), {}}; if (writes) m.inject = vec(n + "_inject.weight"); return m; }
    Block loadBlock(usize i) {
        const auto n = [i](const char* s) { return std::format("blk.{}.{}", i, s); }; Block b; b.first = mixer(n("hc_attn"), true); b.second = mixer(n("hc_ffn"), true);
        if (g.has(n("ssm_a"))) { Memory m; m.in = load({n("attn_qkv.weight"), n("attn_gate.weight")}); m.gates = load({n("ssm_alpha.weight"), n("ssm_beta.weight")}); m.out = load({n("ssm_out.weight")}); m.conv = vec(n("ssm_conv1d.weight")); m.a = vec(n("ssm_a")); m.dt = vec(n("ssm_dt.bias")); m.gain = vec(n("ssm_norm.weight")); m.state = each(STATE * (PLACES + SNAPS)); m.past = each(CHANNELS * 32 * (1 + SNAPS)); b.memory = m; }
        else { Attention a; a.in = load({n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")}); a.index = load({n("indexer.q_proj.weight"), n("indexer.k_proj.weight")}); a.out = load({n("attn_output.weight")}); a.qn = vec(n("attn_q_norm.weight")); a.kn = vec(n("attn_k_norm.weight")); a.iqn = vec(n("indexer.q_norm.weight")); a.ikn = vec(n("indexer.k_norm.weight")); a.keys = each(ctx_ * 1024); a.values = each(ctx_ * 1024); a.raw = each(ctx_ * 512); a.groups = each(ctx_ * 128); b.attention = a; }
        b.route = load({n("ffn_gate_inp.weight")}); b.shared = load({n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")}); b.sharedDown = load({n("ffn_down_shexp.weight")}); b.sharedGate = vec(n("ffn_gate_inp_shexp.weight")); b.gate = one(n("ffn_gate_exps.weight")); b.up = one(n("ffn_up_exps.weight")); b.down = one(n("ffn_down_exps.weight")); ensure(b.gate.fmt == b.up.fmt, "block {}: experts in two formats", i); return b;
    }
    void loadDraft(const std::string& path) {
        const auto f = Gguf::open(path); ensure(f.text("general.architecture") == "qwen4exp-mtp", "{}: a draft layer of Qwen3.8 expected (qwen4exp-mtp)", path); const auto n = [](const char* s) { return std::format("mtp.layers.0.{}", s); };
        const auto norm = [&](const std::string& n) { auto v = f.all(n + ".weight"); for (float& x : v) x += 1; const auto b = gpu.alloc(v.size() * 4, Kind::Vram); b.write(0, bytesOf(v)); return b; }; const auto stack = [&](const std::vector<std::string>& names) { Stack s; for (const auto& k : names) { s.parts.push_back(one(f, k + ".weight")); s.cols = s.parts.back().cols; s.rows += s.parts.back().rows; } return s; };
        const auto plain = [&](const std::string& n) { const auto v = f.all(n + ".weight"); const auto b = gpu.alloc(v.size() * 4, Kind::Vram); b.write(0, bytesOf(v)); return b; }; const auto mixer = [&](const std::string& k, bool writes) { Mixer m{norm(k + ".hc_norm"), stack({k + ".input_mix_weight_down"}), stack({k + ".input_mix_weight_up"}), {}}; if (writes) m.inject = plain(k + ".block_inject_weight"); return m; };
        Draft d; auto& b = d.block; b.first = mixer(n("attn_hyper_connection"), true); b.second = mixer(n("mlp_hyper_connection"), true); d.exit = mixer("mtp.hyper_connection_mixer", false); d.word = stack({"mtp.fc_embedding"}); d.hidden = stack({"mtp.fc_hidden"}); d.wordGain = norm("mtp.pre_fc_norm_embedding"); d.hiddenGain = norm("mtp.pre_fc_norm_hidden");
        Attention a; a.in = stack({n("self_attn.q_proj"), n("self_attn.k_proj"), n("self_attn.v_proj")}); a.index = stack({n("self_attn.indexer.index_qk_proj")}); a.out = stack({n("self_attn.o_proj")}); a.qn = norm(n("self_attn.q_norm")); a.kn = norm(n("self_attn.k_norm")); a.iqn = norm(n("self_attn.indexer.q_layernorm")); a.ikn = norm(n("self_attn.indexer.k_layernorm")); a.keys = each(ctx_ * 1024); a.values = each(ctx_ * 1024); a.raw = each(ctx_ * 512); a.groups = each(ctx_ * 128); b.attention = a;
        b.route = stack({n("mlp.gate")}); b.shared = stack({n("mlp.shared_expert.gate_proj"), n("mlp.shared_expert.up_proj")}); b.sharedDown = stack({n("mlp.shared_expert.down_proj")}); b.sharedGate = plain(n("mlp.shared_expert_gate")); b.gate = one(f, n("mlp.experts.gate_up_proj"), 1280, 0); b.up = one(f, n("mlp.experts.gate_up_proj"), 1280, 640); b.down = one(f, n("mlp.experts.down_proj"));
        const auto v = [&](usize n, usize bytes = 4) { return gpu.alloc(ub_ * n * bytes, Kind::Vram); }; d.emb = gpu.alloc(LAG * D * 4, Kind::Host); d.states = each((ub_ + 1) * S * 4); d.start = gpu.alloc(std::max(ub_, FEW * LAG) * S * 4, Kind::Vram); d.saved = each(SNAPS * S * 4); d.e = v(D); d.h = v(S); d.eLow = v(D, 2); d.hLow = v(S, 2); d.eOut = v(D); d.hOut = v(S); d.hid = gpu.alloc(D * 4, Kind::Vram); d.scores = gpu.alloc(plan_.words * 4, Kind::Vram); d.best = gpu.alloc(4096, Kind::Host); draft_ = std::move(d);
    }
    void loadTable(usize i) {
        const auto n = [i](const char* s) { return std::format("blk.{}.ple_{}.weight", i, s); }; const auto list = [&](const char* k) { std::vector<u64> v; for (const auto& x : *g.get(std::format("qwen4exp.ple.{}", k))->a()) v.push_back(x.u().value()); return v; };
        Table t; t.in = load({n("key"), n("value")}); t.kn = vec(n("norm_key")); t.qn = vec(n("norm_query")); t.cn = vec(n("norm_conv")); t.conv = vec(n("conv1d")); t.past = each((ub_ + 16 + SNAPS * BACK) * S * 4); t.rows = &g.t("per_layer_token_embd.weight"); t.sizes = list("head_vocab_sizes"); t.offsets = list("head_offsets"); const auto m = list("layer_multipliers"); ends_ = u(g.num("qwen4exp.ple.eos_token_id"));
        ensure(m.size() == 3 && t.sizes.size() == 16 && t.offsets.size() == 16 && t.rows->cols() == 160 && g.num("qwen4exp.ple.ngram_size") == 3, "table of n-grams"); std::ranges::copy(m, t.mix.begin()); table_ = std::move(t);
    }
    void allocate(double base) {
        const auto v = [&](usize n) { return gpu.alloc(ub_ * n * 4, Kind::Vram); }; const auto h = [&](usize n) { return gpu.alloc(ub_ * n * 4, Kind::Host); }; auto& b = b_; b.emb = h(D); b.grams = h(D); b.st = v(S); b.n = v(S); b.low = gpu.alloc(std::max(ub_, ROWS) * LOW * 8 * 4, Kind::Vram); b.up = v(S); b.x = v(D); b.strength = v(64); b.y = v(16384); b.gates = v(128); b.idx = v(640); b.conv = v(CHANNELS); b.o = v(VALUES); b.on = v(VALUES); b.mixed = gpu.alloc(std::max(ub_, ROWS * 2) * D * 4, Kind::Vram); b.g = gpu.alloc(std::max(ub_, ROWS * 5) * 512 * 4, Kind::Vram); b.ids = v(64); b.share = v(64);
        const usize places = ub_ * 10 + 512 * 15; const auto w = [&](usize n) { return gpu.alloc(n, Kind::Vram); }; b.lowHalf = w(ub_ * LOW * 2); b.gramsLow = w(ub_ * D * 2); b.nLow = w(ub_ * S * 2); b.xLow = w(ub_ * D * 2); b.lists = w((512 + places / 64) * 16); b.sorted = v(10); b.place = v(10); b.ind = w(256); b.wrote = w(std::max(places * D * 2, ub_ * 2 * D * 4)); b.parts = w(ROWS * 24 * 11 * 65 * 16); b.units = w(std::max(ub_ * 6400 * 4, places * 640 * 2)); b.sh = gpu.alloc(std::max(ub_, ROWS * 5) * 1280 * 4, Kind::Vram); b.hidden = v(640); b.fromShared = v(D); b.q = v(VALUES); b.iq = v(512); b.score = v(roundUp(ctx_ / 4, 64)); b.pick = v(MOST); b.count = v(1); b.hid = gpu.alloc(ROWS * D * 4, Kind::Vram); b.last = each((1 + SNAPS) * D * 4); b.logits = gpu.alloc(ROWS * plan_.words * 4, Kind::Host); b.wide = v(S); b.seen = gpu.alloc(24 * MOST * 4, Kind::Host); b.list = gpu.alloc(MOST * 4, Kind::Host);
        for (usize i = 0; i < 32; ++i) speed_[i] = 1.f / std::pow(static_cast<float>(base), static_cast<float>(i) / 32); std::vector<float> turn(ctx_ * 64); parallelFor(ctx_, [&](usize p) { angles(&turn[p * 64], p, p, p); }); if (!eyes_) { b.turn = gpu.alloc(turn.size() * 4, Kind::Vram); b.turn.write(0, bytesOf(turn)); } else { b.turn = each(turn.size() * 4); for (usize k = 0; k < seats_; ++k) b.turn.write(b.turn.size / seats_ * k, bytesOf(turn)); }
    }
    /// The angles of a position: by its row for one value out of three, by its column for another, by its rank for the rest. The three are the same for a word.
    void angles(float* to, usize rank, usize row, usize col) const { for (usize i = 0; i < 32; ++i) { const float a = static_cast<float>(i % 3 == 0 ? rank : i % 3 == 1 ? row : col) * speed_[i]; to[i] = std::cos(a); to[32 + i] = std::sin(a); } }
    u64 turns() const { return eyes_ ? own(b_.turn) : b_.turn.addr; }
    /// Places the tokens to come from `pos` on, then `more` words. The squares of an image share a rank and differ by row and column; what follows stands after its longest side. Gives the place after the tokens.
    usize lay(std::span<const u32> tokens, usize more) {
        usize p = place_; if (eyes_ && std::ranges::any_of(tokens, isPicture)) turned_ = true; if (!turned_) return p + tokens.size(); // the table already says so
        const auto put = [&](usize i, usize rank, usize row, usize col) { if (pos + i >= ctx_) return; std::array<float, 64> a; angles(a.data(), rank, row, col); b_.turn.write(here(b_.turn) + (pos + i) * 256, bytesOf(std::span<const float>(a))); };
        for (usize i = 0; i < tokens.size(); ++i) { const u32 k = tokens[i]; if (!isPicture(k)) { put(i, p, p, p); ++p; continue; } const auto [rows, cols] = eyes_->album.shape(k); const usize j = k % SQUARES; put(i, p, p + j / cols, p + j % cols); if (j + 1 == rows * cols) p += std::max(rows, cols); }
        for (usize i = 0; i < more; ++i) put(tokens.size() + i, p + i, p + i, p + i); return p;
    }
    void copyWord(u32 k, u8* out) const {
        if (isPicture(k)) { eyes_->put(k, out); return; }
        if (embCache_.find(k, reinterpret_cast<float*>(out))) return;
        const auto v = g.rows(g.t("token_embd.weight"), k, 1); embCache_.put(k, v.data()); std::memcpy(out, v.data(), D * 4);
    }
    /// What enters the model for a token: the vector of a word, or of a square.
    std::vector<float> vectorOf(u32 k) const { std::vector<float> v(D); copyWord(k, reinterpret_cast<u8*>(v.data())); return v; }
    /// The token as the vocabulary knows it.
    u32 known(u32 k) const { return eyes_ ? eyes_->known(k) : k; }
    static constexpr usize PADDED = 249856; /// words of a row of scores, up to the multiple of 4096 that `probe_best` reads
    void probes() {
        const usize n = plan_.writes.size() + 4, m = plan_.blocks + FEW; auto& b = b_; b.points = gpu.alloc(n * S * 4, Kind::Vram); b.pn = gpu.alloc(n * S * 4, Kind::Vram); b.plow = gpu.alloc(std::max(n, FEW * 8) * LOW * 4, Kind::Vram); b.pup = gpu.alloc(n * S * 4, Kind::Vram); b.px = gpu.alloc(n * D * 4, Kind::Vram); b.path = gpu.alloc(n * D * 4, Kind::Host); b.whole = gpu.alloc(n * S * 4, Kind::Host); b.norms = gpu.alloc(plan_.blocks * ub_ * 20, Kind::Host);
        b.rows = gpu.alloc(m * D * 4, Kind::Vram); b.scores = gpu.alloc(m * PADDED * 4, Kind::Vram); for (usize i = 0; i < m; ++i) { const std::vector<float> none(PADDED - plan_.words, -1e30f); b.scores.write((i * PADDED + plan_.words) * 4, bytesOf(none)); } b.best = gpu.alloc(m * Frame::LENS * 8, Kind::Host); b.routes = gpu.alloc(plan_.blocks * ub_ * 128, Kind::Host); b.watchedUnits = gpu.alloc(640 * 4, Kind::Host); b.gdp = gpu.alloc(Probe::SMALL * 48 * 128 * 4, Kind::Host); b.kept = gpu.alloc(Probe::SMALL * KEEP * 4, Kind::Host); b.lat = gpu.alloc(ub_ * D * 4, Kind::Host);
    }

    // --- commands --------------------------------------------------------------------------------------------------------
    VkPipeline pipe(const std::string& n, std::initializer_list<u32> spec, u32 lanes = 64) { auto& p = pipes_[{n, spec}]; if (!p) p = gpu.pipe(haloSpirv(n), spec, lanes); return p; }
    Cmd cmd(const char* n, Pc&& pc, usize x, usize y = 1) { return {pipe(n, {}), std::move(pc), u(x), u(y)}; }
    Cmd copy(u64 a, u64 b, usize n) { return cmd("copy", Pc().p(a).p(b), ceilDiv(n, 64)); }
    Cmd half(u64 a, u64 b, usize n, usize t) { return cmd("tohalf", Pc().p(a).p(b).u(u(t * n / 4)), ceilDiv(t * n / 4, 512)); }
    static constexpr const char* MAT[] = {"", "mat1", "mat2", "mat3", "mat4", "mat5", "mat6", "mat7", "mat8"};
    /// y = W x.
    Phase mul(const Stack& s, u64 x, usize xs, u64 y, usize ys, usize t, bool act = false, u32 cut = 1) {
        const usize n = std::min(t, few_); Phase v; for (const auto& m : s.parts) { v.push_back({pipe(MAT[n], {m.fmt, u(m.cols), act, cut, 1}), Pc().p(m.w.addr).p(x).p(y).u(u(m.rows)).u(u(t)).u(u(xs)).u(u(ys)), u(ceilDiv(m.rows, 64)), cut > 1 ? cut : u(ceilDiv(t, n))}); y += m.rows * 4; } return v;
    }
    /// One product for a batch.
    Cmd gemm(const Weights& m, u64 x, u64 y, usize xs, usize ys, usize t, u32 half, u32 cut) {
        const u32 a = u(ceilDiv(t, 128)) * cut, b = u(ceilDiv(m.rows, 128)); const bool turn = m.cols > 2 * D; return {pipe("qwen_gemm", {m.fmt, u(m.cols), half, cut, turn}, 32), Pc().p(m.w.addr).p(x).p(y).u(u(m.rows)).u(u(t)).u(u(xs)).u(u(ys)), turn ? b : a, turn ? a : b};
    }
    /// The same, for the many tokens of a batch.
    Phase prod(const Stack& s, u64 x, u64 low, usize xs, u64 y, usize ys, usize t) {
        if (!low) return mul(s, x, xs, y, ys, t); Phase v; for (const auto& m : s.parts) { v.push_back(gemm(m, low, y, xs, ys, t, 0, 1)); y += m.rows * 4; } return v;
    }
    void phase(std::string_view label, Phase&& p) { for (auto& c : beside_) p.push_back(std::move(c)); beside_.clear(); ph_.push_back(std::move(p)); labels_.push_back(label); }
    void submit() { if (!beside_.empty()) phase("probes", {}); const auto us = gpu.run(ph_, prof_ != nullptr, ready_); if (prof_) for (usize i = 0; i < us.size(); ++i) (*prof_)[labels_[i]] += us[i]; ph_.clear(); labels_.clear(); }
    static u64 low(const Buf& b, bool wide) { return wide ? b.addr : 0; }
    /// Writes what is pending into the streams; with a mixer, normalises them for it.
    Phase streams(const Pending& w, const Mixer* m, usize t, u64 low = 0, usize from = 0) { return {{pipe("streams", {u(D), w.cut}), Pc().p(st_ + from * S * 4).p(w.y + from * ((w.how & 2) ? S : D) * 4).p(w.strength + from * STRENGTH).p(m ? m->gain.addr : 0).p(b_.n.addr).p(low).u(w.how | (m ? 4 : 0) | (low ? 8 : 0)), 1, u(4 * t)}}; }
    /// Normalised streams `n` -> what a part reads.
    void gather(const Mixer& m, u64 n, u64 x, u64 strength, usize t, u64 low = 0, u64 up = 0, u64 nLow = 0, u64 xLow = 0, bool skipX = false) {
        if (!low) low = b_.low.addr; if (!up) up = b_.up.addr; const u32 k = u(std::min(t, few_)), cut = 8; const auto &a = m.down.parts[0], &b = m.up.parts[0];
        if (t == 1) { phase("streams", {{pipe("mat1", {a.fmt, u(S), 0, cut, 1}), Pc().p(a.w.addr).p(n).p(low).u(LOW).u(1).u(u(S)).u(LOW), LOW / 64, cut}}); phase("streams", {{pipe("mat1", {b.fmt, LOW, 0, 1, cut}), Pc().p(b.w.addr).p(low).p(up).u(u(S)).u(1).u(LOW).u(u(S)), S / 64, 1}}); }
        else if (t <= few_) { phase("streams", {{pipe(MAT[k], {a.fmt, u(S), 0, cut, 1}), Pc().p(a.w.addr).p(n).p(low).u(LOW).u(k).u(u(S)).u(LOW), LOW / 64, cut}}); phase("streams", {{pipe(MAT[k], {b.fmt, LOW, 0, 1, cut}), Pc().p(b.w.addr).p(low).p(up).u(u(S)).u(k).u(LOW * cut).u(u(S)), S / 64, 1}}); }
        else if (!nLow) { phase("streams", mul(m.down, n, S, low, LOW, t, true)); phase("streams", mul(m.up, low, LOW, up, S, t)); }
        else {
            phase("streams", {gemm(a, nLow, low, S, LOW, t, 0, cut)});
            phase("streams", {cmd("qwen_join", Pc().p(low).p(b_.lowHalf.addr).u(u(t * LOW / 4)).u(cut).u(u(roundUp(t, 16) * LOW / 4)), ceilDiv(t * LOW / 4, 64))});
            phase("streams", {gemm(b, b_.lowHalf.addr, up, LOW, S, t, 1, 1)}); n = nLow;
        }
        phase("streams", {cmd("read", Pc().p(n).p(up).p(m.inject.addr).p(x).p(strength).p(xLow).u((m.inject.buf ? 1 : 0) | (xLow ? 2 : 0) | (skipX ? 4 : 0)), D / 256, t)});
    }
    /// Writes what is pending into the streams, then what a part reads of them.
    void read(const Mixer& m, const Pending& w, usize& points, usize t, bool needX = true) {
        const bool wide = t > few_; const usize part = wide ? 512 : t;
        for (usize from = 0, n; from < t; from += n) { n = t - from > part + 128 ? part : t - from; phase("streams", streams(w, &m, n, low(b_.nLow, wide), from)); gather(m, b_.n.addr, b_.x.addr + from * D * 4, b_.strength.addr + from * STRENGTH, n, 0, 0, low(b_.nLow, wide), wide ? b_.xLow.addr + from * D * 2 : 0, wide && !needX); }
        if (w.how) capture(points, t);
    }
    static constexpr usize STRENGTH = D / 256 * 16; /// bytes of strengths of a token
    /// The product of a small step.
    u32 cuts(usize t, u32 n) const { return t <= few_ ? n : 1; }
    void remember(const Memory& m, usize t, int block) {
        const bool wide = t > FEW; const auto P = [](u64 a) { return Pc().p(a); }; phase("memory", join(prod(m.in, b_.x.addr, low(b_.xLow, wide), D, b_.y.addr, 16384, t), prod(m.gates, b_.x.addr, low(b_.xLow, wide), D, b_.gates.addr, 128, t)));
        phase("memory", {cmd("memory_in", P(b_.y.addr).p(m.conv.addr).p(own(m.past)).p(b_.conv.addr).u(u(t)).u(u(pos)).u(16384), 80, ceilDiv(t, 32))});
        phase("memory", {{wide ? pipe("memory", {}, 32) : pipe("memory_few", {}), P(b_.conv.addr).p(b_.gates.addr).p(m.a.addr).p(m.dt.addr).p(own(m.state)).p(b_.o.addr).u(u(t)).u(128).u(u(slot_)), wide ? 192u : 1536u, 1}, cmd("memory_past", P(b_.y.addr).p(own(m.past)).u(u(t)).u(u(pos)).u(16384), 160, std::min(t, FEW))});
        if (block >= 0 && block == levels_.gdp) { const usize rows = t <= Probe::SMALL ? t : 1, from = (!wide && t > Probe::SMALL) ? (slot_ + t - 1) % PLACES : slot_; phase("probes", {{pipe("probe_state", {48, 128, u(PLACES)}), P(own(m.state)).p(b_.gdp.addr).u(u(from)), 48, u(rows)}}); }
        phase("memory", {cmd("memory_out", P(b_.o.addr).p(b_.y.addr + CHANNELS * 4).p(m.gain.addr).p(b_.on.addr).u(16384).u(wide), 48, t)}); phase("memory", wide ? prod(m.out, b_.on.addr, b_.on.addr, VALUES, b_.mixed.addr, D, t) : mul(m.out, b_.on.addr, VALUES, b_.mixed.addr, D, t, false, cuts(t, 2)));
    }
    void attend(const Attention& a, usize at, usize t, int block, bool keys = false, bool lastOnly = false) {
        const auto P = [](u64 a) { return Pc().p(a); }; const usize done = at / 4, whole = (at + t) / 4; const bool wide = t > FEW, pick = whole > KEEP / 4, seen = !lastOnly && block >= 0 && levels_.threads == block, together = !lastOnly && wide && !seen;
        phase("attention", join(prod(a.in, b_.x.addr, low(b_.xLow, wide), D, b_.y.addr, 13312, t), prod(a.index, b_.x.addr, low(b_.xLow, wide), D, b_.idx.addr, 640, t)));
        phase("attention", {cmd("attention_in", P(b_.y.addr).p(a.qn.addr).p(a.kn.addr).p(turns()).p(b_.q.addr).p(own(a.keys)).p(own(a.values)).u(u(at)).u(13312).u(u(ctx_)), 28, t), cmd("index_in", P(b_.idx.addr).p(a.iqn.addr).p(turns()).p(b_.iq.addr).p(own(a.raw)).u(u(at)).u(640), 5, t)});
        if (whole > done) phase("indexer", {cmd("index_key", P(own(a.raw)).p(a.ikn.addr).p(turns()).p(own(a.groups)).u(u(done)), whole - done)}); if (keys) return;
        const usize off = lastOnly ? t - 1 : 0, tn = lastOnly ? 1 : t, posAt = at + off;
        if (pick) { const u32 cap = u(roundUp(ctx_ / 4, 64)); phase("indexer", {cmd("index_score", P(b_.iq.addr + off * 512 * 4).p(own(a.groups)).p(b_.score.addr).u(u(posAt)).u(cap), ceilDiv(whole, 64), tn)}); phase("indexer", {cmd("index_best", P(b_.score.addr).p(b_.score.addr).p(b_.pick.addr).p(b_.count.addr).u(u(posAt)).u(cap), tn)}); }
        if (together) phase("attention", {{pipe("attention_batch", {}, 32), P(b_.q.addr).p(b_.y.addr).p(own(a.keys)).p(own(a.values)).p(b_.pick.addr).p(b_.count.addr).p(b_.on.addr).u(u(at)).u(u(t)).u(13312).u(u(ctx_)).u(pick), u(t), 2}});
        else if (seen) phase("attention", {cmd("attention", P(b_.q.addr).p(b_.y.addr).p(own(a.keys)).p(own(a.values)).p(b_.pick.addr).p(b_.count.addr).p(b_.on.addr).p(b_.seen.addr).u(u(at)).u(13312).u(u(ctx_)).u(pick).u(u(watched_)), 24, t)});
        else { const u32 many = tn == 1 ? 192 : 576; const usize parts = ceilDiv(pick ? KEEP + 4 : posAt + tn, many); phase("attention", {{pipe("attention_part", {many}), P(b_.q.addr + off * VALUES * 4).p(own(a.keys)).p(own(a.values)).p(b_.pick.addr).p(b_.count.addr).p(b_.parts.addr).u(u(posAt)).u(u(ctx_)).u(pick).u(u(parts)), 24, u(tn * parts)}}); phase("attention", {cmd("attention_join", P(b_.y.addr + off * 13312 * 4).p(b_.parts.addr).p(b_.on.addr).u(13312).u(u(parts)), 24, tn)}); }
        phase("attention", together ? prod(a.out, b_.on.addr, b_.on.addr, VALUES, b_.mixed.addr, D, t) : mul(a.out, b_.on.addr, VALUES, b_.mixed.addr, D, tn, false, cuts(tn, 2)));
        if (seen) { picked_ = pick; if (pick) phase("probes", {copy(b_.pick.addr + watched_ * MOST * 4, b_.list.addr, MOST)}); }
        if (block >= 0 && block == levels_.indexer) { indexed_ = pick; if (pick) { const usize rows = t <= Probe::SMALL ? t : 1, from = t - rows; Phase cp; for (usize r = 0; r < rows; ++r) cp.push_back(copy(b_.pick.addr + (from + r) * MOST * 4, b_.kept.addr + r * KEEP * 4, KEEP)); phase("probes", std::move(cp)); } }
    }
    /// The groups of codes that a format names, once per format.
    u64 groups(u32 fmt) {
        if (fmt != 18 && fmt != 21 && fmt != 22) return 0; auto& b = groups_[fmt]; if (!b.buf) { const auto v = groupsOf(fmt == 22 ? Ty::Iq2S : fmt == 21 ? Ty::Iq3S : Ty::Iq3Xxs); b = gpu.alloc(v.size() * 4, Kind::Vram); b.write(0, bytesOf(v)); } return b.addr;
    }
    /// The write of the experts, as the streams will read it.
    void work(const Block& l, usize t, int block) {
        const auto P = [](u64 a) { return Pc().p(a); }; const bool wide = t > few_, sorted = wide && held(l.gate) && held(l.down); const usize i = static_cast<usize>(std::max(block, 0));
        const u32 cut = cuts(t, 5); phase("experts", wide ? join(prod(l.route, b_.x.addr, b_.xLow.addr, D, b_.g.addr, 512, t), prod(l.shared, b_.x.addr, b_.xLow.addr, D, b_.sh.addr, 1280, t)) : join(mul(l.route, b_.x.addr, D, b_.g.addr, 512, t, false, cut), mul(l.shared, b_.x.addr, D, b_.sh.addr, 1280, t, false, cut))); phase("experts", {{pipe("qwen_route", {cut}), P(b_.g.addr).p(b_.ids.addr).p(b_.share.addr), u(t), 1}, {pipe("glu", {cut}), P(b_.sh.addr).p(b_.hidden.addr).u(640).u(wide), 10, u(t)}});
        Phase next = prod(l.sharedDown, b_.hidden.addr, low(b_.hidden, wide), 640, b_.fromShared.addr, D, t);
        if (sorted) next.push_back({pipe("qwen_lists", {10, 10}), P(b_.ids.addr).p(b_.lists.addr).p(b_.sorted.addr).p(b_.place.addr).p(b_.ind.addr).u(u(t * 10)), 1, 1}); else next.push_back({pipe("expert_up", {l.gate.fmt, D}), P(l.gate.w.addr).p(l.up.w.addr).p(b_.x.addr).p(b_.units.addr).p(b_.ids.addr).u(640).u(0).p(groups(l.gate.fmt)), 10, u(t * 10)});
        if (block >= 0 && levels_.routes) { next.push_back(copy(b_.ids.addr, b_.routes.addr + i * ub_ * 128, t * 10)); next.push_back(copy(b_.share.addr, b_.routes.addr + i * ub_ * 128 + ub_ * 64, t * 10)); } if (block >= 0 && levels_.units == block) { lowUnits_ = wide; next.push_back(copy(b_.hidden.addr + watched_ * 640 * (wide ? 2 : 4), b_.watchedUnits.addr, wide ? 320 : 640)); } phase("experts", std::move(next));
        if (sorted) {
            const auto pass = [&](const char* n, const Weights& a, const Weights& b, u64 x, u64 y, usize rows, u64 off) { Cmd c{pipe(n, {a.fmt, u(a.cols)}, 32), P(a.w.addr).p(b.w.addr).p(x).p(y).p(b_.lists.addr).p(b_.sorted.addr).u(u(rows)).u(0).p(groups(a.fmt))}; c.indirect = b_.ind.buf; c.offset = off; phase("experts", {std::move(c)}); };
            pass("experts_up", l.gate, l.up, b_.xLow.addr, b_.units.addr, 640, 0); pass("experts_down", l.down, l.down, b_.units.addr, b_.wrote.addr, D, 12);
            phase("experts", {cmd("experts_mix", P(b_.x.addr).p(l.sharedGate.addr).p(b_.fromShared.addr).p(b_.wrote.addr).p(b_.share.addr).p(b_.place.addr).p(b_.mixed.addr), t)});
        } else {
            phase("experts", {{pipe("expert_down", {l.down.fmt, 640}), P(l.down.w.addr).p(b_.units.addr).p(b_.wrote.addr).p(b_.ids.addr).p(b_.share.addr).u(D), 40, u(t * 2)}});
            phase("experts", {cmd("experts_sum", P(b_.x.addr).p(l.sharedGate.addr).p(b_.fromShared.addr).p(b_.wrote.addr).p(b_.mixed.addr), t)});
        }
    }

    void together(std::span<const usize> seats, std::span<const std::vector<u32>> all, usize rows) {
        struct Wider { usize& few; ~Wider() { few = FEW; } } wider{few_}; few_ = ROWS; const auto P = [](u64 a) { return Pc().p(a); }; const usize T = rows, table = ub_ + 16; const u32 cut2 = cuts(T, 2); Phase v; lines_.clear(); usize from = 0;
        for (usize j = 0; j < seats.size(); ++j) {
            loadSeat(seats[j]); auto& c = kept_[seat_]; Line l{seat_, from, pos, slot_, place_, all[j]}; const usize n = l.words.size(); from += n; lay(l.words, 0); c.turned = turned_;
            if (draft_) { const u64 states = own(draft_->states); if (c.fed >= pos && pos > base_) { v.push_back(copy(state(pos), states, S)); c.base = pos; } ensure(pos - c.base + n <= ub_ && c.recent.size() >= pos - base_, "draft state buffer full"); c.recent.erase(c.recent.begin(), c.recent.begin() + static_cast<std::ptrdiff_t>(c.base - base_)); c.recent.resize(pos - c.base); c.recent.insert(c.recent.end(), l.words.begin(), l.words.end()); }
            lines_.push_back(std::move(l));
        }
        ensure(from == T && T <= ROWS, "{} tokens in a shared step", T); if (!v.empty()) phase("copy", std::exchange(v, {})); st_ = b_.st.addr; Phase x; const auto each = [&](auto&& f) { for (const auto& l : lines_) f(l, l.words.size(), u(l.pos)); };
        phase("streams", {cmd("start", P(b_.emb.addr).p(st_), T)}); Pending w; usize points = 0;
        for (usize i = 0; i < blocks_.size(); ++i) {
            const auto& b = blocks_[i];
            if (table_ && i == at_) {
                phase("table", join(streams(w, nullptr, T), mul(table_->in, b_.grams.addr, D, b_.y.addr, 5 * D, T)));
                each([&](const Line& l, usize n, u32 at) { v.push_back(cmd("table", P(b_.y.addr + l.from * 5 * D * 4).p(st_ + l.from * S * 4).p(table_->kn.addr).p(table_->qn.addr).p(table_->cn.addr).p(b_.wide.addr + l.from * S * 4).p(ownOf(table_->past, l.seat)).u(at).u(u(table)), n)); }); phase("table", std::exchange(v, {}));
                each([&](const Line& l, usize n, u32 at) { v.push_back(cmd("table_conv", P(table_->conv.addr).p(ownOf(table_->past, l.seat)).p(b_.wide.addr + l.from * S * 4).u(at).u(u(table)).u(u(S)), S / 256, n)); }); phase("table", std::exchange(v, {})); w = {2, b_.wide.addr, 0};
            }
            read(b.first, w, points, T);
            if (b.memory) {
                const auto& m = *b.memory; phase("memory", join(mul(m.in, b_.x.addr, D, b_.y.addr, 16384, T), mul(m.gates, b_.x.addr, D, b_.gates.addr, 128, T)));
                each([&](const Line& l, usize n, u32 at) {
                    const u64 past = ownOf(m.past, l.seat), y = b_.y.addr + l.from * 16384 * 4, conv = b_.conv.addr + l.from * CHANNELS * 4; v.push_back(cmd("memory_in", P(y).p(m.conv.addr).p(past).p(conv).u(u(n)).u(at).u(16384), 80, 1));
                    x.push_back(cmd("memory_few", P(conv).p(b_.gates.addr + l.from * 128 * 4).p(m.a.addr).p(m.dt.addr).p(ownOf(m.state, l.seat)).p(b_.o.addr + l.from * VALUES * 4).u(u(n)).u(128).u(u(l.slot)), 1536)); x.push_back(cmd("memory_past", P(y).p(past).u(u(n)).u(at).u(16384), 160, n));
                });
                phase("memory", std::exchange(v, {})); phase("memory", std::exchange(x, {})); phase("memory", {cmd("memory_out", P(b_.o.addr).p(b_.y.addr + CHANNELS * 4).p(m.gain.addr).p(b_.on.addr).u(16384).u(0), 48, T)}); phase("memory", mul(m.out, b_.on.addr, VALUES, b_.mixed.addr, D, T, false, cut2));
            } else attendAll(*b.attention, cut2);
            w = {1, b_.mixed.addr, b_.strength.addr, cut2}; read(b.second, w, points, T); work(b, T, -1); w.cut = 1;
            if (i == steerBlock_) { phase("streams", streams(w, nullptr, T)); phase("streams", {{pipe("steer", {u(S / 4)}), P(st_).p(steer_.addr).f(std::span(&steerStrength_, 1)), u(T), 1}}); w = {}; }
        }
        phase("streams", streams(w, &exit_, T)); gather(exit_, b_.n.addr, b_.hid.addr, 0, T); Phase end = mul(head_, b_.hid.addr, D, b_.logits.addr, plan_.words, T);
        if (draft_) each([&](const Line& l, usize n, u32) { end.push_back(copy(st_ + l.from * S * 4, ownOf(draft_->states, l.seat) + (l.pos - kept_[l.seat].base + 1) * S * 4, n * S)); }); phase("head", std::move(end));
        ready_ = [&] { fetched(); for (usize j = 0; j < lines_.size(); ++j) for (usize i = 0; i < lines_[j].words.size(); ++i) { const float* f = &aside_[(j * FEW + i) * 2 * D]; const usize to = (lines_[j].from + i) * D * 4; std::memcpy(b_.emb.map + to, f, D * 4); std::memcpy(b_.grams.map + to, f + D, D * 4); } };
        submit(); ready_ = {}; prof_ = nullptr;
    }
    void attendAll(const Attention& a, u32 cut) {
        const auto P = [](u64 a) { return Pc().p(a); }; const u32 cap = u(roundUp(ctx_ / 4, 64)); const usize T = lines_.back().from + lines_.back().words.size(); Phase in, keys, score, best, part, sum;
        phase("attention", join(mul(a.in, b_.x.addr, D, b_.y.addr, 13312, T), mul(a.index, b_.x.addr, D, b_.idx.addr, 640, T)));
        for (const auto& l : lines_) {
            const usize n = l.words.size(), done = l.pos / 4, whole = (l.pos + n) / 4; const bool pick = whole > KEEP / 4; const u32 at = u(l.pos), many = n == 1 ? 192 : 576, parts = u(ceilDiv(pick ? KEEP + 4 : l.pos + n, many));
            const u64 turn = turnsOf(l.seat), kc = ownOf(a.keys, l.seat), vc = ownOf(a.values, l.seat), raw = ownOf(a.raw, l.seat), groups = ownOf(a.groups, l.seat), y = b_.y.addr + l.from * 13312 * 4, q = b_.q.addr + l.from * VALUES * 4, iq = b_.iq.addr + l.from * 512 * 4, scores = b_.score.addr + l.from * cap * 4, picked = b_.pick.addr + l.from * MOST * 4, count = b_.count.addr + l.from * 4, some = b_.parts.addr + l.from * 24 * 11 * 65 * 16;
            in.push_back(cmd("attention_in", P(y).p(a.qn.addr).p(a.kn.addr).p(turn).p(q).p(kc).p(vc).u(at).u(13312).u(u(ctx_)), 28, n)); in.push_back(cmd("index_in", P(b_.idx.addr + l.from * 640 * 4).p(a.iqn.addr).p(turn).p(iq).p(raw).u(at).u(640), 5, n));
            if (whole > done) keys.push_back(cmd("index_key", P(raw).p(a.ikn.addr).p(turn).p(groups).u(u(done)), whole - done));
            if (pick) { score.push_back(cmd("index_score", P(iq).p(groups).p(scores).u(at).u(cap), ceilDiv(whole, 64), n)); best.push_back(cmd("index_best", P(scores).p(scores).p(picked).p(count).u(at).u(cap), n)); }
            part.push_back({pipe("attention_part", {many}), P(q).p(kc).p(vc).p(picked).p(count).p(some).u(at).u(u(ctx_)).u(pick).u(parts), 24, u(n) * parts}); sum.push_back(cmd("attention_join", P(y).p(some).p(b_.on.addr + l.from * VALUES * 4).u(13312).u(parts), 24, n));
        }
        phase("attention", std::move(in)); if (!keys.empty()) phase("indexer", std::move(keys)); if (!score.empty()) { phase("indexer", std::move(score)); phase("indexer", std::move(best)); }
        phase("attention", std::move(part)); phase("attention", std::move(sum)); phase("attention", mul(a.out, b_.on.addr, VALUES, b_.mixed.addr, D, T, false, cut));
    }

    /// One step of each size.
    void warm() { const std::vector<u32> k(32, 0); for (const usize t : {1u, 2u, 3u, 4u, 5u, 32u}) step(std::span(k).first(t), std::min(t, FEW)); if (draft_) { const auto x = std::exchange(sureness, 0.f); for (const usize n : {1u, 2u, 3u, 4u}) { spec(0, n); accept(std::span(k).first(n), n); } sureness = x; } reset(); if (seats_ > 1) { const std::array<usize, 2> two{0, 1}; const auto x = std::exchange(sharedSureness, 0.f); for (const usize n : draft_ ? std::vector<usize>{0, 1, 2, 3} : std::vector<usize>{0}) { const std::array<usize, 2> most{n, std::max<usize>(n, 1) - 1}, none{}; specSeats(two, std::span(k).first(2), most); acceptSeats(none); specSeats(two, std::span(k).first(2), std::array<usize, 2>{n, n}); acceptSeats(none); } sharedSureness = x; for (const usize j : {1u, 0u}) { seat(j); reset(); } } }

    // --- drafts ----------------------------------------------------------------------------------------------------------
    /// The state before position `p`: that of the last step, and the one before it.
    u64 state(usize p) const { return own(draft_->states) + (p - base_) * S * 4; }
    /// The draft layer reads `n` words from position `at`, each with the state before it. Only its keys, or up to the scores of the word after the last one.
    void feed(usize at, usize n, u64 emb, u64 states, bool keys, usize place = 0) {
        auto& d = *draft_; const bool wide = n > FEW, last = !keys && n > 1; const auto P = [](u64 a) { return Pc().p(a); }; usize none = 0; const usize seen = std::exchange(watched_, ~usize{0}); const u64 start = d.start.addr + place * LAG * S * 4; st_ = start;
        phase("draft", {cmd("draft_in", P(emb).p(states).p(d.wordGain.addr).p(d.hiddenGain.addr).p(d.e.addr).p(d.h.addr).p(d.eLow.addr).p(d.hLow.addr).u(wide), n)}); phase("draft", join(prod(d.word, d.e.addr, low(d.eLow, wide), D, d.eOut.addr, D, n), prod(d.hidden, d.h.addr, low(d.hLow, wide), D, d.hOut.addr, D, 4 * n))); phase("draft", {cmd("draft_start", P(d.eOut.addr).p(d.hOut.addr).p(st_), n)});
        read(d.block.first, {}, none, n, false); attend(*d.block.attention, at, n, -1, keys, last);
        if (!keys) {
            const usize off = last ? n - 1 : 0, tn = last ? 1 : n; st_ = start + off * S * 4;
            Pending w{1, b_.mixed.addr, b_.strength.addr + off * STRENGTH, cuts(tn, 2)}; read(d.block.second, w, none, tn); work(d.block, tn, -1); w = {1, b_.mixed.addr, b_.strength.addr, 1}; phase("streams", streams(w, &d.exit, tn)); gather(d.exit, b_.n.addr + (tn - 1) * S * 4, d.hid.addr, 0, 1); const auto& h = head_.parts[0]; const usize tile = h.w.size / roundUp(ceilDiv(h.rows, 64), 2); const auto part = [&](usize from, usize to) { return Cmd{pipe("mat1", {h.fmt, D, 0, 1, 1}), P(h.w.addr + from / 64 * tile).p(d.hid.addr).p(d.scores.addr + from * 4).u(u(to - from)).u(1).u(D).u(0), u(ceilDiv(to - from, 64)), 1}; };
            phase("draft", {part(0, COMMON), part(rare(), plan_.words)}); phase("draft", {cmd("draft_best", P(d.scores.addr).p(d.best.addr).u(u(plan_.words)).u(0), COMMON / 4096), cmd("draft_best", P(d.scores.addr).p(d.best.addr + COMMON / 4096 * 16).u(u(plan_.words)).u(u(rare() / 4096)), 1)});
        }
        submit(); fed_ = at + n; watched_ = seen;
    }
    /// The words a draft can be: the first ones of the vocabulary, the most common, and the last 4096 at most, where the marks are.
    static constexpr usize COMMON = 24 * 4096;
    usize rare() const { return (plan_.words - 1) / 4096 * 4096; }
    /// The words read since the draft layer last read.
    void catchUp() { auto& d = *draft_; const usize n = pos - fed_; for (usize i = 0; i < n; ++i) { ensure((i + 1) * D * 4 <= d.emb.size, "write outside the buffer"); copyWord(recent_[fed_ - base_ + i], d.emb.map + i * D * 4); } feed(fed_, n, d.emb.addr, state(fed_), true); }
    std::pair<u32, float> likeliest() const {
        struct Best { float score; u32 word; float sum; u32 none; }; const auto* v = reinterpret_cast<const Best*>(draft_->best.map); const usize n = COMMON / 4096 + 1; const auto& b = *std::max_element(v, v + n, [](const Best& x, const Best& y) { return x.score < y.score; }); float all = 0; for (usize i = 0; i < n; ++i) all += v[i].sum * std::exp(v[i].score - b.score); return {b.word, 1 / all};
    }
    /// What the processor reads in the file for some tokens: their words, and three n-gram positions each, 16 rows of the table: the end of a text forgets what came before it.
    void fetch(std::span<const u32> tokens, std::array<u32, 2> before, Buf& words, Buf& grams) const {
        const auto take = [&](const Tensor& t, std::span<const u64> rows, Buf& to) {
            const usize n = t.cols(); g.scattered(t, rows, [&](usize i, const u8* p) { decode(t.ty, p, n, reinterpret_cast<float*>(to.map) + i * n); });
        };
        std::vector<u64> plain(tokens.size()); std::ranges::transform(tokens, plain.begin(), [&](u32 k) { return known(k); });
        if (tokens.size() == 1 && !isPicture(tokens[0])) {
            auto* dst = reinterpret_cast<float*>(words.map);
            if (!embCache_.find(tokens[0], dst)) { take(g.t("token_embd.weight"), plain, words); embCache_.put(tokens[0], dst); }
        } else {
            take(g.t("token_embd.weight"), plain, words);
            for (usize i = 0; i < tokens.size(); ++i) {
                if (isPicture(tokens[i])) eyes_->put(tokens[i], words.map + i * D * 4);
                else if (tokens.size() <= FEW) embCache_.put(tokens[i], reinterpret_cast<const float*>(words.map) + i * D);
            }
        }
        if (!table_) return;
        const auto& t = *table_; std::vector<u64> rows; rows.reserve(tokens.size() * 16); for (const u32 k : tokens) { placesOf(k, before, rows); before = {k, before[0]}; }
        take(*t.rows, rows, grams);
    }
    void placesOf(u32 token, std::array<u32, 2> before, std::vector<u64>& rows) const {
        const auto& t = *table_; const u64 k = known(token), a = known(before[0]), b = a == ends_ ? ends_ : known(before[1]), x = k * t.mix[0] ^ a * t.mix[1], y = x ^ b * t.mix[2]; for (usize h = 0; h < 16; ++h) rows.push_back((h < 8 ? x : y) % t.sizes[h] + t.offsets[h]);
    }
    void fetch(std::span<const Early::Job> jobs) const {
        std::vector<u64> rows; std::vector<usize> missing; for (usize i = 0; i < jobs.size(); ++i) { const auto& j = jobs[i]; if (isPicture(j.k)) eyes_->put(j.k, j.word); else if (!embCache_.find(j.k, reinterpret_cast<float*>(j.word))) { missing.push_back(i); rows.push_back(j.k); } }
        if (!missing.empty()) { const auto& t = g.t("token_embd.weight"); g.scattered(t, rows, [&](usize i, const u8* p) { decode(t.ty, p, D, reinterpret_cast<float*>(jobs[missing[i]].word)); }); for (const usize i : missing) embCache_.put(jobs[i].k, reinterpret_cast<const float*>(jobs[i].word)); }
        if (!table_) return; rows.clear(); rows.reserve(jobs.size() * 16); for (const auto& j : jobs) placesOf(j.k, j.before, rows);
        const auto& t = *table_->rows; const usize n = t.cols(); g.scattered(t, rows, [&](usize i, const u8* p) { decode(t.ty, p, n, reinterpret_cast<float*>(jobs[i / 16].grams) + i % 16 * n); });
    }
    void startEarly() {
        auto& e = early_; if (e.worker.joinable()) return;
        e.worker = std::jthread([this] {
            auto& q = early_;
            for (;;) {
                std::vector<Early::Job> jobs;
                { std::unique_lock l(q.m); q.cv.wait(l, [&] { return q.stop || !q.queue.empty(); }); if (q.stop && q.queue.empty()) return; jobs.assign(q.queue.begin(), q.queue.end()); q.queue.clear(); q.busy = true; }
                std::exception_ptr err;
                try { fetch(jobs); } catch (...) { err = std::current_exception(); }
                { const std::scoped_lock l(q.m); if (err && !q.error) q.error = err; q.busy = false; if (q.queue.empty()) q.done.notify_all(); }
            }
        });
    }
    /// Fetches one more token of the next step.
    void early(u32 k) {
        auto& e = early_; const usize i = e.tokens.size(); const std::array<u32, 2> b{i ? e.tokens[i - 1] : before_[0], i > 1 ? e.tokens[i - 2] : before_[1 - i]}; e.tokens.push_back(k);
        ask({k, b, b_.emb.map + i * D * 4, b_.grams.map + i * D * 4});
    }
    void ask(const Early::Job& j) { auto& e = early_; startEarly(); { const std::scoped_lock l(e.m); e.queue.push_back(j); } e.cv.notify_one(); }
    void fetched() { auto& e = early_; std::unique_lock l(e.m); e.done.wait(l, [&] { return !e.busy && e.queue.empty(); }); if (const auto err = std::exchange(e.error, nullptr)) std::rethrow_exception(err); }
    bool early(std::span<const u32> tokens) {
        auto& e = early_; if (e.tokens.empty()) return false;
        const bool same = std::ranges::equal(e.tokens, tokens); e.tokens.clear(); fetched(); return same;
    }
    /// Fetches the tokens that follow.
    void foresee(std::array<u32, 2> before, usize t) {
        auto& n = next_; if (!n.emb.buf) { n.emb = gpu.alloc(ub_ * D * 4, Kind::Host); n.grams = gpu.alloc(ub_ * D * 4, Kind::Host); } const auto v = std::span(coming_).subspan(read_, std::min(t, coming_.size() - read_)); n.tokens.assign(v.begin(), v.end()); n.before = before;
        n.done = std::async(std::launch::async, [this] { fetch(next_.tokens, next_.before, next_.emb, next_.grams); });
    }
    bool ahead(std::span<const u32> tokens) { auto& n = next_; if (!n.done.valid()) return false; n.done.get(); if (n.before != before_ || !std::ranges::equal(n.tokens, tokens)) return false; std::swap(n.emb, b_.emb); std::swap(n.grams, b_.grams); return true; }

    // --- probes ----------------------------------------------------------------------------------------------------------
    /// The streams of the watched token as they are after a write, until the next one.
    void capture(usize& points, usize t) {
        if (watched_ == ~usize{0}) return; if (const auto& w = plan_.writes[points]; levels_.norms && w.part == Part::Experts) beside_.push_back({pipe("probe_norm", {4, u(D)}), Pc().p(b_.st.addr).p(b_.norms.addr + w.block * ub_ * 20), u(t), 1});
        beside_.push_back(copy(b_.st.addr + watched_ * S * 4, b_.points.addr + points++ * S * 4, S));
    }
    void states(usize points, usize t) {
        const usize extra = t <= FEW ? t - 1 : 0, n = points + extra; if (extra) phase("probes", {copy(b_.st.addr + (watched_ == 0 ? S * 4 : 0), b_.points.addr + points * S * 4, extra * S)}); // the other tokens of a small step, after the last write
        phase("probes", {cmd("streams", Pc().p(b_.points.addr).p(0).p(0).p(exit_.gain.addr).p(b_.pn.addr).p(0).u(4), 1, 4 * n)}); gather(exit_, b_.pn.addr, b_.px.addr, 0, n, b_.plow.addr, b_.pup.addr); Phase v{copy(b_.px.addr, b_.path.addr, points * D)}; usize r = 0; const auto row = [&](usize point) { v.push_back(copy(b_.px.addr + point * D * 4, b_.rows.addr + r++ * D * 4, D)); };
        if (levels_.lens) for (usize i = 0; i < plan_.writes.size(); ++i) if (plan_.writes[i].part == Part::Experts) row(i); if (levels_.choices) { if (watched_ == 0) { row(points - 1); for (usize i = 0; i < extra; ++i) row(points + i); } else { for (usize i = 0; i < extra; ++i) row(points + i); row(points - 1); } } if (levels_.flows >= 0) v.push_back(copy(b_.points.addr, b_.whole.addr, points * S)); phase("probes", std::move(v));
        if (r) { phase("probes", mul(head_, b_.rows.addr, D, b_.scores.addr, PADDED, r)); phase("probes", {cmd("probe_best", Pc().p(b_.scores.addr).p(b_.best.addr).u(u(PADDED)), r)}); }
    }
    void publish(std::span<const u32> tokens, usize points) {
        Frame f; const usize t = tokens.size(), B = plan_.blocks; const auto& v = levels_; f.pos = pos; f.t = f.accepted = t; f.layers = f.blocks = B; f.width = D; f.heads = 24; f.streams = 4; f.speculative = spec_; f.levels = v; f.tokens.assign(tokens.begin(), tokens.end()); std::ranges::transform(f.tokens, f.tokens.begin(), [&](u32 k) { return known(k); }); f.lensToken = watched_; if (v.timings && prof_) for (const auto& [k, us] : *prof_) f.info.add(k, us);
        if (v.path) { const auto x = b_.path.floats(points * D); f.path.resize((2 * B + plan_.count(Part::Table)) * D); for (usize i = 0; i < points; ++i) std::ranges::copy(x.subspan(i * D, D), f.path.begin() + static_cast<std::ptrdiff_t>(plan_.writes[i].row * D)); }
        if (v.latent >= 0 && v.latent < static_cast<int>(B)) { const auto x = b_.lat.floats(t * D); f.latent.assign(x.begin(), x.end()); f.latentFrom = 0; }
        if (v.norms) { f.norms.resize(B * t * 5); for (usize b = 0; b < B; ++b) std::memcpy(&f.norms[b * t * 5], b_.norms.map + b * ub_ * 20, t * 20); } // of every token: the root mean square of each stream, then the length of the whole state
        if (v.flows >= 0 && v.flows < static_cast<int>(B)) { const auto x = b_.whole.floats(points * S); for (usize i = 0; i < points; ++i) if (const auto& w = plan_.writes[i]; w.part == Part::Experts && static_cast<int>(w.block) == v.flows) f.flows.assign(x.begin() + static_cast<std::ptrdiff_t>(i * S), x.begin() + static_cast<std::ptrdiff_t>((i + 1) * S)); }
        const usize pr = t <= Probe::SMALL ? t : 1;
        if (v.gdp >= 0) { const auto x = b_.gdp.floats(pr * 48 * 128); f.gdp.assign(x.begin(), x.end()); }
        if (v.indexer >= 0 && indexed_) { const auto x = b_.kept.uints(pr * KEEP); f.kept.assign(x.begin(), x.end()); }
        const usize rows = v.choices ? (t <= FEW ? t : 1) : 0; const auto* best = reinterpret_cast<const Unit*>(b_.best.map); usize at = 0; if (v.lens) { f.lens.assign(best, best + B * Frame::LENS); at = B * Frame::LENS; } if (rows) { f.choices.assign(best + at, best + at + rows * Frame::LENS); f.choiceFrom = t - rows; }
        if (v.routes) { f.experts.resize(B * t * 10); f.weights.resize(B * t * 10); for (usize i = 0; i < B; ++i) { std::memcpy(&f.experts[i * t * 10], b_.routes.map + i * ub_ * 128, t * 40); std::memcpy(&f.weights[i * t * 10], b_.routes.map + i * ub_ * 128 + ub_ * 64, t * 40); } }
        const auto top = [](std::span<const float> x, usize k, auto&& key) { std::vector<u32> o(x.size()); std::iota(o.begin(), o.end(), 0u); std::ranges::partial_sort(o, o.begin() + static_cast<std::ptrdiff_t>(k), std::greater{}, [&](u32 i) { return key(x[i]); }); o.resize(k); return o; };
        if (v.units >= 0) { std::vector<float> x(640); if (lowUnits_) { std::vector<u16> y(640); std::memcpy(y.data(), b_.watchedUnits.map, 1280); std::ranges::transform(y, x.begin(), [](u16 k) { return halo::half(k); }); } else std::memcpy(x.data(), b_.watchedUnits.map, 2560); for (const u32 i : top(x, Frame::UNITS, [](float a) { return std::fabs(a); })) f.units.push_back({i, x[i]}); }
        if (v.threads >= 0) for (usize h = 0; h < 24; ++h) { const auto x = b_.seen.floats((h + 1) * MOST).subspan(h * MOST); for (const u32 i : top(x, Frame::THREADS, [](float a) { return a; })) f.threads.push_back({picked_ ? b_.list.uints(MOST)[i] : i, x[i], {}}); }
        if (spec_) { held_ = std::move(f); return; }
        const std::scoped_lock l(reading_); f.seq = ++seq_; if (frames_.size() >= 16) { frames_.pop_front(); ++lost_; } frames_.push_back(std::move(f));
    }
};

} // namespace halo
