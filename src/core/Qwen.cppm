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
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
export module halo.qwen;
export import halo.model;
import halo.util;
import halo.gguf;
import halo.quant;
import halo.vk;

extern "C++" std::span<const std::uint32_t> haloSpirv(std::string_view name); // cmake/Shaders.cmake

namespace halo {
constexpr usize D = 2560, S = 4 * D, LOW = 320, MOST = 2112, KEEP = 2048, VALUES = 6144, CHANNELS = 10240, STATE = 48 * 128 * 128 * 4, BACK = 9;
struct Weights { Buf w; usize rows = 0, cols = 0; u32 fmt = 0; };
struct Mixer { Buf gain; Weights down, up; Buf inject; };
struct Memory { Weights in, gates, out; Buf conv, a, dt, gain, state, past; };
struct Attention { Weights in, index, out; Buf qn, kn, iqn, ikn, keys, values, raw, groups; };
struct Block { Mixer first, second; std::optional<Memory> memory; std::optional<Attention> attention; Weights route, shared, sharedDown, gate, up, down; Buf sharedGate; };
struct Table { Weights in; Buf kn, qn, cn, conv, past; std::array<u64, 3> mix{}; std::vector<u64> sizes, offsets; const Tensor* rows = nullptr; };
/// What the last part has computed and not yet written into the streams.
struct Pending { u32 how = 0; u64 y = 0, strength = 0; };
u32 u(usize x) { return static_cast<u32>(x); }
} // namespace halo

export namespace halo {

class Qwen final : public Model {
public:
    struct Options { usize ctx = 8192, batch = 128, layers = ~usize{0}; };

    Qwen(Gguf file, Options o, const std::function<void(usize, usize)>& progress) : g(std::move(file)), ctx_(roundUp(o.ctx, 256)), ub_(roundUp(o.batch, 4)) {
        const auto n = [&](const char* k) { return g.num(std::format("qwen4exp.{}", k)); }; ensure(g.text("general.architecture") == "qwen4exp", "a Qwen3.8 Flash Next file expected (qwen4exp architecture)");
        ensure(n("embedding_length") == D && n("attention.head_count") == 24 && n("attention.head_count_kv") == 2 && n("attention.key_length") == 256 && n("expert_count") == 512 && n("expert_used_count") == 10 && n("expert_feed_forward_length") == 640 && n("ssm.group_count") == 16 && n("ssm.time_step_rank") == 48 && n("ssm.state_size") == 128 && n("ssm.conv_kernel") == 4 && n("hyper_connection.count") == 4 && n("hyper_connection.low_rank") == LOW && n("attention.indexer.top_k") == KEEP && n("attention.indexer.head_count") == 4 && n("attention.indexer.key_length") == 128 && n("rope.dimension_count") == 64, "dimensions other than those of Qwen3.8 Flash Next");
        const usize all = n("block_count"), count = std::min(all, o.layers), table = g.get("qwen4exp.ple.layers")->a()->at(0).u().value(); auto& p = plan_; p = {.architecture = "qwen4exp", .title = g.text("general.name"), .width = D, .words = g.t("output.weight").rows(), .blocks = count, .context = ctx_, .heads = 24, .streams = 4, .experts = 512, .chosen = 10, .probes = "routes,norms,timings,words,choices,units,latent,path,attention"};
        usize need = 0; for (const auto& [k, t] : g.tensors) if (!k.starts_with("per_layer") && !k.starts_with("token_embd")) if (const auto b = blockOf(k); !b || *b < count) need += t.rowBytes() * t.rows(); const usize room = gpu.freeVram(); ensure(need + (usize{2} << 30) < room, "{:.1f} GB of weights, {:.1f} GB free on the GPU: close what else uses it", static_cast<double>(need) / 1e9, static_cast<double>(room) / 1e9);
        head_ = load({"output.weight"}); exit_ = mixer("output_hc", false);
        for (usize i = 0; i < count; ++i) { progress(i, count); if (i == table) { loadTable(i); p.writes.push_back({i, Part::Table, 2 * count}); } blocks_.push_back(loadBlock(i)); p.writes.push_back({i, blocks_[i].attention ? Part::Attention : Part::Memory, 2 * i}); p.writes.push_back({i, Part::Experts, 2 * i + 1}); p.units.push_back(640); }
        progress(count, count); at_ = table; allocate(g.real("qwen4exp.rope.freq_base")); reset();
    }
    const Plan& plan() const override { return plan_; }
    usize context() const override { return ctx_; }
    usize batch() const override { return ub_; }

    void reset() override { pos = 0; before_ = {ends_, ends_}; for (const auto& b : blocks_) if (b.memory) std::memset(b.memory->state.map, 0, STATE); }
    std::span<const float> step(std::span<const u32> tokens, usize nlog, Profile* prof = nullptr) override {
        const usize t = tokens.size(); ensure(t >= 1 && t <= ub_ && nlog <= std::min<usize>(t, 4), "batch of {} tokens", t); ensure(pos + t <= ctx_, "context full ({} tokens)", ctx_); ensure(std::ranges::all_of(tokens, [&](u32 k) { return k < plan_.words; }), "token outside the vocabulary");
        const auto& te = g.t("token_embd.weight"); parallelFor(t, [&](usize i) { b_.emb.write(i * D * 4, bytesOf(g.rows(te, tokens[i], 1))); }); if (table_) lookUp(tokens);
        watched_ = levels_.any() ? t - 1 : ~usize{0}; heavy_ = t > 16; prof_ = prof; if (levels_.timings && !prof) { times_.clear(); prof_ = &times_; } const auto P = [](u64 a) { return Pc().p(a); };
        phase("streams", {cmd("start", P(b_.emb.addr).p(b_.st.addr), t)}); Pending w; usize points = 0;
        for (usize i = 0; i < blocks_.size(); ++i) {
            const auto& l = blocks_[i];
            if (table_ && i == at_) {
                phase("table", {streams(w, nullptr, t), mul(table_->in, b_.grams.addr, D, b_.y.addr, 5 * D, t)}); capture(points);
                phase("table", {cmd("table", P(b_.y.addr).p(b_.st.addr).p(table_->kn.addr).p(table_->qn.addr).p(table_->cn.addr).p(b_.wide.addr).p(table_->past.addr).u(u(pos)).u(u(ub_ + 16)), t)});
                phase("table", {cmd("table_conv", P(table_->conv.addr).p(table_->past.addr).p(b_.wide.addr).u(u(pos)).u(u(ub_ + 16)).u(u(S)), S / 256, t)}); w = {2, b_.wide.addr, 0};
            }
            read(l.first, w, points, t);
            if (l.memory) {
                const auto& m = *l.memory; phase("memory", {mul(m.in, b_.x.addr, D, b_.y.addr, 16384, t), mul(m.gates, b_.x.addr, D, b_.gates.addr, 128, t)});
                phase("memory", {cmd("memory_in", P(b_.y.addr).p(m.conv.addr).p(m.past.addr).p(b_.conv.addr).u(u(t)).u(u(pos)).u(16384), 80)});
                phase("memory", {cmd("memory", P(b_.conv.addr).p(b_.gates.addr).p(m.a.addr).p(m.dt.addr).p(m.state.addr).p(b_.o.addr).u(u(t)).u(128), 1536)});
                phase("memory", {cmd("memory_out", P(b_.o.addr).p(b_.y.addr + CHANNELS * 4).p(m.gain.addr).p(b_.on.addr).u(16384), 48, t)}); phase("memory", {mul(m.out, b_.on.addr, VALUES, b_.mixed.addr, D, t)});
            } else {
                const auto& a = *l.attention; const usize done = pos / 4, whole = (pos + t) / 4; const bool pick = whole > KEEP / 4, seen = levels_.threads == static_cast<int>(i);
                phase("attention", {mul(a.in, b_.x.addr, D, b_.y.addr, 13312, t), mul(a.index, b_.x.addr, D, b_.idx.addr, 640, t)});
                phase("attention", {cmd("attention_in", P(b_.y.addr).p(a.qn.addr).p(a.kn.addr).p(b_.turn.addr).p(b_.q.addr).p(a.keys.addr).p(a.values.addr).u(u(pos)).u(13312).u(u(ctx_)), 28, t), cmd("index_in", P(b_.idx.addr).p(a.iqn.addr).p(b_.turn.addr).p(b_.iq.addr).p(a.raw.addr).u(u(pos)).u(640), 5, t)});
                if (whole > done) phase("indexer", {cmd("index_key", P(a.raw.addr).p(a.ikn.addr).p(b_.turn.addr).p(a.groups.addr).u(u(done)), whole - done)});
                if (pick) phase("indexer", {cmd("index_pick", P(b_.iq.addr).p(a.groups.addr).p(b_.score.addr).p(b_.pick.addr).p(b_.count.addr).u(u(pos)).u(u(ctx_ / 4)), t)});
                phase("attention", {cmd("attention", P(b_.q.addr).p(b_.y.addr).p(a.keys.addr).p(a.values.addr).p(b_.pick.addr).p(b_.count.addr).p(b_.on.addr).p(b_.seen.addr).u(u(pos)).u(13312).u(u(ctx_)).u(pick).u(seen ? u(watched_) : ~0u), 24, t)});
                phase("attention", {mul(a.out, b_.on.addr, VALUES, b_.mixed.addr, D, t)}); if (seen) { picked_ = pick; if (pick) phase("probes", {copy(b_.pick.addr + watched_ * MOST * 4, b_.list.addr, MOST)}); }
            }
            w = {1, b_.mixed.addr, b_.strength.addr}; read(l.second, w, points, t);
            phase("experts", {mul(l.route, b_.x.addr, D, b_.g.addr, 512, t), mul(l.shared, b_.x.addr, D, b_.sh.addr, 1280, t)}); phase("experts", {cmd("qwen_route", P(b_.g.addr).p(b_.ids.addr).p(b_.share.addr), t), cmd("glu", P(b_.sh.addr).p(b_.hidden.addr).u(640), 10, t)});
            Phase up{{pipe("expert_up", {l.gate.fmt, D}), Pc().p(l.gate.w.addr).p(l.up.w.addr).p(b_.x.addr).p(b_.units.addr).p(b_.ids.addr).u(640), 10, u(t * 10)}, mul(l.sharedDown, b_.hidden.addr, 640, b_.fromShared.addr, D, t)};
            if (levels_.routes) { up.push_back(copy(b_.ids.addr, b_.routes.addr + i * ub_ * 128, t * 10)); up.push_back(copy(b_.share.addr, b_.routes.addr + i * ub_ * 128 + ub_ * 64, t * 10)); } if (levels_.units == static_cast<int>(i)) up.push_back(copy(b_.hidden.addr + watched_ * 640 * 4, b_.watchedUnits.addr, 640)); phase("experts", std::move(up));
            phase("experts", {{pipe("expert_down", {l.down.fmt, 640}), Pc().p(l.down.w.addr).p(b_.units.addr).p(b_.mixed.addr).p(b_.ids.addr).p(b_.share.addr).u(D), 40, u(t)}});
            phase("experts", {cmd("experts_sum", P(b_.x.addr).p(l.sharedGate.addr).p(b_.fromShared.addr).p(b_.mixed.addr), t)}); if (heavy_ && i % 4 == 3) submit();
        }
        const usize keep = std::max<usize>(nlog, 1), from = t - keep; phase("streams", {streams(w, &exit_, t)}); capture(points); gather(exit_, b_.n.addr + from * S * 4, b_.hid.addr, 0, keep); Phase last{copy(b_.hid.addr + (keep - 1) * D * 4, b_.last.addr, D)}; if (nlog) last.push_back(mul(head_, b_.hid.addr, D, b_.logits.addr, plan_.words, nlog)); phase("head", std::move(last));
        if (watched_ != ~usize{0}) states(points, t); submit(); if (watched_ != ~usize{0}) publish(tokens, points);
        for (const u32 k : tokens) before_ = {k, before_[0]}; pos += t; return b_.logits.floats(nlog * plan_.words);
    }
    std::span<const float> again() override { ensure(pos > 0, "nothing read yet"); phase("head", {mul(head_, b_.last.addr, D, b_.logits.addr, plan_.words, 1)}); prof_ = nullptr; submit(); return b_.logits.floats(plan_.words); }
    std::span<const float> logitsOf(usize i) const override { return b_.logits.floats((i + 1) * plan_.words).subspan(i * plan_.words); }
    /// The cache of the attentions is written by position: only the memories, the short past of the convolutions and the last state are to be kept.
    void snapshot(usize k, std::optional<usize> restore) override {
        ensure(k < SNAPS, "snapshot {}", k); if (restore) { pos = *restore; before_ = saved_[k]; } else saved_[k] = before_; Phase v; const auto c = [&](u64 a, u64 b, usize n) { v.push_back(restore ? copy(b, a, n) : copy(a, b, n)); };
        for (const auto& b : blocks_) if (b.memory) { const auto& m = *b.memory; c(m.state.addr, m.state.addr + (1 + k) * STATE, STATE / 4); c(m.past.addr, m.past.addr + (1 + k) * CHANNELS * 16, CHANNELS * 4); }
        if (table_) for (usize i = 1; i <= std::min(pos, BACK); ++i) c(table_->past.addr + (pos - i) % (ub_ + 16) * S * 4, table_->past.addr + (ub_ + 16 + k * BACK + i - 1) * S * 4, S); c(b_.last.addr, b_.last.addr + (1 + k) * D * 4, D); phase("copy", std::move(v)); prof_ = nullptr; submit();
    }

    void look(const ProbeLevels& v) override { const std::scoped_lock l(reading_); levels_ = v; frames_.clear(); if (v.any() && !b_.points.buf) probes(); if (levels_.threads >= static_cast<int>(blocks_.size()) || (levels_.threads >= 0 && !blocks_[static_cast<usize>(levels_.threads)].attention)) levels_.threads = -1; }
    bool frame(Frame& f) override { const std::scoped_lock l(reading_); if (frames_.empty()) return false; f = std::move(frames_.front()); frames_.pop_front(); return true; }
    u64 published() const override { return seq_; }
    u64 lostFrames() override { const std::scoped_lock l(reading_); return lost_; }
    std::string device() const override { return gpu.name; }
    double gib() const override { return static_cast<double>(gpu.used) / (1ull << 30); }
    std::string formats() const override { return "as in the file"; }
    std::vector<float> wordVector(u32 id) const override { return g.rows(g.t("output.weight"), id, 1); }

    Gpu gpu; Gguf g;

private:
    struct Buffers { Buf emb, st, n, low, up, x, strength, y, gates, idx, conv, o, on, mixed, g, ids, share, units, sh, hidden, fromShared, q, iq, score, pick, count, seen, hid, last, logits, wide, grams, turn, routes, watchedUnits, list, points, pn, plow, pup, px, path, rows, scores, best, whole; };
    Plan plan_; usize ctx_, ub_, at_ = 0; std::vector<Block> blocks_; Weights head_; Mixer exit_; std::optional<Table> table_; Buffers b_; std::map<std::pair<std::string, std::vector<u32>>, VkPipeline> pipes_; u32 ends_ = 0; std::array<u32, 2> before_{}; std::array<std::array<u32, 2>, SNAPS> saved_{};
    Phases ph_; std::vector<std::string_view> labels_; Profile* prof_ = nullptr; Profile times_; bool heavy_ = false, picked_ = false; usize watched_ = ~usize{0}; ProbeLevels levels_; std::mutex reading_; std::deque<Frame> frames_; u64 seq_ = 0, lost_ = 0;

    // --- loading ---------------------------------------------------------------------------------------------------------
    static std::optional<usize> blockOf(const std::string& n) { if (!n.starts_with("blk.")) return {}; return std::stoul(n.substr(4)); }
    Buf vec(const std::string& n) { const auto d = g.all(n); const auto b = gpu.alloc(d.size() * 4, Kind::Vram); b.write(0, bytesOf(d)); return b; }
    /// Stacks tensors of one format by rows.
    Weights load(const std::vector<std::string>& names) {
        std::vector<const Tensor*> ts; usize rows = 0; for (const auto& n : names) { ts.push_back(&g.t(n)); rows += ts.back()->rows(); } const auto& f = *ts[0]; ensure(std::ranges::all_of(ts, [&](auto* t) { return t->ty == f.ty && t->cols() == f.cols(); }), "{}: formats that differ", names[0]);
        const usize rb = f.rowBytes(), tile = rawTile(f.ty, f.cols()), tiles = ceilDiv(rows, 64); Weights m{gpu.alloc(tile * tiles, Kind::Vram), rows, f.cols(), rawFormat(f.ty)};
        parallelFor(ceilDiv(tiles, 16), [&](usize c) {
            for (usize i = c * 16; i < std::min(tiles, (c + 1) * 16); ++i) { const usize r0 = i * 64, r1 = std::min(rows, r0 + 64); std::vector<u8> b((r1 - r0) * rb); usize base = 0;
                for (const auto* t : ts) { const usize a = std::max(r0, base), e = std::min(r1, base + t->rows()); if (a < e) g.readAt(*t, (a - base) * rb, std::span(b).subspan((a - r0) * rb, (e - a) * rb)); base += t->rows(); } m.w.write(i * tile, packRaw(f.ty, b, f.cols())); } }); return m;
    }
    Mixer mixer(const std::string& n, bool writes) { Mixer m{vec(n + "_norm.weight"), load({n + "_down.weight"}), load({n + "_up.weight"}), {}}; if (writes) m.inject = vec(n + "_inject.weight"); return m; }
    Block loadBlock(usize i) {
        const auto n = [i](const char* s) { return std::format("blk.{}.{}", i, s); }; Block b; b.first = mixer(n("hc_attn"), true); b.second = mixer(n("hc_ffn"), true);
        if (g.has(n("ssm_a"))) { Memory m; m.in = load({n("attn_qkv.weight"), n("attn_gate.weight")}); m.gates = load({n("ssm_alpha.weight"), n("ssm_beta.weight")}); m.out = load({n("ssm_out.weight")}); m.conv = vec(n("ssm_conv1d.weight")); m.a = vec(n("ssm_a")); m.dt = vec(n("ssm_dt.bias")); m.gain = vec(n("ssm_norm.weight")); m.state = gpu.alloc(STATE * (1 + SNAPS), Kind::Vram); m.past = gpu.alloc(CHANNELS * 16 * (1 + SNAPS), Kind::Vram); b.memory = m; }
        else { Attention a; a.in = load({n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")}); a.index = load({n("indexer.q_proj.weight"), n("indexer.k_proj.weight")}); a.out = load({n("attn_output.weight")}); a.qn = vec(n("attn_q_norm.weight")); a.kn = vec(n("attn_k_norm.weight")); a.iqn = vec(n("indexer.q_norm.weight")); a.ikn = vec(n("indexer.k_norm.weight")); a.keys = gpu.alloc(ctx_ * 1024, Kind::Vram); a.values = gpu.alloc(ctx_ * 1024, Kind::Vram); a.raw = gpu.alloc(ctx_ * 512, Kind::Vram); a.groups = gpu.alloc(ctx_ * 128, Kind::Vram); b.attention = a; }
        b.route = load({n("ffn_gate_inp.weight")}); b.shared = load({n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")}); b.sharedDown = load({n("ffn_down_shexp.weight")}); b.sharedGate = vec(n("ffn_gate_inp_shexp.weight")); b.gate = load({n("ffn_gate_exps.weight")}); b.up = load({n("ffn_up_exps.weight")}); b.down = load({n("ffn_down_exps.weight")}); ensure(b.gate.fmt == b.up.fmt, "block {}: experts in two formats", i); return b;
    }
    void loadTable(usize i) {
        const auto n = [i](const char* s) { return std::format("blk.{}.ple_{}.weight", i, s); }; const auto list = [&](const char* k) { std::vector<u64> v; for (const auto& x : *g.get(std::format("qwen4exp.ple.{}", k))->a()) v.push_back(x.u().value()); return v; };
        Table t; t.in = load({n("key"), n("value")}); t.kn = vec(n("norm_key")); t.qn = vec(n("norm_query")); t.cn = vec(n("norm_conv")); t.conv = vec(n("conv1d")); t.past = gpu.alloc((ub_ + 16 + SNAPS * BACK) * S * 4, Kind::Vram); t.rows = &g.t("per_layer_token_embd.weight"); t.sizes = list("head_vocab_sizes"); t.offsets = list("head_offsets"); const auto m = list("layer_multipliers"); ends_ = u(g.num("qwen4exp.ple.eos_token_id"));
        ensure(m.size() == 3 && t.sizes.size() == 16 && t.offsets.size() == 16 && t.rows->cols() == 160 && g.num("qwen4exp.ple.ngram_size") == 3, "table of n-grams"); std::ranges::copy(m, t.mix.begin()); table_ = std::move(t);
    }
    void allocate(double base) {
        const auto v = [&](usize n) { return gpu.alloc(ub_ * n * 4, Kind::Vram); }; const auto h = [&](usize n) { return gpu.alloc(ub_ * n * 4, Kind::Host); }; auto& b = b_; b.emb = h(D); b.grams = h(D); b.st = v(S); b.n = v(S); b.low = v(LOW); b.up = v(S); b.x = v(D); b.strength = v(64); b.y = v(16384); b.gates = v(128); b.idx = v(640); b.conv = v(CHANNELS); b.o = v(VALUES); b.on = v(VALUES); b.mixed = v(D); b.g = v(512); b.ids = v(64); b.share = v(64);
        b.units = v(6400); b.sh = v(1280); b.hidden = v(640); b.fromShared = v(D); b.q = v(VALUES); b.iq = v(512); b.score = v(ctx_ / 4); b.pick = v(MOST); b.count = v(1); b.hid = gpu.alloc(4 * D * 4, Kind::Vram); b.last = gpu.alloc((1 + SNAPS) * D * 4, Kind::Vram); b.logits = gpu.alloc(4 * plan_.words * 4, Kind::Host); b.wide = v(S); b.seen = gpu.alloc(24 * MOST * 4, Kind::Host); b.list = gpu.alloc(MOST * 4, Kind::Host);
        std::vector<float> turn(ctx_ * 64); parallelFor(ctx_, [&](usize p) { for (usize i = 0; i < 32; ++i) { const float a = static_cast<float>(p) * (1.f / std::pow(static_cast<float>(base), static_cast<float>(i) / 32)); turn[p * 64 + i] = std::cos(a); turn[p * 64 + 32 + i] = std::sin(a); } }); b.turn = gpu.alloc(turn.size() * 4, Kind::Vram); b.turn.write(0, bytesOf(turn));
    }
    static constexpr usize PADDED = 249856; /// words of a row of scores, up to the multiple of 4096 that `probe_best` reads
    void probes() {
        const usize n = plan_.writes.size() + 4, m = plan_.blocks + 4; auto& b = b_; b.points = gpu.alloc(n * S * 4, Kind::Vram); b.pn = gpu.alloc(n * S * 4, Kind::Vram); b.plow = gpu.alloc(n * LOW * 4, Kind::Vram); b.pup = gpu.alloc(n * S * 4, Kind::Vram); b.px = gpu.alloc(n * D * 4, Kind::Vram); b.path = gpu.alloc(n * D * 4, Kind::Host); b.whole = gpu.alloc(n * S * 4, Kind::Host);
        b.rows = gpu.alloc(m * D * 4, Kind::Vram); b.scores = gpu.alloc(m * PADDED * 4, Kind::Vram); for (usize i = 0; i < m; ++i) { const std::vector<float> none(PADDED - plan_.words, -1e30f); b.scores.write((i * PADDED + plan_.words) * 4, bytesOf(none)); } b.best = gpu.alloc(m * Frame::LENS * 8, Kind::Host); b.routes = gpu.alloc(plan_.blocks * ub_ * 128, Kind::Host); b.watchedUnits = gpu.alloc(640 * 4, Kind::Host);
    }

    // --- commands --------------------------------------------------------------------------------------------------------
    VkPipeline pipe(const std::string& n, std::initializer_list<u32> spec) { auto& p = pipes_[{n, spec}]; if (!p) p = gpu.pipe(haloSpirv(n), spec); return p; }
    Cmd cmd(const char* n, Pc&& pc, usize x, usize y = 1) { return {pipe(n, {}), std::move(pc), u(x), u(y)}; }
    Cmd copy(u64 a, u64 b, usize n) { return cmd("copy", Pc().p(a).p(b), ceilDiv(n, 64)); }
    Cmd mul(const Weights& m, u64 x, usize xs, u64 y, usize ys, usize t, bool act = false) { const u32 n = t >= 4 ? 4 : 1; return {pipe(n == 4 ? "mat4" : "mat1", {m.fmt, u(m.cols), act}), Pc().p(m.w.addr).p(x).p(y).u(u(m.rows)).u(u(t)).u(u(xs)).u(u(ys)), u(ceilDiv(m.rows, 64)), u(ceilDiv(t, n))}; }
    void phase(std::string_view label, Phase&& p) { ph_.push_back(std::move(p)); labels_.push_back(label); }
    void submit() { const auto us = gpu.run(ph_, prof_ != nullptr); if (prof_) for (usize i = 0; i < us.size(); ++i) (*prof_)[labels_[i]] += us[i]; ph_.clear(); labels_.clear(); }
    /// Writes what is pending into the streams; with a mixer, normalises them for it.
    Cmd streams(const Pending& w, const Mixer* m, usize t) { return cmd("streams", Pc().p(b_.st.addr).p(w.y).p(w.strength).p(m ? m->gain.addr : 0).p(b_.n.addr).u(w.how | (m ? 4 : 0)), t); }
    /// Normalised streams `n` -> what a part reads.
    void gather(const Mixer& m, u64 n, u64 x, u64 strength, usize t, u64 low = 0, u64 up = 0) { if (!low) low = b_.low.addr; if (!up) up = b_.up.addr; phase("streams", {mul(m.down, n, S, low, LOW, t, true)}); phase("streams", {mul(m.up, low, LOW, up, S, t)}); phase("streams", {cmd("read", Pc().p(n).p(up).p(m.inject.addr).p(x).p(strength).u(m.inject.buf != nullptr), t)}); }
    void read(const Mixer& m, const Pending& w, usize& points, usize t) { phase("streams", {streams(w, &m, t)}); if (w.how) capture(points); gather(m, b_.n.addr, b_.x.addr, b_.strength.addr, t); }
    /// Three n-gram positions per token, 16 rows of the table: the end of a text forgets what came before it.
    void lookUp(std::span<const u32> tokens) {
        const auto& t = *table_; auto [one, two] = before_; std::vector<u64> rows; for (const u32 k : tokens) { const u64 a = one, b = one == ends_ ? ends_ : two, x = k * t.mix[0] ^ a * t.mix[1], y = x ^ b * t.mix[2]; for (usize h = 0; h < 16; ++h) rows.push_back((h < 8 ? x : y) % t.sizes[h] + t.offsets[h]); two = one; one = k; }
        parallelFor(rows.size(), [&](usize i) { b_.grams.write(i * 640, bytesOf(g.rows(*t.rows, rows[i], 1))); });
    }

    // --- probes ----------------------------------------------------------------------------------------------------------
    /// The streams of the watched token as they are after a write, until the next one.
    void capture(usize& points) { if (watched_ == ~usize{0}) return; ph_.push_back({copy(b_.st.addr + watched_ * S * 4, b_.points.addr + points++ * S * 4, S)}); labels_.push_back("probes"); }
    void states(usize points, usize t) {
        const usize extra = t <= 4 ? t - 1 : 0, n = points + extra; if (extra) phase("probes", {copy(b_.st.addr, b_.points.addr + points * S * 4, extra * S)}); // the other tokens of a small step, after the last write
        phase("probes", {cmd("streams", Pc().p(b_.points.addr).p(0).p(0).p(exit_.gain.addr).p(b_.pn.addr).u(4), n)}); gather(exit_, b_.pn.addr, b_.px.addr, 0, n, b_.plow.addr, b_.pup.addr); Phase v{copy(b_.px.addr, b_.path.addr, points * D)}; usize r = 0; const auto row = [&](usize point) { v.push_back(copy(b_.px.addr + point * D * 4, b_.rows.addr + r++ * D * 4, D)); };
        if (levels_.lens) for (usize i = 0; i < plan_.writes.size(); ++i) if (plan_.writes[i].part == Part::Experts) row(i); if (levels_.choices) { for (usize i = 0; i < extra; ++i) row(points + i); row(points - 1); } if (levels_.norms) v.push_back(copy(b_.points.addr, b_.whole.addr, points * S)); phase("probes", std::move(v));
        if (r) { phase("probes", {mul(head_, b_.rows.addr, D, b_.scores.addr, PADDED, r)}); phase("probes", {cmd("probe_best", Pc().p(b_.scores.addr).p(b_.best.addr).u(u(PADDED)), r)}); }
    }
    void publish(std::span<const u32> tokens, usize points) {
        Frame f; const usize t = tokens.size(), B = plan_.blocks; const auto& v = levels_; f.pos = pos; f.t = f.accepted = t; f.layers = f.blocks = B; f.width = D; f.heads = 24; f.levels = v; f.tokens.assign(tokens.begin(), tokens.end()); f.lensToken = t - 1; if (v.timings && prof_) for (const auto& [k, us] : *prof_) f.info.add(k, us);
        if (v.path) { const auto x = b_.path.floats(points * D); f.path.resize((2 * B + plan_.count(Part::Table)) * D); for (usize i = 0; i < points; ++i) std::ranges::copy(x.subspan(i * D, D), f.path.begin() + static_cast<std::ptrdiff_t>(plan_.writes[i].row * D)); }
        if (v.latent >= 0 && v.latent < static_cast<int>(B)) { const auto x = b_.path.floats(points * D); for (usize i = 0; i < points; ++i) if (const auto& w = plan_.writes[i]; w.part == Part::Experts && static_cast<int>(w.block) == v.latent) { f.latent.assign(x.begin() + static_cast<std::ptrdiff_t>(i * D), x.begin() + static_cast<std::ptrdiff_t>((i + 1) * D)); f.latentFrom = t - 1; } }
        if (v.norms) { // of the watched token: the root mean square of each stream, then the length of the whole state
            f.streams = 4; f.norms.assign(B * t * 5, 0); const auto x = b_.whole.floats(points * S); for (usize i = 0; i < points; ++i) if (const auto& w = plan_.writes[i]; w.part == Part::Experts) { float* o = &f.norms[(w.block * t + t - 1) * 5]; double all = 0; for (usize k = 0; k < 4; ++k) { const auto y = x.subspan(i * S + k * D, D); double e = 0; for (const float a : y) e += static_cast<double>(a) * a; o[k] = static_cast<float>(std::sqrt(e / D)); all += e; } o[4] = static_cast<float>(std::sqrt(all)); }
        }
        const usize rows = v.choices ? (t <= 4 ? t : 1) : 0; const auto* best = reinterpret_cast<const Unit*>(b_.best.map); usize at = 0; if (v.lens) { f.lens.assign(best, best + B * Frame::LENS); at = B * Frame::LENS; } if (rows) { f.choices.assign(best + at, best + at + rows * Frame::LENS); f.choiceFrom = t - rows; }
        if (v.routes) { f.experts.resize(B * t * 10); f.weights.resize(B * t * 10); for (usize i = 0; i < B; ++i) { std::memcpy(&f.experts[i * t * 10], b_.routes.map + i * ub_ * 128, t * 40); std::memcpy(&f.weights[i * t * 10], b_.routes.map + i * ub_ * 128 + ub_ * 64, t * 40); } }
        const auto top = [](std::span<const float> x, usize k, auto&& key) { std::vector<u32> o(x.size()); std::iota(o.begin(), o.end(), 0u); std::ranges::partial_sort(o, o.begin() + static_cast<std::ptrdiff_t>(k), std::greater{}, [&](u32 i) { return key(x[i]); }); o.resize(k); return o; };
        if (v.units >= 0) { const auto x = b_.watchedUnits.floats(640); for (const u32 i : top(x, Frame::UNITS, [](float a) { return std::fabs(a); })) f.units.push_back({i, x[i]}); }
        if (v.threads >= 0) for (usize h = 0; h < 24; ++h) { const auto x = b_.seen.floats((h + 1) * MOST).subspan(h * MOST); for (const u32 i : top(x, Frame::THREADS, [](float a) { return a; })) f.threads.push_back({picked_ ? b_.list.uints(MOST)[i] : i, x[i], {}}); }
        const std::scoped_lock l(reading_); f.seq = ++seq_; if (frames_.size() >= 16) { frames_.pop_front(); ++lost_; } frames_.push_back(std::move(f));
    }
};

} // namespace halo
