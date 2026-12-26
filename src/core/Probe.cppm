// Author: UnusMundusWave
//
// Halo — probe: what the interface sees of a step. The GPU writes copies and small reductions into host memory, inside the submission of
// the step itself; the engine thread only marks a slot as ready. A reader that is slow or gone loses frames, and the losses are counted:
// it never holds the engine back. Nothing here is written to disk.
module;
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
export module halo.probe;
import halo.util;
import halo.vk;

export namespace halo {

/// What is watched; -1: nothing. The levels go from the cheapest to the dearest.
struct ProbeLevels {
    bool routes = false, norms = false, timings = false, lens = false, choices = false, path = false; int units = -1, gdp = -1, indexer = -1, latent = -1, threads = -1, flows = -1;
    bool any() const { return routes || norms || timings || lens || choices || path || units >= 0 || gdp >= 0 || indexer >= 0 || latent >= 0 || threads >= 0 || flows >= 0; }
    bool operator==(const ProbeLevels&) const = default;
};
struct ProbeShape { usize blocks, ub; };
struct StepInfo {
    std::vector<std::pair<std::string_view, float>> stages; float gpuUs = 0; std::array<u32, 4> kept{};
    void clear() { stages.clear(); gpuUs = 0; kept = {}; }
    void add(std::string_view n, double us) { gpuUs += static_cast<float>(us); for (auto& [k, v] : stages) if (k == n) { v += static_cast<float>(us); return; } stages.emplace_back(n, static_cast<float>(us)); }
};
struct Unit { u32 index; float value; };
/// One position read by a query head: its share, and what it brings along the three directions given to the probe.
struct Thread { u32 pos; float weight; std::array<float, 3> along; };

/// One step, as the reader receives it. Rows of tokens are in order; those from `accepted` on are drafts that the engine refused.
struct Frame {
    static constexpr usize UNITS = 32, EXPERT_UNITS = 8, LENS = 10, HEADS = 16, THREADS = 8;
    u64 seq = 0; usize pos = 0, t = 0, accepted = 0, layers = 0, blocks = 0, width = 3072, heads = HEADS, streams = 3; bool speculative = false; ProbeLevels levels; StepInfo info; std::vector<u32> tokens;
    std::vector<u32> experts; std::vector<float> weights; // [MoE layer][token][10]
    std::vector<float> norms;                             // [block][token][RMS of each stream, then the L2 norm]
    std::vector<Unit> units, expertUnits;                 // [row][32] ; [row][rank][8]
    std::vector<float> gdp;                               // [row][24 heads][64 lines]
    std::vector<u32> kept;                                // [row][2048] positions kept by the indexer; empty when it keeps everything
    std::vector<float> latent; usize latentFrom = 0;      // [token from `latentFrom`][width], normalised as the head reads it
    std::vector<Unit> lens; usize lensToken = 0;          // [block][10] words and their log-probability
    std::vector<Unit> choices; usize choiceFrom = 0;      // [token from `choiceFrom`][10] the likeliest words to follow it and their log-probability
    std::vector<float> path;                              // of `lensToken`: [block][after the mixer, after the block][3072], normalised as the head reads them
    std::vector<float> flows;                             // of `lensToken`: [flow][3072], as they are
    std::vector<Thread> threads;                          // of `lensToken`: [head][8]
};

class Probe {
public:
    using Kernels = std::span<const u32> (*)(std::string_view);
    static constexpr usize D = 3072, VOCAB = 262144, SMALL = 4;

    /// `from`: number of the last step published by a previous probe of the same engine.
    Probe(Gpu& g, Kernels k, ProbeShape s, u64 from = 0) : gpu_(g), kernels_(k), shape_(s), seq_(from) {}
    ~Probe() { gpu_.release(small_.buf); gpu_.release(large_.buf); gpu_.release(x_); gpu_.release(y_); gpu_.release(axes_); }
    Probe(const Probe&) = delete; Probe& operator=(const Probe&) = delete;

    const ProbeLevels& levels() const { return levels_; }
    /// Number of the last step published; engine thread only.
    u64 published() const { return seq_; }
    u64 lost() const { return lost_.load(std::memory_order_relaxed); }

    /// To be called between two steps, while no reader is inside `next`.
    void configure(const ProbeLevels& v, std::span<const u8> moe, std::span<const u8> gdp, std::span<const u8> mqa) {
        moe_.assign(moe.size(), -1); layers_ = 0; for (usize i = 0; i < moe.size(); ++i) if (moe[i]) moe_[i] = static_cast<int>(layers_++);
        levels_ = v; const auto valid = [](int& l, std::span<const u8> has) { if (l >= static_cast<int>(has.size()) || (l >= 0 && !has[l])) l = -1; }; valid(levels_.gdp, gdp); valid(levels_.indexer, mqa); valid(levels_.threads, mqa); if (levels_.flows >= static_cast<int>(shape_.blocks)) levels_.flows = -1; if (levels_.latent >= static_cast<int>(shape_.blocks)) levels_.latent = -1; if (levels_.units >= static_cast<int>(shape_.blocks)) levels_.units = -1;
        if (!small_.buf.buf) { make(small_, 16, SMALL); make(large_, 2, shape_.ub); }
        if ((levels_.lens || levels_.choices) && !x_.buf) { const usize r = roundUp(shape_.blocks + SMALL, 16); x_ = gpu_.alloc(r * D * 6, Kind::Vram); y_ = gpu_.alloc(r * VOCAB * 4, Kind::Vram); }
        if (!axes_.buf) { axes_ = gpu_.alloc(3 * 4096 * 4, Kind::Host); std::memset(axes_.map, 0, 3 * 4096 * 4); }
    }

    // --- engine side: one call of each per step --------------------------------------------------------------------------
    bool begin(usize t, usize pos, bool speculative) {
        auto& r = t <= SMALL ? small_ : large_; auto& s = r.slots[r.next % r.count]; auto was = s.state.load(std::memory_order_acquire);
        if (was == Reading || !s.state.compare_exchange_strong(was, Writing, std::memory_order_acq_rel)) { lost_.fetch_add(1, std::memory_order_relaxed); return false; }
        if (was == Ready) lost_.fetch_add(1, std::memory_order_relaxed);
        base_ = r.buf.addr + (r.next % r.count) * r.bytes; lay_ = r.lay; cur_ = &s; ++r.next; s.pos = pos; s.t = t; s.speculative = speculative; s.levels = levels_; s.indexed = false; s.unitRows = 0; s.expertRows = 0; s.threaded = false; s.halves.assign(shape_.blocks, 0); s.tokens.clear(); s.lensToken = speculative ? 0 : t - 1; return true;
    }
    void tokens(std::span<const u32> t) { cur_->tokens.assign(t.begin(), t.end()); }
    void finish(const StepInfo& i) { cur_->info = i; }
    void publish(usize accepted) { cur_->accepted = accepted; cur_->seq = ++seq_; cur_->state.store(Ready, std::memory_order_release); }

    // --- commands added to the phases of the step; each one only reads what the previous phases wrote --------------------
    void routes(Phase& to, usize layer, u64 ids, u64 w) { if (!levels_.routes) return; const usize n = cur_->t * 10, o = moe_[layer] * lay_.cap * 20; copy(to, ids, at(lay_.routes + o), n); copy(to, w, at(lay_.routes + o + lay_.cap * 10), n); }
    void state(Phase& to, usize block, u64 st) { if (levels_.norms) to.push_back(make("probe_norm", Pc().p(st).p(at(lay_.norms + block * lay_.cap * 4)), cur_->t, 1)); }
    /// Hidden units of the dense or shared FFN; for a batch, those of its last token.
    void units(Phase& to, usize layer, u64 h, usize n, usize t, bool f16) {
        if (static_cast<int>(layer) != levels_.units) return; const usize rows = t <= SMALL ? t : 1, from = t - rows; cur_->unitRows = rows;
        to.push_back(make("probe_units", Pc().p(h + from * n * (f16 ? 2 : 4)).p(at(lay_.units)).u(u(n)).u(u(Frame::UNITS)).u(u(n)).u(f16), rows, 1));
    }
    /// Hidden units of each routed expert (decoding only: a batch groups its tokens by expert).
    void expertUnits(Phase& to, usize layer, u64 h) { if (static_cast<int>(layer) != levels_.units) return; cur_->expertRows = cur_->t; to.push_back(make("probe_units", Pc().p(h).p(at(lay_.expertUnits)).u(4096).u(u(Frame::EXPERT_UNITS)).u(4096).u(0), cur_->t * 10, 1)); }
    void gdpState(Phase& to, usize layer, u64 state, usize slot, usize t) { if (static_cast<int>(layer) == levels_.gdp) to.push_back(make("probe_state", Pc().p(state).p(at(lay_.gdp)).u(u(slot)), 24, t <= SMALL ? t : 1)); }
    void selection(Phase& to, usize layer, u64 sel, usize t) { if (static_cast<int>(layer) != levels_.indexer) return; const usize rows = t <= SMALL ? t : 1; cur_->indexed = true; copy(to, sel + (t - rows) * 8192, at(lay_.kept), rows * 2048); }
    /// `q`: queries of the watched token; `n`: positions it can read.
    void threads(Phase& to, usize layer, u64 q, u64 kc, u64 vc, u64 sel, usize n) { if (static_cast<int>(layer) != levels_.threads) return; cur_->threaded = true; to.push_back(make("probe_attention", Pc().p(q).p(kc).p(vc).p(sel).p(axes_.addr).p(at(lay_.threads)).u(u(n)), Frame::HEADS, 1)); }
    /// Directions followed by `threads`, seen from the values: [axis][head][256]; between two steps.
    void axes(std::span<const float> v) { if (axes_.buf && v.size() == 3 * 4096) axes_.write(0, bytesOf(v)); }
    void flows(Phase& to, usize block, u64 st) { if (static_cast<int>(block) == levels_.flows) copy(to, st + cur_->lensToken * 3 * D * 4, at(lay_.flows), 3 * D); }
    /// Where to write the state of the watched token, after the mixer (0) or at the end (1) of a block.
    std::optional<u64> pathRow(usize block, usize half) { if (!levels_.path) return {}; if (half == 0) cur_->halves[block] = 1; return at(lay_.path + (block * 2 + half) * D); }
    /// Where to write the normalised state after `block`, when it is the one watched.
    std::optional<u64> hidden(usize block) const { if (static_cast<int>(block) != levels_.latent) return {}; return at(lay_.latent); }
    std::optional<u64> lensRow(usize block) const { if (!levels_.lens) return {}; return x_.addr + block * D * 4; }
    usize lensToken() const { return cur_->lensToken; }
    /// The last states of the step go through the same product as the lens, on the rows that follow it: every token of a small step, or the last one of a batch.
    usize choiceRows() const { return !levels_.choices ? 0 : cur_->t <= SMALL ? cur_->t : 1; }
    usize choiceToken(usize row) const { return cur_->t <= SMALL ? row : cur_->t - 1; }
    u64 choiceRow(usize row) const { return x_.addr + ((levels_.lens ? shape_.blocks : 0) + row) * D * 4; }
    std::optional<u64> lensStates() const { if (!lensRows()) return {}; return x_.addr; }
    usize lensRows() const { return (levels_.lens ? shape_.blocks : 0) + choiceRows(); }
    u64 lensLogits() const { return y_.addr; }
    Phase lensBest() { return {make("probe_best", Pc().p(y_.addr).p(at(lay_.lens)).u(u(VOCAB)), lensRows(), 1)}; }

    // --- reader side: any one thread --------------------------------------------------------------------------------------
    /// Takes the oldest step that is ready. False when there is none.
    bool next(Frame& f) {
        Slot* best = nullptr; const Ring* ring = nullptr; usize index = 0;
        for (const Ring* r : {&small_, &large_}) for (usize i = 0; i < r->count; ++i) { auto& s = r->slots[i]; if (s.state.load(std::memory_order_acquire) == Ready) { const u64 q = s.seq; if (!best || q < best->seq) { best = &s; ring = r; index = i; } } }
        if (!best) return false; auto want = Ready; if (!best->state.compare_exchange_strong(want, Reading, std::memory_order_acq_rel)) return next(f);
        const auto& s = *best; const auto& l = ring->lay; const u32* b = reinterpret_cast<const u32*>(ring->buf.map + index * ring->bytes); const float* x = reinterpret_cast<const float*>(b); const usize t = s.t; const auto& v = s.levels;
        f.seq = s.seq; f.pos = s.pos; f.t = t; f.accepted = s.accepted; f.layers = layers_; f.blocks = shape_.blocks; f.speculative = s.speculative; f.levels = v; f.info = s.info; f.tokens = s.tokens; f.lensToken = s.lensToken;
        const usize nr = v.routes ? layers_ * t * 10 : 0; f.experts.resize(nr); f.weights.resize(nr); if (nr) for (usize i = 0; i < layers_; ++i) { const usize o = l.routes + i * l.cap * 20; std::copy_n(b + o, t * 10, f.experts.begin() + i * t * 10); std::copy_n(x + o + l.cap * 10, t * 10, f.weights.begin() + i * t * 10); }
        f.norms.resize(v.norms ? shape_.blocks * t * 4 : 0); if (v.norms) for (usize i = 0; i < shape_.blocks; ++i) std::copy_n(x + l.norms + i * l.cap * 4, t * 4, f.norms.begin() + i * t * 4);
        const auto list = [&](std::vector<Unit>& o, usize at, usize n) { o.resize(n); if (n) std::memcpy(o.data(), b + at, n * 8); }; list(f.units, l.units, s.unitRows * Frame::UNITS); list(f.expertUnits, l.expertUnits, s.expertRows * 10 * Frame::EXPERT_UNITS); list(f.lens, l.lens, v.lens ? shape_.blocks * Frame::LENS : 0); list(f.choices, l.lens + (v.lens ? shape_.blocks * Frame::LENS * 2 : 0), !v.choices ? 0 : (t <= SMALL ? t : 1) * Frame::LENS); f.choiceFrom = t <= SMALL ? 0 : t - 1;
        const usize rows = t <= SMALL ? t : 1; f.gdp.assign(x + l.gdp, x + l.gdp + (v.gdp >= 0 ? rows * 1536 : 0)); f.kept.assign(b + l.kept, b + l.kept + (s.indexed ? rows * 2048 : 0)); f.latent.assign(x + l.latent, x + l.latent + (v.latent >= 0 ? t * D : 0));
        f.flows.assign(x + l.flows, x + l.flows + (v.flows >= 0 ? 3 * D : 0)); f.threads.resize(s.threaded ? Frame::HEADS * Frame::THREADS : 0); if (s.threaded) std::memcpy(f.threads.data(), b + l.threads, f.threads.size() * sizeof(Thread));
        f.path.assign(x + l.path, x + l.path + (v.path ? shape_.blocks * 2 * D : 0)); if (v.path) for (usize i = 0; i < shape_.blocks; ++i) if (!s.halves[i]) std::copy_n(f.path.begin() + static_cast<std::ptrdiff_t>((2 * i + 1) * D), D, f.path.begin() + static_cast<std::ptrdiff_t>(2 * i * D)); // a block without an FFN has a single step
        best->state.store(Free, std::memory_order_release); return true;
    }

private:
    enum State : u32 { Free, Writing, Ready, Reading };
    struct Slot { std::atomic<State> state = Free; std::atomic<u64> seq = 0; usize pos = 0, t = 0, accepted = 0, unitRows = 0, expertRows = 0, lensToken = 0; bool speculative = false, indexed = false, threaded = false; std::vector<u8> halves; ProbeLevels levels; StepInfo info; std::vector<u32> tokens; };
    struct Layout { usize cap, routes, norms, units, expertUnits, gdp, kept, lens, latent, path, flows, threads; };                 // in words
    struct Ring { Buf buf; Layout lay{}; usize bytes = 0, count = 0, next = 0; std::unique_ptr<Slot[]> slots; };

    Gpu& gpu_; Kernels kernels_; ProbeShape shape_; ProbeLevels levels_; std::vector<int> moe_; usize layers_ = 0; Ring small_, large_; Buf x_, y_, axes_; std::map<std::string_view, VkPipeline> pipes_; std::atomic<u64> lost_ = 0; u64 seq_ = 0; Slot* cur_ = nullptr; u64 base_ = 0; Layout lay_{};

    static u32 u(usize x) { return static_cast<u32>(x); }
    u64 at(usize word) const { return base_ + word * 4; }
    void make(Ring& r, usize count, usize cap) {
        usize n = 0; const auto take = [&](usize words) { const usize o = n; n += roundUp(words, 64); return o; }; const usize wide = roundUp(cap, 64); // a copy is rounded to 64 words
        auto& l = r.lay; l.cap = wide;
        l.routes = take(layers_ * wide * 20 + 64); l.norms = take(shape_.blocks * wide * 4); l.units = take(SMALL * Frame::UNITS * 2); l.expertUnits = take(SMALL * 10 * Frame::EXPERT_UNITS * 2); l.gdp = take(SMALL * 1536); l.kept = take(SMALL * 2048); l.lens = take((shape_.blocks + SMALL) * Frame::LENS * 2); l.latent = take(cap * D); l.path = take(shape_.blocks * 2 * D); l.flows = take(3 * D); l.threads = take(Frame::HEADS * Frame::THREADS * 5);
        r.count = count; r.bytes = n * 4; r.slots = std::make_unique<Slot[]>(count); r.buf = gpu_.alloc(r.bytes * count, Kind::Host);
    }
    VkPipeline pipe(std::string_view n) { auto i = pipes_.find(n); if (i == pipes_.end()) i = pipes_.emplace(n, gpu_.pipe(kernels_(n), {})).first; return i->second; }
    Cmd make(std::string_view n, Pc&& pc, usize x, usize y) { return {pipe(n), std::move(pc), u(x), u(y)}; }
    /// The copy kernel moves 64 words at a time; the zones leave room for the rounding.
    void copy(Phase& to, u64 a, u64 b, usize words) { to.push_back(make("copy", Pc().p(a).p(b), ceilDiv(words, 64), 1)); }
};

} // namespace halo
