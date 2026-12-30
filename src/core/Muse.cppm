// Author: UnusMundusWave
// Halo — muse: forward pass of Muse Glimmer 1.5 (architecture muse-glimmer) on the GPU, with the weights of the file.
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
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <immintrin.h>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module halo.muse;
export import halo.model;
import halo.util;
import halo.gguf;
import halo.quant;
import halo.vk;
import halo.picture;
import halo.sight;

extern "C++" std::span<const std::uint32_t> haloSpirv(std::string_view name);

namespace halo {
constexpr usize D = 6656, HEADS = 32, HEAD = 128, ASK = HEADS * HEAD, KEYS = 2, SIDE = KEYS * HEAD, UNITS = 19968, GATE = ASK + 2 * SIDE, ROW = GATE + ASK, WINDOW = 2048, FEW = 16;
constexpr usize DKEYS = 8, DSIDE = DKEYS * HEAD, DROW = ASK + 2 * DSIDE, OWN = D / 16 * 4, RANK = 256, BEST = 16;
struct MuseWeights { Buf w; usize rows = 0, cols = 0; u32 fmt = 0; bool plain = false, own = false; std::array<float, 2> unit{}; };
struct MuseBlock { Buf in, inAfter, mid, midAfter, qn, kn, keys, values; MuseWeights q, k, v, gate, out, open, up, down; };
struct MuseDraftBlock { Buf in, mid, qn, kn, base, midBase, keys, values; MuseWeights q, k, v, out, open, up, down, own, midOwn; };
struct MuseDraft { std::vector<MuseDraftBlock> blocks; std::vector<usize> taps; MuseWeights join, gate; Buf joinGain, gain, states, st, y, own, fused, best, gates; std::vector<u16> before, after; std::vector<float> blank; float scale = 1, cap = 0; };
struct MuseSeat { usize pos = 0; u64 last = 0; };
u32 u(usize x) { return static_cast<u32>(x); }
} // namespace halo

export namespace halo {

constexpr usize plainTile(usize cols, bool own) { return (ceilDiv(cols, own ? 512 : 1024) + cols / 32) * 64 * 16; }
inline std::optional<std::pair<u8, u8>> plainSteps(const u8* x) {
    const u8 *s = x + 4, *m = x + 8, *h = x + 12; const u8 a = s[0] & 63, b = m[0] & 63; for (int i = 0; i < 4; ++i) if ((s[i] & 63) != a || (m[i] & 63) != b || ((h[i] & 15) | (s[i] >> 6) << 4) != a || ((h[i] >> 4) | (m[i] >> 6) << 4) != b) return {}; return std::pair{a, b};
}
inline bool packPlain(std::span<const u8> src, usize cols, std::optional<std::pair<u8, u8>> steps, std::span<u8> o) {
    constexpr u64 EVEN = 0x000F000F000F000Full; const usize rb = cols / 256 * 144, rows = src.size() / rb, head = ceilDiv(cols, steps ? 1024 : 512);
    for (usize r = 0; r < rows; ++r) for (usize b = 0; b < cols / 256; ++b) {
        const u8* x = src.data() + r * rb + b * 144; if (x[0] == 0 && (x[1] & 127) == 0) return false; const auto s = plainSteps(x); if (!s || (steps && *s != *steps)) return false;
        if (steps) std::memcpy(&o[(b / 4 * 64 + r) * 16 + b % 4 * 4], x, 4); else { std::array<u16, 2> h; std::memcpy(h.data(), x, 4); const std::array<float, 2> k{half(h[0]) * static_cast<float>(s->first), half(h[1]) * static_cast<float>(s->second)}; if (k[0] == 0) return false; std::memcpy(&o[(b / 2 * 64 + r) * 16 + b % 2 * 8], k.data(), 8); }
        for (usize k = 0; k < 8; ++k) { std::array<u32, 4> c; for (usize i = 0; i < 4; ++i) { u64 v; std::memcpy(&v, x + 16 + k / 2 * 32 + i * 8, 8); v >>= k % 2 * 4; c[i] = static_cast<u32>(_pext_u64(v, EVEN) | _pext_u64(v >> 8, EVEN) << 16); } std::memcpy(&o[((head + b * 8 + k) * 64 + r) * 16], c.data(), 16); }
    }
    return true;
}

class Muse final : public Model {
public:
    struct Options { usize ctx = 8192, batch = 512, layers = ~usize{0}; std::string draft; bool exact = false; usize seats = 1; std::string eyes; usize squares = 0; };

    Muse(Gguf file, Options o, const std::function<void(usize, usize)>& progress) : g(std::move(file)), ctx_(roundUp(o.ctx, 256)), ub_(roundUp(std::clamp<usize>(o.batch, 32, 512), 16)), exact_(o.exact), seats_(std::max<usize>(o.seats, 1)), kept_(seats_) {
        const auto n = [&](const char* k) { return g.num(std::format("muse-glimmer.{}", k)); }; ensure(g.text("general.architecture") == "muse-glimmer", "a Muse Glimmer file expected (muse-glimmer architecture)");
        ensure(n("embedding_length") == D && n("attention.head_count") == HEADS && n("attention.head_count_kv") == KEYS && n("attention.key_length") == HEAD && n("attention.value_length") == HEAD && n("feed_forward_length") == UNITS && n("attention.sliding_window") == WINDOW && std::abs(g.real("muse-glimmer.attention.layer_norm_rms_epsilon") - 1e-5) < 1e-8, "dimensions other than those of Muse Glimmer 30B");
        const usize all = n("block_count"), count = std::min(all, o.layers); auto& p = plan_; p = {.architecture = "muse-glimmer", .title = g.text("general.name"), .width = D, .words = g.t("output.weight").rows(), .blocks = count, .context = ctx_, .heads = HEADS, .streams = 1, .probes = "norms,timings,words,choices,units,latent,path,attention"};
        scale_ = static_cast<float>(g.real("muse-glimmer.logit_scale")); cap_ = static_cast<float>(g.real("muse-glimmer.final_logit_softcapping"));
        usize need = 0; for (const auto& [k, t] : g.tensors) if (!k.starts_with("token_embd")) if (!k.starts_with("blk.") || std::stoul(k.substr(4)) < count) need += t.rowBytes() * t.rows(); const usize room = gpu.freeVram(); ensure(need + (usize{2} << 30) < room, "{:.1f} GB of weights, {:.1f} GB free on the GPU: close what else uses it", static_cast<double>(need) / 1e9, static_cast<double>(room) / 1e9);
        if (!o.eyes.empty()) eyes_.emplace(gpu, o.eyes, D, o.squares, IMAGE); head_ = one(g, "output.weight"); gain_ = vec(g, "output_norm.weight", D); ends_ = g.all("output_norm.weight");
        for (usize i = 0; i < count; ++i) { progress(i, count); blocks_.push_back(loadBlock(i)); p.writes.push_back({i, Part::Attention, 2 * i}); p.writes.push_back({i, Part::Dense, 2 * i + 1}); p.units.push_back(u(UNITS)); }
        progress(count, count); allocate(); if (!o.draft.empty()) loadDraft(o.draft); for (usize k = seats_; k-- > 0;) { seat(k); reset(); } warm();
    }
    const Plan& plan() const override { return plan_; }
    usize context() const override { return ctx_; }
    usize batch() const override { return exact_ ? FEW : ub_; }
    Album* album() override { return eyes_ ? &eyes_->album : nullptr; }
    void reset() override { pos = 0; held_.reset(); last_ = own(b_.last); }

    std::span<const float> step(std::span<const u32> tokens, usize nlog, Profile* prof = nullptr) override {
        const usize t = tokens.size(); ensure(t >= 1 && t <= ub_ && nlog <= std::min(t, FEW), "batch of {} tokens", t); ensure(pos + t <= ctx_, "context full ({} tokens)", ctx_); ensure(std::ranges::all_of(tokens, [&](u32 k) { return k < plan_.words || (eyes_ && isPicture(k)); }), "token outside the vocabulary"); if (eyes_) eyes_->look(tokens, false);
        const bool wide = t > FEW; watched_ = levels_.any() ? (spec_ ? 0 : t - 1) : ~usize{0}; prof_ = prof; if (levels_.timings && !prof) { times_.clear(); prof_ = &times_; } fetch(tokens, reinterpret_cast<float*>(b_.st.map), true); base_ = pos; usize points = 0; const auto next = [&](usize i) -> const Buf& { return i < blocks_.size() ? blocks_[i].in : gain_; };
        phase("state", {read(b_.st.addr, next(0), b_.low.addr, t)}); capture(points, t);
        for (usize i = 0; i < blocks_.size(); ++i) {
            const auto& l = blocks_[i]; attend(l, i, t);
            phase("state", {add(b_.y.addr, cuts(t), l.inAfter, b_.st.addr, l.mid, b_.low.addr, t)}); capture(points, t);
            phase("dense", {mul(l.open, b_.low.addr, D, b_.y.addr, 2 * UNITS, t, cuts(t)), mul(l.up, b_.low.addr, D, b_.y.addr + UNITS * 4, 2 * UNITS, t, cuts(t))});
            phase("dense glu", {{pipe("glu", {cuts(t)}), Pc().p(b_.y.addr).p(b_.hidden.addr).u(u(UNITS)).u(1), u(UNITS / 64), u(t)}}); if (levels_.units == static_cast<int>(i) && watched_ != ~usize{0}) beside_.push_back(copy(b_.hidden.addr + watched_ * UNITS * 2, b_.units.addr, UNITS / 2));
            phase("dense down", {mul(l.down, b_.hidden.addr, UNITS, b_.y.addr, D, t, cuts(t))});
            phase("state", {add(b_.y.addr, cuts(t), l.midAfter, b_.st.addr, next(i + 1), b_.low.addr, t)});
            if (i == steerBlock_) { phase("streams", {{pipe("steer", {u(D / 4)}), Pc().p(b_.st.addr).p(steer_.addr).f(std::span(&steerStrength_, 1)), u(t), 1}}); phase("state", {read(b_.st.addr, next(i + 1), b_.low.addr, t)}); }
            capture(points, t); if (levels_.latent == static_cast<int>(i)) beside_.push_back(copy(b_.st.addr, b_.lat.addr, t * D)); if (levels_.norms) beside_.push_back({pipe("probe_norm", {1, u(D)}), Pc().p(b_.st.addr).p(b_.norms.addr + i * ub_ * 8), u(t), 1});
            if (wide && i % 8 == 7) submit();
        }
        const usize keep = std::max<usize>(nlog, 1); last_ = b_.low.addr + (t - 1) * D * 2; hid_ = b_.low.addr + (t - keep) * D * 2; Phase end; if (nlog) end.push_back(mul(head_, hid_, D, b_.raw.addr, plan_.words, nlog)); if (draft_) end.push_back(mul(draft_->join, draft_->states.addr, draft_->taps.size() * D, draft_->fused.addr, D, t)); if (!end.empty()) phase("head", std::move(end));
        Phase after; if (nlog) after.push_back(spread(b_.raw.addr, b_.logits.addr, nlog * plan_.words)); if (draft_) after.push_back(read(draft_->fused.addr, draft_->joinGain, draft_->y.addr + ub_ * DROW * 4, t)); if (!after.empty()) phase("head", std::move(after)); if (draft_) inform(t);
        if (watched_ != ~usize{0}) states(points, t); phase("copy", {copy(last_, own(b_.last), D / 2)}); last_ = own(b_.last); submit(); if (watched_ != ~usize{0}) publish(tokens, points); pos += t; return b_.logits.floats(nlog * plan_.words);
    }
    void expect(std::span<const u32> tokens) override { if (eyes_) eyes_->look(tokens, true); }
    std::span<const float> again() override { ensure(pos > 0, "nothing read yet"); prof_ = nullptr; phase("head", {mul(head_, last_, D, b_.raw.addr, plan_.words, 1)}); phase("head", {spread(b_.raw.addr, b_.logits.addr, plan_.words)}); submit(); return b_.logits.floats(plan_.words); }
    std::span<const float> logitsOf(usize i) const override { return b_.logits.floats((i + 1) * plan_.words).subspan(i * plan_.words); }
    void snapshot(usize k, std::optional<usize> restore) override {
        ensure(k < SNAPS, "snapshot {}", k); const u64 now = own(b_.last), then = now + (1 + k) * D * 2; prof_ = nullptr; phase("copy", {restore ? copy(then, now, D / 2) : copy(last_, then, D / 2)}); submit(); if (restore) { pos = *restore; last_ = now; }
    }
    usize seats() const override { return seats_; }
    void seat(usize k) override { ensure(k < seats_, "conversation {}", k); if (k == seat_) return; kept_[seat_] = {pos, last_}; seat_ = k; pos = kept_[k].pos; last_ = own(b_.last); }
    void adopt(usize from, usize k, usize n) override {
        ensure(from < seats_ && from != seat_ && k < SNAPS && n <= ctx_, "snapshot {} of conversation {}", k, from); constexpr usize LOT = usize{4} << 20; Phase v;
        const auto c = [&](const Buf& b, usize off, usize size) { const usize part = b.size / seats_; for (usize i = off; i < off + size; i += LOT) v.push_back(copy(b.addr + from * part + i, b.addr + seat_ * part + i, std::min(LOT, off + size - i) / 4)); }; const auto cache = [&](const Buf& b, usize heads) { for (usize h = 0; h < heads; ++h) c(b, h * rows() * HEAD * 2, n * HEAD * 2); };
        for (const auto& b : blocks_) { cache(b.keys, KEYS); cache(b.values, KEYS); } if (draft_) for (const auto& b : draft_->blocks) { cache(b.keys, DKEYS); cache(b.values, DKEYS); } c(b_.last, (1 + k) * D * 2, D * 2); prof_ = nullptr; phase("copy", std::move(v)); submit();
    }

    usize drafts() const override { return draft_ ? FEW - 1 : 0; }
    bool paced() const override { return true; }
    std::vector<u32> spec(u32 next, usize nd, Profile* prof = nullptr) override {
        prof_ = prof; std::vector<u32> all{next}; if (pos + FEW <= ctx_) for (const u32 k : drafted(next, nd)) all.push_back(k); spec_ = true; step(all, all.size(), prof); spec_ = false; all.erase(all.begin()); return all;
    }
    void follow(std::span<const float> seen) {
        ensure(draft_.has_value(), "no draft layers"); auto& d = *draft_; const usize wide = d.taps.size() * D, n = seen.size() / wide; for (usize i = 0; i < n; i += ub_) {
            const usize t = std::min(ub_, n - i); std::vector<u16> v(t * wide); for (usize k = 0; k < v.size(); ++k) v[k] = toHalf(seen[i * wide + k]); d.states.write(0, bytesOf(v));
            phase("head", {mul(d.join, d.states.addr, wide, d.fused.addr, D, t)}); phase("head", {read(d.fused.addr, d.joinGain, d.y.addr + ub_ * DROW * 4, t)}); inform(t); submit(); pos += t;
        }
    }
    std::vector<u32> guess(u32 next, usize nd) { return drafted(next, nd); }
    void accept(std::span<const u32> drafts, usize a) override {
        const usize kept = a + 1; ensure(kept <= drafts.size() + 1, "{} drafts accepted", a); pos = base_ + kept; last_ = hid_ + a * D * 2;
        if (held_) { held_->accepted = kept; const std::scoped_lock l(reading_); held_->seq = ++seq_; if (frames_.size() >= 16) { frames_.pop_front(); ++lost_; } frames_.push_back(std::move(*held_)); held_.reset(); }
    }

    void look(const ProbeLevels& v) override {
        const std::scoped_lock l(reading_); levels_ = v; levels_.routes = levels_.pushes = false; levels_.gdp = levels_.indexer = levels_.flows = -1; frames_.clear(); held_.reset(); const int n = static_cast<int>(blocks_.size()); for (int* b : {&levels_.units, &levels_.latent, &levels_.threads}) if (*b >= n) *b = -1; if (levels_.any() && !b_.points.buf) probes();
    }
    bool frame(Frame& f) override { const std::scoped_lock l(reading_); if (frames_.empty()) return false; f = std::move(frames_.front()); frames_.pop_front(); return true; }
    u64 published() const override { return seq_; }
    u64 lostFrames() override { const std::scoped_lock l(reading_); return lost_; }
    void steer(usize block, std::span<const float> v, float strength) override { ensure(block < blocks_.size() && v.size() == D, "steering"); if (!steer_.buf) steer_ = gpu.alloc(D * 4, Kind::Vram); steer_.write(0, bytesOf(v)); steerBlock_ = block; steerStrength_ = strength; ++steerId_; }
    void straight() override { if (steerBlock_ != ~usize{0}) { steerBlock_ = ~usize{0}; steerStrength_ = 0; ++steerId_; } }
    u64 steering() const override { return steerId_; }
    std::string device() const override { return gpu.name; }
    double gib() const override { return static_cast<double>(gpu.used) / (1ull << 30); }
    std::string formats() const override { return plain_ == matrices_ ? "as in the file, one step per 256 weights" : std::format("as in the file; {} matrices of {} with one step per 256 weights", plain_, matrices_); }
    std::vector<float> wordVector(u32 id) const override { return g.rows(g.t("output.weight"), id, 1); }

    Gpu gpu; Gguf g;

private:
    static constexpr u32 IMAGE = 200092;
    struct Buffers { Buf st, low, y, q, parts, on, hidden, raw, logits, last, turn, points, plow, scores, best, path, norms, lat, units, seen, choice; };
    std::optional<Eyes> eyes_; Plan plan_; usize ctx_, ub_; bool exact_; usize seats_, seat_ = 0; std::vector<MuseSeat> kept_; std::vector<MuseBlock> blocks_; MuseWeights head_; Buf gain_; std::vector<float> ends_; std::optional<MuseDraft> draft_; Buffers b_; float scale_ = 1, cap_ = 20; usize base_ = 0; u64 last_ = 0, hid_ = 0; usize plain_ = 0, matrices_ = 0;
    Buf steer_; usize steerBlock_ = ~usize{0}; float steerStrength_ = 0; u64 steerId_ = 0; std::map<std::pair<std::string, std::vector<u32>>, VkPipeline> pipes_;
    Phases ph_; Phase beside_; std::vector<std::string_view> labels_; Profile* prof_ = nullptr; Profile times_; bool spec_ = false; usize watched_ = ~usize{0}, seenFrom_ = 0, seenMany_ = 0; ProbeLevels levels_; std::optional<Frame> held_; std::mutex reading_; std::deque<Frame> frames_; u64 seq_ = 0, lost_ = 0;

    // --- loading ---------------------------------------------------------------------------------------------------------
    usize rows() const { return ctx_ + 64; }
    Buf each(usize bytes) { return gpu.alloc(seats_ * roundUp(bytes, 256), Kind::Vram); }
    u64 own(const Buf& b) const { return b.addr + b.size / seats_ * seat_; }
    Buf vec(const Gguf& from, const std::string& n, usize size) { const auto d = from.all(n); ensure(d.size() == size, "{}: {} values", n, d.size()); const auto b = gpu.alloc(size * 4, Kind::Vram); b.write(0, bytesOf(d)); return b; }
    MuseWeights one(const Gguf& from, const std::string& n) {
        const auto& f = from.t(n); const usize rows = f.rows(), cols = f.cols(), rb = f.rowBytes(), tiles = ceilDiv(rows, 64); ++matrices_; const auto fill = [&](const Buf& to, usize tile, auto&& pack) { std::atomic<bool> good = true; parallelFor(ceilDiv(tiles, 16), [&](usize c) { if (!good) return; const usize r0 = c * 1024, r1 = std::min(rows, r0 + 1024); std::vector<u8> b((r1 - r0) * rb); from.readAt(f, r0 * rb, b); for (usize r = r0; r < r1; r += 64) { const auto v = pack(std::span<const u8>(b).subspan((r - r0) * rb, std::min<usize>(64, r1 - r) * rb)); if (v.empty()) { good = false; return; } to.write(r / 64 * tile, v); } }); return good.load(); };
        if (f.ty == Ty::Q4_K && cols % 256 == 0) {
            std::vector<u8> x(std::min<usize>(rows, 64) * rb); from.readAt(f, 0, x); auto s = plainSteps(x.data()); bool all = s.has_value(), same = all; for (usize b = 0; all && b < x.size(); b += 144) { const auto y = plainSteps(&x[b]); all = y.has_value(); same = same && y == s; }
            for (const bool own : {false, true}) if (all && (own || same)) {
                const usize tile = plainTile(cols, own); if (own) s.reset(); MuseWeights m{gpu.alloc(tile * roundUp(tiles, 2), Kind::Vram), rows, cols, 12, true, own, s ? std::array<float, 2>{static_cast<float>(s->first), static_cast<float>(s->second)} : std::array<float, 2>{}}; if (fill(m.w, tile, [&](std::span<const u8> b) { std::vector<u8> o(tile); if (!packPlain(b, cols, s, o)) o.clear(); return o; })) { ++plain_; return m; } gpu.release(m.w);
            }
        }
        const usize tile = rawTile(f.ty, cols); MuseWeights m{gpu.alloc(tile * roundUp(tiles, 2), Kind::Vram), rows, cols, rawFormat(f.ty)}; fill(m.w, tile, [&](std::span<const u8> b) { return packRaw(f.ty, b, cols); }); return m;
    }
    MuseBlock loadBlock(usize i) {
        const auto n = [i](const char* s) { return std::format("blk.{}.{}.weight", i, s); }; const auto v = [&](const char* s, usize size) { return vec(g, n(s), size); }; const auto m = [&](const char* s) { return one(g, n(s)); }; const usize cache = KEYS * rows() * HEAD * 2;
        return {v("attn_norm", D), v("post_attention_norm", D), v("ffn_norm", D), v("post_ffw_norm", D), v("attn_q_norm", HEAD), v("attn_k_norm", HEAD), each(cache), each(cache), m("attn_q"), m("attn_k"), m("attn_v"), m("attn_gate"), m("attn_output"), m("ffn_gate"), m("ffn_up"), m("ffn_down")};
    }
    void loadDraft(const std::string& path) {
        const auto f = Gguf::open(path); const auto n = [&](const char* k) { return f.num(std::format("dflash.{}", k)); }; ensure(f.text("general.architecture") == "dflash" && f.has("selector_hidden.weight"), "{}: the draft layers of Muse Glimmer expected (dflash, with a selector)", path);
        ensure(n("embedding_length") == D && n("feed_forward_length") == UNITS && n("attention.head_count") == HEADS && n("attention.head_count_kv") == DKEYS && n("attention.key_length") == HEAD && n("block_size") == FEW && n("conv_kernel_size") == 2 && n("conv_group_size") == 16 && n("selector_rank") == RANK && n("selector_top_k") == BEST && n("attention.sliding_window") == WINDOW && f.real("dflash.rope.freq_base") == g.real("muse-glimmer.rope.freq_base_swa"), "{}: dimensions other than those of the draft layers of Muse Glimmer 30B", path);
        MuseDraft d; for (const auto& x : *f.get("dflash.target_layers")->a()) d.taps.push_back(x.u().value()); ensure(d.taps.size() * D == f.t("fc.weight").cols(), "{}: {} places read", path, d.taps.size()); d.join = one(f, "fc.weight"); d.joinGain = vec(f, "enc.output_norm.weight", D); d.gain = vec(f, "output_norm.weight", D); d.gate = one(f, "selector_hidden.weight"); if (f.get("dflash.logit_scale")) d.scale = static_cast<float>(f.real("dflash.logit_scale")); if (f.get("dflash.final_logit_softcapping")) d.cap = static_cast<float>(f.real("dflash.final_logit_softcapping"));
        const auto table = [&](const char* k) { const auto& t = f.t(k); ensure(t.ty == Ty::Bf16 && t.cols() == RANK && t.rows() == plan_.words, "{}: {}", path, k); std::vector<u16> v(t.rows() * RANK); f.readAt(t, 0, {reinterpret_cast<u8*>(v.data()), v.size() * 2}); return v; }; d.before = table("selector_predecessor.weight"); d.after = table("selector_successor.weight"); const usize cache = DKEYS * rows() * HEAD * 2;
        for (usize i = 0; i < n("block_count"); ++i) { const auto k = [i](const char* s) { return std::format("blk.{}.{}", i, s); }; const auto m = [&](const char* s) { return one(f, k(s)); }; d.blocks.push_back({vec(f, k("attn_norm.weight"), D), vec(f, k("ffn_norm.weight"), D), vec(f, k("attn_q_norm.weight"), HEAD), vec(f, k("attn_k_norm.weight"), HEAD), vec(f, k("attn_conv_base"), 4 * D), vec(f, k("ffn_conv_base"), 4 * D), each(cache), each(cache), m("attn_q.weight"), m("attn_k.weight"), m("attn_v.weight"), m("attn_output.weight"), m("ffn_gate.weight"), m("ffn_up.weight"), m("ffn_down.weight"), m("attn_conv_proj.weight"), m("ffn_conv_proj.weight")}); }
        d.states = gpu.alloc(ub_ * d.taps.size() * D * 2, Kind::Vram); d.fused = gpu.alloc(ub_ * D * 4, Kind::Vram); d.y = gpu.alloc(ub_ * (DROW * 4 + D * 2) + ub_ * d.blocks.size() * 2 * DSIDE * 4, Kind::Vram); d.st = gpu.alloc(FEW * D * 4, Kind::Vram); d.own = gpu.alloc(FEW * OWN * 4, Kind::Vram); d.best = gpu.alloc(FEW * groups() * BEST * 8, Kind::Host); d.gates = gpu.alloc(FEW * RANK * 4, Kind::Host);
        d.blank.resize(D); const u32 mask = u(f.num("tokenizer.ggml.mask_token_id")); fetch({&mask, 1}, d.blank.data(), false); draft_ = std::move(d);
    }
    void allocate() {
        const auto v = [&](usize bytes) { return gpu.alloc(ub_ * bytes, Kind::Vram); }; auto& b = b_; b.st = v(D * 4); b.low = v(D * 2); b.y = v(2 * UNITS * 4); b.q = v(ASK * 2); b.on = v(ASK * 2); b.hidden = v(UNITS * 2); b.parts = gpu.alloc(std::max(ub_ * WIDEST, FEW * MOST) * HEADS * 132 * 4, Kind::Vram); b.raw = gpu.alloc(FEW * plan_.words * 4, Kind::Vram); b.logits = gpu.alloc(FEW * plan_.words * 4, Kind::Host); b.last = each((1 + SNAPS) * D * 2);
        const double base = g.real("muse-glimmer.rope.freq_base_swa"); std::vector<float> turn((ctx_ + FEW) * 128); parallelFor(ctx_ + FEW, [&](usize p) { for (usize i = 0; i < 64; ++i) { const double a = static_cast<double>(p) / std::pow(base, static_cast<double>(i) / 64); turn[p * 128 + i] = static_cast<float>(std::cos(a)); turn[p * 128 + 64 + i] = static_cast<float>(std::sin(a)); } }); b.turn = gpu.alloc(turn.size() * 4, Kind::Vram); b.turn.write(0, bytesOf(turn));
    }
    usize padded() const { return roundUp(plan_.words, 4096); }
    void probes() {
        const usize n = plan_.points(), m = plan_.blocks + FEW; auto& b = b_; b.points = gpu.alloc(n * D * 4, Kind::Vram); b.path = gpu.alloc(n * D * 4, Kind::Host); b.plow = gpu.alloc(roundUp(n, 16) * D * 2, Kind::Vram); b.norms = gpu.alloc(plan_.blocks * ub_ * 8, Kind::Host); b.lat = gpu.alloc(ub_ * D * 4, Kind::Host); b.units = gpu.alloc(UNITS * 2, Kind::Host); b.seen = gpu.alloc(HEADS * rows() * 4, Kind::Host);
        b.choice = gpu.alloc(roundUp(m, 16) * padded() * 4, Kind::Vram); b.scores = gpu.alloc(roundUp(m, 16) * padded() * 4, Kind::Vram); const std::vector<float> none(padded() - plan_.words, -1e30f); for (usize i = 0; i < roundUp(m, 16); ++i) b.choice.write((i * padded() + plan_.words) * 4, bytesOf(none)); b.best = gpu.alloc(m * Frame::LENS * 8, Kind::Host);
    }

    // --- commands --------------------------------------------------------------------------------------------------------
    static constexpr usize PART = 256, MOST = 32, WIDER = 1024, WIDEST = 4;
    VkPipeline pipe(const std::string& n, std::initializer_list<u32> spec, u32 lanes = 64) { auto& p = pipes_[{n, spec}]; if (!p) p = gpu.pipe(haloSpirv(n), spec, lanes); return p; }
    Cmd copy(u64 a, u64 b, usize n) { return {pipe("copy", {}), Pc().p(a).p(b), u(ceilDiv(n, 64)), 1}; }
    Cmd mul(const MuseWeights& m, u64 x, usize xs, u64 y, usize ys, usize t, u32 cut = 1) {
        const bool few = t <= FEW && m.plain && m.rows % 32 == 0, turn = t > FEW && m.cols > 5120; const u32 a = few ? cut : u(ceilDiv(t, 128)), b = u(ceilDiv(m.rows, few ? 32 : 128)); ensure(few || cut == 1, "a product cut for nothing"); Pc pc = Pc().p(m.w.addr).p(x).p(y).u(u(m.rows)).u(u(t)).u(u(xs)).u(u(ys)); if (m.plain) pc = std::move(pc).f(m.unit);
        return {m.plain ? few ? pipe("muse_mul_few", {u(m.cols), m.own, cut}, 32) : pipe("muse_mul", {u(m.cols), turn, m.own}, 32) : pipe("qwen_gemm", {m.fmt, u(m.cols), 0, 1, turn}, 32), pc, turn ? b : a, turn ? a : b};
    }
    u32 cuts(usize t) const { return t <= FEW && plain_ == matrices_ ? 2 : 1; }
    static constexpr float EPS = 1e-5f;
    Cmd add(u64 y, u32 cut, const Buf& gain, u64 st, const Buf& next, u64 low, usize t) { return {pipe("muse_add", {u(D), 1, cut}), Pc().p(y).p(gain.addr).p(st).p(next.addr).p(low).f(std::span(&EPS, 1)), u(t), 1}; }
    Cmd read(u64 st, const Buf& next, u64 low, usize t) { return {pipe("muse_add", {u(D), 0}), Pc().p(0).p(0).p(st).p(next.addr).p(low).f(std::span(&EPS, 1)), u(t), 1}; }
    Cmd spread(u64 x, u64 y, usize n) { return spread(x, y, n, scale_, cap_); }
    Cmd spread(u64 x, u64 y, usize n, float scale, float cap) { const std::array<float, 2> k{scale, cap}; return {pipe("muse_logits", {}), Pc().p(x).p(y).u(u(n)).f(k), u(ceilDiv(n, 4096)), 1}; }
    void phase(std::string_view label, Phase&& p) { for (auto& c : beside_) p.push_back(std::move(c)); beside_.clear(); ph_.push_back(std::move(p)); labels_.push_back(label); }
    void submit() { if (!beside_.empty()) phase("probes", {}); const auto us = gpu.run(ph_, prof_ != nullptr); if (prof_) for (usize i = 0; i < us.size(); ++i) (*prof_)[labels_[i]] += us[i]; ph_.clear(); labels_.clear(); }

    void attend(const MuseBlock& l, usize i, usize t) {
        const bool all = i % 4 == 3, wide = t > FEW; const usize n = pos + t, seen = all ? n : std::min(n, WINDOW), least = wide ? WIDER : PART, most = wide ? WIDEST : MOST, parts = seen > least * most ? most : ceilDiv(seen, least); const u64 y = b_.y.addr, x = b_.low.addr; const u32 window = all ? ~0u : u(WINDOW);
        const u32 cut = cuts(t); Phase in{mul(l.q, x, D, y, ROW, t, cut), mul(l.gate, x, D, y + GATE * 4, ROW, t, cut), mul(l.k, x, D, y + ASK * 4, ROW, t, cut), mul(l.v, x, D, y + (ASK + SIDE) * 4, ROW, t, cut)}; if (draft_) for (usize k = 0; k < draft_->taps.size(); ++k) if (draft_->taps[k] == i) in.push_back({pipe("muse_tap", {u(D)}), Pc().p(b_.st.addr).p(draft_->states.addr + k * D * 2).u(u(draft_->taps.size())), u(t), 1}); phase("attention in", std::move(in));
        phase("attention", {{pipe("muse_attention_in", {u(HEADS), u(KEYS), all ? 0u : 1u, cut}, 32), Pc().p(y).p(l.qn.addr).p(l.kn.addr).p(b_.turn.addr).p(b_.q.addr).p(own(l.keys)).p(own(l.values)).u(u(pos)).u(u(ROW)).u(u(rows())), u(HEADS + 2 * KEYS), u(t)}});
        if (watched_ != ~usize{0} && levels_.threads == static_cast<int>(i)) { const usize last = pos + watched_ + 1; seenMany_ = all ? last : std::min(last, WINDOW); seenFrom_ = last - seenMany_; beside_.push_back({pipe("muse_scores", {}), Pc().p(b_.q.addr + watched_ * ASK * 2).p(own(l.keys)).p(b_.seen.addr).u(u(seenFrom_)).u(u(seenMany_)).u(u(rows())).u(u(rows())), u(HEADS), u(ceilDiv(seenMany_, 64))}); }
        phase("attention", {{pipe("muse_attention", {}, 32), Pc().p(b_.q.addr).p(own(l.keys)).p(own(l.values)).p(b_.parts.addr).u(u(pos)).u(u(rows())).u(window).u(u(parts)).u(u(least)).u(u(most)), u(KEYS), u(t * parts)}});
        phase("attention", {{pipe("muse_attention_join", {u(GATE), cut}, 32), Pc().p(b_.parts.addr).p(y).p(b_.on.addr).u(u(ROW)).u(u(parts)), u(HEADS), u(t)}}); phase("attention out", {mul(l.out, b_.on.addr, ASK, y, D, t, cuts(t))});
    }

    void warm() { const std::vector<u32> k(32, 0); for (const usize t : {usize{1}, FEW, usize{32}}) step(std::span(k).first(t), std::min(t, FEW)); if (draft_) { spec(0, FEW - 1); accept({}, 0); } reset(); }
    void fetch(std::span<const u32> tokens, float* to, bool unit) const {
        const auto& e = g.t("token_embd.weight"); std::vector<u64> rows(tokens.size()); std::ranges::transform(tokens, rows.begin(), [&](u32 k) { return eyes_ ? eyes_->known(k) : k; });
        g.scattered(e, rows, [&](usize i, const u8* p) { std::vector<float> v(D); if (isPicture(tokens[i])) eyes_->put(tokens[i], v.data()); else decode(e.ty, p, D, v.data()); if (unit) { double s = 0; for (const float x : v) s += static_cast<double>(x) * x; const auto k = static_cast<float>(1 / std::sqrt(s / D + EPS)); for (float& x : v) x *= k; } std::memcpy(to + i * D, v.data(), D * 4); });
    }

    // --- drafts ----------------------------------------------------------------------------------------------------------
    usize groups() const { return ceilDiv(plan_.words, 4096); }
    void inform(usize t) {
        auto& d = *draft_; const u64 x = d.y.addr + ub_ * DROW * 4, y = x + ub_ * D * 2; const usize wide = d.blocks.size() * 2 * DSIDE; Phase in, put; for (usize i = 0; i < d.blocks.size(); ++i) { const auto& l = d.blocks[i]; const u64 at = y + i * 2 * DSIDE * 4; in.push_back(mul(l.k, x, D, at, wide, t)); in.push_back(mul(l.v, x, D, at + DSIDE * 4, wide, t)); put.push_back(places(l, at, 0, wide, t)); } phase("draft", std::move(in)); phase("draft", std::move(put));
    }
    Cmd places(const MuseDraftBlock& l, u64 y, usize heads, usize ys, usize t) { return {pipe("muse_attention_in", {u(heads), u(DKEYS), 2}, 32), Pc().p(y).p(l.qn.addr).p(l.kn.addr).p(b_.turn.addr).p(b_.q.addr).p(own(l.keys)).p(own(l.values)).u(u(pos)).u(u(ys)).u(u(rows())), u(heads + 2 * DKEYS), u(t)}; }
    std::vector<u32> drafted(u32 next, usize nd) {
        auto& d = *draft_; std::vector<float> first(D); fetch({&next, 1}, first.data(), false); d.st.write(0, bytesOf(first)); for (usize i = 1; i < FEW; ++i) d.st.write(i * D * 4, bytesOf(d.blank)); const u64 low = b_.low.addr, x = b_.on.addr + roundUp(ub_ * ASK * 2, 256) - FEW * D * 2, y = d.y.addr, st = d.st.addr; const usize seen = std::min(pos + FEW, WINDOW + FEW - 1), parts = ceilDiv(seen, PART);
        const auto mixed = [&](const Buf& gain, const MuseWeights& own, const Buf& base) { phase("draft", {read(st, gain, low, FEW)}); phase("draft", {mul(own, low, D, d.own.addr, OWN, FEW)}); phase("draft", {{pipe("muse_conv_in", {u(D)}), Pc().p(low).p(base.addr).p(d.own.addr).p(x), u(FEW), 1}}); }; const auto joins = [&](const Buf& base) { phase("draft", {{pipe("muse_conv_out", {u(D)}), Pc().p(y).p(base.addr).p(d.own.addr).p(st), u(FEW), 1}}); };
        for (const auto& l : d.blocks) {
            mixed(l.in, l.own, l.base); phase("draft", {mul(l.q, x, D, y, DROW, FEW), mul(l.k, x, D, y + ASK * 4, DROW, FEW), mul(l.v, x, D, y + (ASK + DSIDE) * 4, DROW, FEW)}); phase("draft", {places(l, y, HEADS, DROW, FEW)});
            phase("draft", {{pipe("muse_attention_draft", {}, 32), Pc().p(b_.q.addr).p(own(l.keys)).p(own(l.values)).p(b_.parts.addr).u(u(pos)).u(u(rows())).u(u(WINDOW)).u(u(parts)).u(u(PART)).u(u(MOST)), u(HEADS), u(parts)}});
            phase("draft", {{pipe("muse_attention_join", {0}, 32), Pc().p(b_.parts.addr).p(0).p(b_.on.addr).u(0).u(u(parts)), u(HEADS), u(FEW)}}); phase("draft", {mul(l.out, b_.on.addr, ASK, y, D, FEW)}); joins(l.base);
            mixed(l.mid, l.midOwn, l.midBase); phase("draft", {mul(l.open, x, D, b_.y.addr, 2 * UNITS, FEW), mul(l.up, x, D, b_.y.addr + UNITS * 4, 2 * UNITS, FEW)}); phase("draft", {{pipe("glu", {1}), Pc().p(b_.y.addr).p(b_.hidden.addr).u(u(UNITS)).u(1), u(UNITS / 64), u(FEW)}}); phase("draft", {mul(l.down, b_.hidden.addr, UNITS, y, D, FEW)}); joins(l.midBase);
        }
        phase("draft", {read(st, d.gain, low, FEW)}); phase("draft", {mul(head_, low, D, b_.raw.addr, plan_.words, FEW), mul(d.gate, low, D, d.gates.addr, RANK, FEW)}); if (d.scale != 1 || d.cap > 0) phase("draft", {spread(b_.raw.addr, b_.raw.addr, FEW * plan_.words, d.scale, d.cap > 0 ? d.cap : 1e9f)}); phase("draft", {{pipe("muse_top", {}), Pc().p(b_.raw.addr).p(d.best.addr).u(u(plan_.words)).u(u(groups())), u(groups()), u(FEW)}}); submit();
        struct Word { u32 id; float score; }; const auto* best = reinterpret_cast<const Word*>(d.best.map); const auto gates = d.gates.floats(FEW * RANK); const auto value = [](const std::vector<u16>& t, u32 k, usize i) { return std::bit_cast<float>(static_cast<u32>(t[k * RANK + i]) << 16); }; std::vector<u32> o; u32 before = next;
        for (usize i = 1; i <= nd && i < FEW; ++i) {
            std::vector<Word> v(best + i * groups() * BEST, best + (i + 1) * groups() * BEST); std::ranges::partial_sort(v, v.begin() + BEST, std::greater{}, &Word::score); std::array<float, RANK> way; for (usize k = 0; k < RANK; ++k) way[k] = value(d.before, before, k) * gates[i * RANK + k];
            float top = -1e38f; u32 word = ~0u; for (usize c = 0; c < BEST; ++c) { if (v[c].id >= plan_.words) continue; float s = v[c].score; for (usize k = 0; k < RANK; ++k) s += value(d.after, v[c].id, k) * way[k]; if (s > top) { top = s; word = v[c].id; } } if (word == ~0u) break; o.push_back(word); before = word;
        }
        return o;
    }

    // --- probes ----------------------------------------------------------------------------------------------------------
    void capture(usize& points, usize) { if (watched_ != ~usize{0}) beside_.push_back(copy(b_.st.addr + watched_ * D * 4, b_.points.addr + points++ * D * 4, D)); }
    void states(usize points, usize t) {
        if (!beside_.empty()) phase("probes", {}); phase("probes", {read(b_.points.addr, gain_, b_.plow.addr, points), copy(b_.points.addr, b_.path.addr, points * D)}); const usize B = plan_.blocks, rows = levels_.choices ? (t <= FEW ? t : 1) : 0, lens = levels_.lens ? B : 0; if (rows + lens == 0) return; Phase v; const usize P = padded();
        if (lens) v.push_back(mul(head_, b_.plow.addr + 2 * D * 2, 2 * D, b_.choice.addr, P, B)); phase("probes", std::move(v)); if (rows) phase("probes", {mul(head_, b_.low.addr + (t - rows) * D * 2, D, b_.choice.addr + lens * P * 4, P, rows)}); phase("probes", {spread(b_.choice.addr, b_.scores.addr, (lens + rows) * P)}); phase("probes", {{pipe("probe_best", {}), Pc().p(b_.scores.addr).p(b_.best.addr).u(u(P)), u(lens + rows), 1}});
    }
    void reads(std::span<const float> x, float* o) const { double s = 0; for (const float a : x) s += static_cast<double>(a) * a; const auto k = static_cast<float>(1 / std::sqrt(s / D + EPS)); for (usize i = 0; i < D; ++i) o[i] = x[i] * k * ends_[i]; }
    void publish(std::span<const u32> tokens, usize points) {
        Frame f; const usize t = tokens.size(), B = plan_.blocks; const auto& v = levels_; f.pos = pos; f.t = f.accepted = t; f.layers = f.blocks = B; f.width = D; f.heads = HEADS; f.streams = 1; f.speculative = spec_; f.levels = v; f.tokens.assign(tokens.begin(), tokens.end()); if (eyes_) for (u32& k : f.tokens) k = eyes_->known(k); f.lensToken = watched_; if (v.timings && prof_) for (const auto& [k, us] : *prof_) f.info.add(k, us);
        if (v.path) { const auto x = b_.path.floats(points * D); f.path.resize(2 * B * D); for (usize i = 0; i < 2 * B; ++i) reads(x.subspan((i + 1) * D, D), &f.path[i * D]); }
        if (v.latent >= 0) { const auto x = b_.lat.floats(t * D); f.latent.resize(t * D); for (usize i = 0; i < t; ++i) reads(x.subspan(i * D, D), &f.latent[i * D]); f.latentFrom = 0; }
        if (v.norms) { f.norms.resize(B * t * 2); for (usize b = 0; b < B; ++b) std::memcpy(&f.norms[b * t * 2], b_.norms.map + b * ub_ * 8, t * 8); }
        const usize rows = v.choices ? (t <= FEW ? t : 1) : 0; const auto* best = reinterpret_cast<const Unit*>(b_.best.map); usize at = 0; if (v.lens) { f.lens.assign(best, best + B * Frame::LENS); at = B * Frame::LENS; } if (rows) { f.choices.assign(best + at, best + at + rows * Frame::LENS); f.choiceFrom = t - rows; }
        const auto top = [](std::span<const float> x, usize k, auto&& key) { std::vector<u32> o(x.size()); std::iota(o.begin(), o.end(), 0u); k = std::min(k, o.size()); std::ranges::partial_sort(o, o.begin() + static_cast<std::ptrdiff_t>(k), std::greater{}, [&](u32 i) { return key(x[i]); }); o.resize(k); return o; };
        if (v.units >= 0) { std::vector<u16> y(UNITS); std::memcpy(y.data(), b_.units.map, UNITS * 2); std::vector<float> x(UNITS); std::ranges::transform(y, x.begin(), [](u16 k) { return half(k); }); for (const u32 i : top(x, Frame::UNITS, [](float a) { return std::fabs(a); })) f.units.push_back({i, x[i]}); }
        if (v.threads >= 0) for (usize h = 0; h < HEADS; ++h) { const auto s = b_.seen.floats(h * this->rows() + seenMany_).subspan(h * this->rows()); std::vector<float> x(s.begin(), s.end()); const float m = std::ranges::max(x); double z = 0; for (float& a : x) z += a = std::exp(a - m); for (const u32 i : top(x, Frame::THREADS, [](float a) { return a; })) f.threads.push_back({u(seenFrom_) + i, static_cast<float>(x[i] / z), {}}); for (usize i = x.size(); i < Frame::THREADS; ++i) f.threads.push_back({0, 0, {}}); }
        if (spec_) { held_ = std::move(f); return; }
        const std::scoped_lock l(reading_); f.seq = ++seq_; if (frames_.size() >= 16) { frames_.pop_front(); ++lost_; } frames_.push_back(std::move(f));
    }
};

} // namespace halo
