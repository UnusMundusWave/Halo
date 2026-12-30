// Author: UnusMundusWave
//
// Halo — nano: forward pass of NemoChonk-Nano-95B on the GPU.
// The order of the allocations, of the phases and of the commands inside a phase is that of the Rust engine: tests compare the two traces.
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
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module halo.nano;
export import halo.model;
import halo.util;
import halo.gguf;
import halo.quant;
import halo.vk;
import halo.picture;
import halo.sight;

extern "C++" std::span<const std::uint32_t> haloSpirv(std::string_view name); // cmake/Shaders.cmake

export namespace halo {

enum class Mode { Exact, Q8 };
/// `first`: first block loaded (tests of one block).
struct Opts { usize first = 0, ctx = 32768, ub = 2048; Mode mode = Mode::Q8; usize layers = ~usize{0}; bool head = true, mtp = true; std::string eyes = {}; usize squares = 0, seats = 1; };
struct Mat { Buf w, s; usize rows = 0, cols = 0; Fmt fmt = Fmt::I8; bool byColumn = false, e2 = false; };

} // namespace halo

namespace halo {

using Vec3 = std::array<float, 3>;
constexpr usize WAVE = 8192, TOPK = 2048, STATE = 24 * 64 * 128 * 4;
constexpr usize CAP = 8192, STEP = CAP + 8;
constexpr usize PACKET = 512;

struct Moe { Vec3 read{}; Buf norm; Mat gate; Buf bias; Mat down, up; Buf rnorm; Mat eu, ed; };
struct Gdp { Buf a, dt, onorm, conv, state, ring; };
struct Mqa { Buf qn, qnb, kn, knb; Mat qb; Buf kc, vc, ic, vt; };
struct Ffn { Vec3 read{}, write{}, keep{}; Buf norm; Mat up, down; std::optional<Mat> downBatch; std::optional<Moe> moe; };
struct Layer { Vec3 read{}, write{}, keep{}; Buf norm; Mat qkv, small, wo; std::optional<Gdp> gdp; std::optional<Mqa> mqa; std::optional<Ffn> ffn; };
/// Multi-token prediction block (block 40) and its own caches.
struct Mtp { Mat eh; Buf ne, nh, norm; Mat qkv, small, wo; Mqa mix; Buf fnorm; Mat up, down; Moe moe; Buf onorm; std::optional<Mat> head; Buf emb; };
struct Sieve { Mat m; Buf err; float nmax = 0; Buf app, list, val; };
struct Sign { Buf bits, scale, places, list, val; static constexpr u32 FOUND = 2048; };
struct Lane { usize seat = 0, pos = 0, slot = 0, from = 0, size = 0; };
struct Intake { u64 ids = 0, h = 0; Lane lane; };
struct Tmp { Buf pa, pm, emb, st, xa, xm, xf, y, sm, conv, o, on, ua, h, us, ur, g, lat, ids, w, tiles, sorted, ind, eh, ed, lo, qin, iq, score, sel, logits, hid, hsnap, tok, ctok, e2, cat, mx, mr, mh, dl; };

struct Pipes {
    using Key = std::pair<u32, u32>;
    VkPipeline mqaBatch; std::map<bool, VkPipeline> gemm; VkPipeline moeUp[2], moeDown; std::map<Key, VkPipeline> col; std::map<std::pair<std::string_view, u32>, VkPipeline> sp; std::map<u32, VkPipeline> score, ed, tiles; std::map<std::pair<u32, bool>, VkPipeline> eu; std::map<std::tuple<Fmt, u32, bool>, VkPipeline> mm; std::map<std::string_view, VkPipeline> p;
    VkPipeline operator[](std::string_view n) const { return p.at(n); }
};

Cmd go(VkPipeline p, Pc&& pc, usize x, usize y) { return {p, std::move(pc), static_cast<u32>(x), static_cast<u32>(y)}; }
u32 u(usize x) { return static_cast<u32>(x); }
bool ahead(Fmt f, u32 n) { switch (f) { case Fmt::I8: case Fmt::Fp8: case Fmt::I4: return n <= 4; case Fmt::Mxfp4: return n <= 2; default: return false; } }
std::vector<std::pair<usize, usize>> packets(usize t) {
    std::vector<std::pair<usize, usize>> v; for (usize o = 0; o < t; o += PACKET) v.emplace_back(o, std::min(PACKET, t - o));
    if (const usize k = v.size(); k > 1 && v[k - 1].second <= 4) { v[k - 2].second -= 16; v[k - 1].first -= 16; v[k - 1].second += 16; } return v;
}

} // namespace halo

export namespace halo {

class Nano final : public Model {
public:
    static constexpr usize D = 3072, VOCAB = 262144, CH = 16896;
    Gpu gpu; Opts o; Gguf g;
    /// Test of one block: keeps the streams already placed by `place` instead of starting from the embeddings.
    bool raw = false;
    bool forgetful = false;
    /// What the interface looks at. Without a level switched on, a step is exactly the one of an engine without probes.
    std::unique_ptr<Probe> probe;

    Nano(Gguf file, Opts opts, const std::function<void(usize, usize)>& progress) : o(opts), g(std::move(file)) {
        ensure(g.text("general.architecture") == "nemochonk", "this engine only reads NemoChonk-Nano-95B (nemochonk architecture)");
        ensure(g.num("nemochonk.embedding_length") == D && g.num("nemochonk.expert_count") == 512 && g.num("nemochonk.expert_used_count") == 10 && g.num("nemochonk.ssm.group_count") == 24, "dimensions other than those of NemoChonk-Nano-95B");
        const usize blocks = g.num("nemochonk.block_count") - g.maybe("nemochonk.nextn_predict_layers").value_or(0); ensure(g.has(std::format("blk.{}.hc_attn_mix.weight", blocks - 1)) && !g.has(std::format("blk.{}.hc_attn_mix.weight", blocks)), "the file announces {} blocks, but holds another number", blocks);
        const usize count = std::min<usize>(blocks - o.first, o.layers); ensure(o.seats >= 1 && o.seats <= 8, "--seats {}: 1 to 8 expected", o.seats); kept_.resize(o.seats); if (o.seats > 1 && !hasEnv("HALO_RAM")) room(blocks, count);
        for (usize i = 0; i < count; ++i) { progress(i, count); layers_.push_back(loadLayer(i + o.first)); }
        if (o.head) head_ = loadMat({"output.weight"}, o.mode);
        onorm_ = vec("output_norm.weight"); oread_ = three("hc_head_read.weight");
        signs_ = o.mtp && head_ && head_->fmt == Fmt::I8;
        if (head_ && head_->fmt == Fmt::I8) loadSieve();
        if (o.mtp) loadMtp();
        if (!o.eyes.empty()) { eyes_.emplace(gpu, o.eyes, D, o.squares, 10); shown_ = gpu.alloc(o.ub * D * 4, Kind::Vram); }
        progress(count, count); allocate(); pipelines(); serial_ = hasEnv("HALO_SERIE"); if (o.seats > 1) for (usize k = o.seats; k-- > 0;) { seat(k); reset(); }
        plan_ = {.architecture = "nemochonk", .title = g.text("general.name"), .width = D, .words = VOCAB, .blocks = layers_.size(), .context = o.ctx, .heads = Frame::HEADS, .streams = 3, .experts = 512, .chosen = 10, .memory = "GDP", .probes = "routes,norms,timings,words,choices,units,state,indexer,latent,path,attention,streams"};
        for (usize i = 0; i < layers_.size(); ++i) { const auto& l = layers_[i]; plan_.writes.push_back({i, l.mqa ? Part::Attention : Part::Memory, 2 * i}); if (l.ffn) plan_.writes.push_back({i, l.ffn->moe ? Part::Experts : Part::Dense, 2 * i + 1}); plan_.units.push_back(!l.ffn ? 0 : u(l.ffn->up.rows)); }
    }
    const Plan& plan() const override { return plan_; }
    usize context() const override { return o.ctx; }
    usize batch() const override { return o.ub; }
    usize drafts() const override { return mtp_ ? 3 : 0; }

    Album* album() override { return eyes_ ? &eyes_->album : nullptr; }
    void expect(std::span<const u32> tokens) override { if (eyes_) eyes_->look(tokens, true); }
    void reset() override { pos = 0; slot_ = 0; row_ = 0; owed_.clear(); for (const auto& l : layers_) if (l.gdp) std::memset(l.gdp->state.map + here(l.gdp->state), 0, STATE); }
    std::span<const float> again() override { ensure(row_ == 0 && pos > 0, "nothing read yet"); view_ = 0; Phases v; headCommands(v, tmp_.hid.addr, 1); gpu.run(v, false); return filtered() ? std::span<const float>{} : tmp_.logits.floats(VOCAB); }
    /// After a batch of t <= 4 tokens, keeps only the first `keep`.
    void rollback(usize t, usize keep) { ensure(t <= 4 && keep >= 1 && keep <= t, "rollback"); pos -= t - keep; slot_ = (slot_ + 5 - (t - keep)) % 5; }

    /// Advances by `tokens` (<= ub). Gives the logits of the last `nlog` tokens (0 to 4); empty when the filter is on.
    std::span<const float> step(std::span<const u32> tokens, usize nlog, Profile* prof = nullptr) override {
        const usize t = tokens.size(); ensure(t >= 1 && t <= o.ub && nlog <= std::min<usize>(t, 4), "batch of {} tokens", t); ensure(pos + t <= o.ctx, "context full ({} tokens)", o.ctx);
        ensure(std::ranges::all_of(tokens, [&](u32 k) { return k < VOCAB || (eyes_ && isPicture(k)); }), "token outside the vocabulary"); Phases ph; labels_.clear(); if (eyes_) eyes_->look(tokens, false);
        if (mtp_) {
            tmp_.tok.write(0, bytesOf(tokens)); if (eyes_) for (usize i = 0; i < t; ++i) if (isPicture(tokens[i])) { eyes_->put(tokens[i], shown_.map + i * D * 4); const u32 row = PICTURE | u(i); tmp_.tok.write(i * 4, bytesOf(std::span(&row, 1))); } // read in `shown_`
            if (row_ != 0) { // settle the speculation: MTP keys of the accepted drafts, then the hidden state back in row 0
                const usize a = owed_.size(); if (a > 0) { tmp_.ctok.write(0, bytesOf(owed_)); mtpKeys(ph, a, tmp_.ctok.addr, tmp_.hid.addr + row_ * D * 4, pos - 1 - a); }
                ph.push_back({copy(tmp_.hid.addr + (row_ + a) * D * 4, tmp_.hid.addr, D)}); row_ = 0; owed_.clear();
            }
        } else { const auto& te = g.t("token_embd.weight"); const auto one = [&](usize i) { if (isPicture(tokens[i])) eyes_->put(tokens[i], tmp_.emb.map + i * D * 4); else tmp_.emb.write(i * D * 4, bytesOf(g.rows(te, tokens[i], 1))); }; if (t > 4) parallelFor(t, one); else for (usize i = 0; i < t; ++i) one(i); }
        beginProbe(t, false); if (probing_) { std::vector<u32> plain(tokens.begin(), tokens.end()); if (eyes_) for (u32& k : plain) k = eyes_->known(k); probe->tokens(plain); } record(ph, t, nlog);
        if (mtp_) {
            const usize skip = pos == 0; if (t > skip) mtpKeys(ph, t - skip, tmp_.tok.addr + 4 * skip, tmp_.hid.addr + skip * D * 4, pos + skip - 1);
        }
        ph.push_back({copy(tmp_.hid.addr + t * D * 4, tmp_.hid.addr, D)});
        labels_.resize(ph.size(), "mtp"); submit(ph, prof); if (probing_) { note(nlog); probe->publish(t); probing_ = false; }
        pos += t; slot_ = (slot_ + (t <= 4 ? t : packets(t).size())) % 5; return filtered() ? std::span<const float>{} : tmp_.logits.floats(nlog * VOCAB);
    }
    /// One cycle: `nd` drafts then their verification. Gives the drafts; the logits of the nd+1 positions follow. Call `accept` next.
    std::vector<u32> spec(u32 next, usize nd, Profile* prof = nullptr) override {
        ensure(mtp_.has_value() && nd >= 1 && nd <= 3 && pos >= 1 && pos + nd + 1 <= o.ctx, "speculative cycle impossible"); const usize a = owed_.size(); auto c = owed_; c.push_back(next);
        tmp_.ctok.write(0, bytesOf(c)); tmp_.tok.write(0, bytesOf(std::span<const u32>(&next, 1))); labels_.clear(); Phases ph;
        for (usize i = 0; i < nd; ++i) { const u64 dst = tmp_.tok.addr + 4 * (i + 1); if (i == 0) draft(ph, a + 1, tmp_.ctok.addr, tmp_.hid.addr + row_ * D * 4, pos - 1 - a, dst); else draft(ph, 1, dst - 4, tmp_.mh.addr, pos - 1 + i, dst); }
        labels_.assign(ph.size(), "draft"); beginProbe(nd + 1, true); record(ph, nd + 1, nd + 1); submit(ph, prof);
        pos += nd + 1; slot_ = (slot_ + nd + 1) % 5; const auto all = tmp_.tok.uints(nd + 1); if (probing_) { probe->tokens(all); note(nd + 1); } return {all.begin() + 1, all.end()};
    }
    void accept(std::span<const u32> drafts, usize a) override { rollback(drafts.size() + 1, a + 1); row_ = 1; owed_.assign(drafts.begin(), drafts.begin() + static_cast<std::ptrdiff_t>(a)); if (probing_) { probe->publish(a + 1); probing_ = false; } }
    /// Saves the recurrent state in a slot, right after `step`; or, with `restore` = position, brings it back.
    void snapshot(usize k, std::optional<usize> restore) override {
        ensure(k < SNAPS, "snapshot {}", k); if (restore) { pos = *restore; slot_ = 0; row_ = 0; owed_.clear(); } else ensure(row_ == 0, "snapshot during a speculation");
        Phase v; const auto c = [&](u64 a, u64 b, usize n) { v.push_back(restore ? copy(b, a, n) : copy(a, b, n)); };
        for (const auto& l : layers_) if (l.gdp) { c(own(l.gdp->state) + slot_ * STATE, own(l.gdp->state) + (5 + k) * STATE, STATE / 4); c(own(l.gdp->ring), own(l.gdp->ring) + (1 + k) * CH * 32, CH * 8); }
        c(tmp_.hid.addr, own(tmp_.hsnap) + k * D * 4, D); gpu.run({{v}}, false);
    }

    usize seats() const override { return o.seats; }
    void seat(usize k) override {
        if (k == seat_) return; ensure(k < o.seats, "conversation {}", k); ensure(!probing_, "a change of conversation between drafts and their acceptance"); Phases v; const auto keep = [&](bool back) { if (pos > 0 && !forgetful) v.push_back({back ? copy(own(hold_), tmp_.hid.addr, ROWS * D) : copy(tmp_.hid.addr, own(hold_), ROWS * D)}); };
        const auto change = [&](Place& p) { std::swap(pos, p.pos); std::swap(slot_, p.slot); std::swap(row_, p.row); std::swap(owed_, p.owed); }; keep(false); change(kept_[seat_]); seat_ = k; change(kept_[k]); keep(true); if (!v.empty()) gpu.run(v, false);
    }
    usize batchSeats() const override { return o.seats > 1 ? std::min<usize>(o.seats, 4) : 0; }
    void stepSeats(std::span<const usize> seats, std::span<const u32> tokens, Profile* prof = nullptr) override { together(seats, tokens, std::vector<usize>(seats.size(), 1), prof); shared_.clear(); }
    bool sharedDrafts() const override { return mtp_ && batchSeats() > 1; }
    std::vector<std::vector<u32>> specSeats(std::span<const usize> seats, std::span<const u32> tokens, std::span<const usize> most, Profile* prof = nullptr) override {
        const usize n = seats.size(); ensure(mtp_ && n >= 1 && n <= batchSeats() && most.size() == n, "batch of {} conversations", n); std::vector<usize> sizes(n, 1);
        for (usize j = 0; j < n; ++j) { ensure(seats[j] < o.seats, "conversation {}", seats[j]); const usize at = seats[j] == seat_ ? pos : kept_[seats[j]].pos; sizes[j] += most[j] > 0 && at > 0 && at + 2 <= o.ctx; }
        together(seats, tokens, sizes, prof); std::vector<std::vector<u32>> d; for (const auto& l : shared_) d.push_back(drafted(l)); return d;
    }
    void acceptSeats(std::span<const usize> kept) override {
        ensure(kept.size() == shared_.size(), "{} conversations accepted out of {}", kept.size(), shared_.size()); kept_[seat_] = {pos, slot_, row_, owed_};
        for (usize j = 0; j < kept.size(); ++j) if (const auto& l = shared_[j]; l.size > 1) { ensure(kept[j] < l.size, "{} drafts accepted out of {}", kept[j], l.size - 1); auto& p = kept_[l.seat]; const usize back = l.size - 1 - kept[j]; p.pos -= back; p.slot = (p.slot + 5 - back) % 5; p.row = 1; p.owed = drafted(l); p.owed.resize(kept[j]); }
        shared_.clear(); const auto& p = kept_[seat_]; pos = p.pos; slot_ = p.slot; row_ = p.row; owed_ = p.owed;
    }
    void adopt(usize from, usize k, usize n) override {
        ensure(from < o.seats && from != seat_ && k < SNAPS && n <= o.ctx, "snapshot {} of conversation {}", k, from); constexpr usize LOT = usize{4} << 20; Phase v;
        const auto c = [&](const Buf& b, usize off, usize size) { const usize part = b.size / o.seats; for (usize i = off; i < off + size; i += LOT) v.push_back(copy(b.addr + from * part + i, b.addr + seat_ * part + i, std::min(LOT, off + size - i) / 4)); };
        const auto cache = [&](const Mqa& m) { c(m.kc, 0, n * 512); c(m.vc, 0, n * 512); c(m.ic, 0, n * 256); c(m.vt, 0, std::min(roundUp(n, 16), WAVE) * 512); };
        for (const auto& l : layers_) if (l.gdp) { c(l.gdp->state, (5 + k) * STATE, STATE); c(l.gdp->ring, (1 + k) * CH * 32, CH * 32); } else cache(*l.mqa);
        if (mtp_) cache(mtp_->mix); c(tmp_.hsnap, k * D * 4, D * 4); gpu.run({{v}}, false);
    }

    bool filtered() const override { return margin && sieve_; }
    std::optional<std::vector<std::pair<u32, float>>> candidates(usize i) const override {
        if (!sieve_) return {}; const auto l = sieve_->list.uints((i + 1) * STEP).subspan(i * STEP); const usize n = l[0]; if (n == 0 || n > CAP) return {};
        const auto s = sieve_->val.floats(i * CAP + n).subspan(i * CAP); std::vector<std::pair<u32, float>> v(n); for (usize k = 0; k < n; ++k) v[k] = {l[8 + k], s[k]}; std::ranges::sort(v, {}, &std::pair<u32, float>::first); return v;
    }
    u32 kept(usize i) const { return filtered() ? sieve_->list.uints(i * STEP + 1)[i * STEP] : 0; }
    /// Every logit of position `i` of the last call.
    std::span<const float> logitsAt(usize i) override { ensure(head_.has_value(), "no head loaded"); gpu.run({{{mul(*head_, tmp_.hid.addr + (view_ + i) * D * 4, tmp_.logits.addr, 1, VOCAB, false)}}}, false); return tmp_.logits.floats(VOCAB); }
    /// Logits of position `i` of the last call.
    std::span<const float> logitsOf(usize i) const override { return tmp_.logits.floats((i + 1) * VOCAB).subspan(i * VOCAB); }
    /// The head alone, on states already normalised.
    std::vector<double> headOn(std::span<const float> x) { tmp_.hid.write(0, bytesOf(x)); view_ = 0; Phases v; headCommands(v, tmp_.hid.addr, x.size() / D); return gpu.run(v, true); }

    /// Residual streams of the last step (T, 3, D), to be compared with the CPU reference.
    std::vector<float> streams(usize t) const { const auto s = tmp_.st.floats(t * 3 * D); return {s.begin(), s.end()}; }
    void place(std::span<const float> st) { tmp_.st.write(0, bytesOf(st)); }
    std::array<usize, 3> expertTiles() const { const usize n = tmp_.ind.uints(2)[1]; const auto t = tmp_.tiles.uints(n * 4); std::set<u32> e; usize c = 0; for (usize i = 0; i < n; ++i) { e.insert(t[i * 4]); c += t[i * 4 + 2]; } return {n, e.size(), c}; }
    /// Bounds of each intermediate buffer of the last step (debugging).
    std::string dump(usize t) const {
        std::string r; const std::tuple<const char*, const Buf*, usize> all[] = {{"xa", &tmp_.xa, D}, {"xm", &tmp_.xm, D}, {"y", &tmp_.y, 4608}, {"sm", &tmp_.sm, 132}, {"on", &tmp_.on, 4096}, {"ua", &tmp_.ua, D}, {"xf", &tmp_.xf, D}, {"h", &tmp_.h, 4096}, {"us", &tmp_.us, D}, {"g", &tmp_.g, 512}, {"lat", &tmp_.lat, 768}, {"w", &tmp_.w, 10}, {"eh", &tmp_.eh, 40960}, {"ed", &tmp_.ed, 7680}, {"lo", &tmp_.lo, 768}, {"ur", &tmp_.ur, D}};
        for (const auto& [n, b, k] : all) { usize bad = 0; float m = 0; for (const float x : b->floats(k * t)) if (std::isfinite(x)) m = std::max(m, std::fabs(x)); else ++bad; r += std::format("  {:<4} nan {:<6} max {:.3e}\n", n, bad, m); } return r;
    }
    std::string device() const override { return gpu.name; }
    double gib() const override { return static_cast<double>(gpu.used) / (1ull << 30); }
    std::string formats() const override {
        std::map<std::string, usize> c; const auto a = [&](const Mat& m) { const auto [w, s] = sizes(m.rows, m.cols, m.fmt); c[name(m.fmt)] += w + s; };
        for (const auto& l : layers_) { a(l.qkv); a(l.small); a(l.wo); if (l.mqa) a(l.mqa->qb); if (l.ffn) { a(l.ffn->up); a(l.ffn->down); if (l.ffn->moe) { a(l.ffn->moe->gate); a(l.ffn->moe->down); a(l.ffn->moe->up); } } } if (head_) a(*head_);
        std::string r; for (const auto& [k, v] : c) r += std::format("{}{} {:.2f} GiB", r.empty() ? "" : ", ", k, static_cast<double>(v) / (1ull << 30)); return r;
    }
    usize blocks() const { return layers_.size(); }
    /// Kind of a block: 0 GDP+MoE, 1 attention+MoE, 2 GDP+FFN, 3 GDP alone.
    int kind(usize i) const { const auto& l = layers_[i]; return !l.ffn ? 3 : !l.ffn->moe ? 2 : l.mqa ? 1 : 0; }
    /// Switches what the probe reads; to be called between two steps, on the engine thread. With nothing to read, the probe and its buffers go away.
    void look(const ProbeLevels& v) override {
        const std::scoped_lock l(reading_); if (!v.any()) { published_ = published(); probe.reset(); return; } if (!probe) probe = std::make_unique<Probe>(gpu, haloSpirv, ProbeShape{layers_.size(), o.ub}, published_);
        std::vector<u8> moe, gdp, mqa; for (const auto& x : layers_) { moe.push_back(x.ffn && x.ffn->moe); gdp.push_back(x.gdp.has_value()); mqa.push_back(x.mqa.has_value()); } probe->configure(v, moe, gdp, mqa); if (!aims_.empty()) probe->axes(aims_);
    }
    /// Steering: adds `strength` times `v` ([flow][3072]) to the residual stream after a block, for every token of the next steps. Between two steps.
    void steer(usize block, std::span<const float> v, float strength) override { ensure(block + 1 < layers_.size() && v.size() == 3 * D, "steering: block {}, {} values", block, v.size()); if (!push_.buf) push_ = gpu.alloc(3 * D * 4, Kind::Host); push_.write(0, bytesOf(v)); steered_ = block; strength_ = strength; signature_ = mix64(hash64(bytesOf(v)), std::bit_cast<u32>(strength) * 64ull + block + 1); }
    void strength(float s) { if (steered_) { signature_ = mix64(signature_, std::bit_cast<u32>(s)); strength_ = s; } }
    void straight() override { steered_.reset(); signature_ = 0; }
    /// Same value: the same tokens leave the same state. 0: no steering.
    u64 steering() const override { return steered_ && strength_ != 0 ? signature_ : 0; }
    /// What the output projection of an attention block makes of a direction of the stream, seen from the values: [head][256].
    std::vector<float> fromValues(usize block, std::span<const float> direction) const {
        ensure(direction.size() == D, "direction"); const auto w = g.all(std::format("blk.{}.attn_output.weight", block)); ensure(w.size() == D * 4096, "output projection"); std::vector<float> out(4096); const auto& l = layers_.at(block); float k = 0; for (usize f = 0; f < 3; ++f) k += oread_[f] * l.write[f];
        for (usize r = 0; r < D; ++r) { const float d = direction[r] * k; const float* x = &w[r * 4096]; for (usize c = 0; c < 4096; ++c) out[c] += d * x[c]; } return out;
    }
    /// A recurrent state that has read nothing, in a slot. The caches of the attention are left alone.
    void blank(usize k) { ensure(k < SNAPS, "snapshot {}", k); for (const auto& l : layers_) if (l.gdp) { std::memset(l.gdp->state.map + here(l.gdp->state) + (5 + k) * STATE, 0, STATE); std::memset(l.gdp->ring.map + here(l.gdp->ring) + (1 + k) * CH * 32, 0, CH * 32); } }
    /// Experts the router may no longer call, by layer with experts and number; it takes the next ones instead. None: every expert again. Between two steps.
    void silence(std::span<const std::pair<usize, u32>> who) {
        usize k = 0; for (usize i = 0; i < layers_.size(); ++i) { const auto& l = layers_[i]; if (!l.ffn || !l.ffn->moe) continue; const bool on = std::ranges::contains(who, k, &std::pair<usize, u32>::first); if (on || quiet_.contains(k)) { auto b = g.all(std::format("blk.{}.exp_probs_b.bias", i + o.first)); for (const auto& [layer, x] : who) if (layer == k) b.at(x) = -1e20f; l.ffn->moe->bias.write(0, bytesOf(b)); if (on) quiet_.insert(k); else quiet_.erase(k); } ++k; }
    }
    /// Keeps what each expert writes before the weighted sum, for the steps of one token.
    void listen(bool on) { if (!on) { if (ear_.buf) gpu.release(ear_); ear_ = {}; return; } usize k = 0; for (const auto& l : layers_) k += l.ffn && l.ffn->moe; if (!ear_.buf) ear_ = gpu.alloc(k * 10 * 4 * 768 * 4, Kind::Host); }
    /// Largest value, either sign, written by each expert of the last token: [layer with experts][rank].
    std::vector<float> heard() const { const usize n = ear_.size / (4 * 768 * 4), P = partsOf(Fmt::Mxfp4, 1); const auto x = ear_.floats(n * 4 * 768); std::vector<float> peak(n); for (usize i = 0; i < n; ++i) { const float* v = &x[(i / 10 * 40 + i % 10 * P) * 768]; for (usize c = 0; c < 768; ++c) { float s = 0; for (usize q = 0; q < P; ++q) s += v[q * 768 + c]; peak[i] = std::max(peak[i], std::fabs(s)); } } return peak; }
    /// Directions followed by the attention probe: [axis][head][256]. Between two steps; kept when the levels change.
    void aim(std::vector<float> v) { aims_ = std::move(v); if (probe) probe->axes(aims_); }
    /// Weights with which the head reads the three flows, and the gains of its norm.
    Vec3 headFlows() const { return oread_; }
    /// What the mixer of a block keeps of each flow.
    Vec3 keeps(usize block) const { return layers_.at(block).keep; }
    std::vector<float> headGains() const { return g.all("output_norm.weight"); }
    /// Row of the head: the direction of a word.
    std::vector<float> wordVector(u32 id) const override { return g.rows(g.t("output.weight"), id, 1); }
    std::vector<float> embedding(u32 id) const { return g.rows(g.t("token_embd.weight"), id, 1); }
    /// The oldest step not yet read, from any one thread. Never makes the engine wait during a step.
    bool frame(Frame& f) override { const std::scoped_lock l(reading_); return probe && probe->next(f); }
    /// Number of the last step shown to the reader; engine thread only.
    u64 published() const override { return probe ? probe->published() : published_; }
    u64 lostFrames() override { const std::scoped_lock l(reading_); return probe ? probe->lost() : 0; }

private:
    Plan plan_; std::vector<Layer> layers_; std::optional<Mat> head_; Buf onorm_; Vec3 oread_{}; Tmp tmp_; Pipes pipes_; Sign sign_; bool signs_ = false; usize slot_ = 0; std::vector<std::string_view> labels_; std::optional<Mtp> mtp_; std::optional<Eyes> eyes_; Buf shown_; usize row_ = 0; std::vector<u32> owed_; std::optional<Sieve> sieve_; usize view_ = 0; bool serial_ = false, probing_ = false; StepInfo steps_; u64 published_ = 0; std::mutex reading_; Buf push_; std::optional<usize> steered_; float strength_ = 0; u64 signature_ = 0; std::vector<float> aims_; std::set<usize> quiet_; Buf ear_;
    static constexpr usize WORDS = 8; usize few_ = 4; std::vector<Lane> shared_;
    bool wide(usize t) const { return t > few_; }
    static u32 width(usize t) { return t <= 4 ? u(t) : 8; }
    usize partsOf(Fmt f, usize t) const { return wide(t) ? 1 : f == Fmt::Mxfp4 ? 4 : 8; }
    bool batched(const Mat& m, usize t) const { return wide(t) && m.fmt == Fmt::I8 && !m.byColumn; }
    struct Place { usize pos = 0, slot = 0, row = 0; std::vector<u32> owed; }; static constexpr usize ROWS = 5; std::vector<Place> kept_; usize seat_ = 0; Buf hold_;

    // --- loading ---------------------------------------------------------------------------------------------------------
    Buf each(usize bytes) { return gpu.alloc(o.seats * roundUp(bytes, 256), Kind::Vram); }
    usize here(const Buf& b) const { return b.size / o.seats * seat_; }
    u64 of(const Buf& b, usize seat) const { return b.addr + b.size / o.seats * seat; }
    u64 own(const Buf& b) const { return of(b, seat_); }
    void room(usize blocks, usize count) const {
        const usize cache = o.ctx * 1792; usize file = 0, part = (o.mtp ? cache : 0) + (SNAPS + ROWS) * D * 4; for (usize i = o.first; i < o.first + count; ++i) part += g.has(std::format("blk.{}.ssm_a.weight", i)) ? STATE * (5 + SNAPS) + CH * 32 * (1 + SNAPS) : cache;
        for (const auto& [k, t] : g.tensors) if (const usize i = k.starts_with("blk.") ? std::stoul(k.substr(4)) : o.first; i < blocks ? i >= o.first && i < o.first + count : o.mtp) file += t.rowBytes() * t.rows();
        const usize need = file + part * o.seats, left = gpu.freeVram(); ensure(need < left, "{} conversations of {} tokens need about {:.1f} GB, {:.1f} GB are free on the GPU: lower --seats or --ctx, or close what else uses it", o.seats, o.ctx, static_cast<double>(need) / 1e9, static_cast<double>(left) / 1e9);
    }
    Buf vec(const std::string& n) { const auto d = g.all(n); const auto b = gpu.alloc(d.size() * 4, Kind::Vram); b.write(0, bytesOf(d)); return b; }
    Vec3 three(const std::string& n) const { const auto d = g.all(n); ensure(d.size() == 3, "{}", n); return {d[0], d[1], d[2]}; }
    Vec3 diagonal(const std::string& n) const { const auto d = g.all(n); ensure(d.size() == 9 && d[1] == 0 && d[2] == 0 && d[3] == 0 && d[5] == 0 && d[6] == 0 && d[7] == 0, "{} is not diagonal", n); return {d[0], d[4], d[8]}; }

    /// Stacks tensors by rows into one GPU matrix.
    Mat loadMat(const std::vector<std::string>& names, Mode mode) {
        std::vector<const Tensor*> ts; for (const auto& n : names) ts.push_back(&g.t(n)); const usize cols = ts[0]->cols(); ensure(std::ranges::all_of(ts, [&](auto* t) { return t->cols() == cols; }) && cols % 256 == 0, "colonnes : {}", names[0]);
        std::vector<std::pair<u32, u32>> map; for (u32 i = 0; i < ts.size(); ++i) for (u32 r = 0; r < ts[i]->rows(); ++r) map.emplace_back(i, r); const usize rows = map.size(), tiles = ceilDiv(rows, 64);
        const auto read = [&](usize ti) {
            const usize b = ti * 64, e = std::min(b + 64, rows); std::vector<float> v; v.reserve((e - b) * cols);
            for (usize k = b; k < e;) { usize n = 1; while (k + n < e && map[k + n].first == map[k].first) ++n; const auto x = g.rows(*ts[map[k].first], map[k].second, n); v.insert(v.end(), x.begin(), x.end()); k += n; } return v;
        };
        const bool fp8 = packTile(read(0), cols, Fmt::Fp8).second; std::vector<Fmt> tries; if (fp8) tries.push_back(Fmt::Fp8); tries.push_back(mode == Mode::Exact ? Fmt::Bf16 : Fmt::I8);
        for (const Fmt f : tries) {
            const auto [nw, ns] = sizes(rows, cols, f); Mat m{gpu.alloc(nw, Kind::Vram), gpu.alloc(ns, Kind::Vram), rows, cols, f, false}; std::atomic<bool> lossless = true;
            parallelFor(tiles, [&](usize i) { auto [t, ok] = packTile(read(i), cols, f); if (f == Fmt::I8) paired(t.w); m.w.write(i * t.w.size(), t.w); m.s.write(i * t.s.size(), t.s); if (!ok) lossless = false; });
            if (f == Fmt::Fp8 && !lossless) { gpu.release(m.w); gpu.release(m.s); continue; } return m;
        }
        fail("format of {}", names[0]);
    }
    Mat loadDown(const std::string& n) {
        const auto& t = g.t(n); const usize cols = t.cols(), rows = t.rows(); if (o.mode == Mode::Exact) return loadMat({n}, o.mode); ensure(cols % 512 == 0 && rows % 256 == 0, "{}", n);
        const auto [nw, ns] = sizes(256, cols, Fmt::I8); const usize k = rows / 256; Mat m{gpu.alloc(nw * k, Kind::Vram), gpu.alloc(ns * k, Kind::Vram), rows, cols, Fmt::I8, true};
        parallelFor(k, [&, nw = nw, ns = ns](usize i) { const auto p = packI8Col(g.rows(t, i * 256, 256), cols); m.w.write(i * nw, p.w); m.s.write(i * ns, p.s); }); return m;
    }
    Mat loadExperts(const std::string& n, bool byColumn) {
        const auto& t = g.t(n); ensure(t.ty == Ty::Mxfp4 && t.ne.size() == 3, "{}: MXFP4 experts expected", n); const usize cols = t.cols(), rows = t.ne[1], k = t.ne[2];
        const auto [nw, ns] = sizes(rows, cols, Fmt::Mxfp4);
        if (!byColumn && cols == 768) {
            const usize ne2 = roundUp(rows, 64) * 8;
            Mat m{gpu.alloc(nw * k, Kind::Vram), {}, rows, cols, Fmt::Mxfp4, false, false};
            std::vector<u8> e2(ne2 * k); std::atomic<bool> ok = true;
            parallelFor(k, [&, nw = nw, ne2 = ne2](usize e) {
                std::vector<u8> b(rows * t.rowBytes()); g.readAt(t, e * b.size(), b);
                std::vector<u8> w(nw);
                if (!packMxfp4E2(b, cols, w, std::span<u8>(e2).subspan(e * ne2, ne2))) ok.store(false, std::memory_order_relaxed);
                m.w.write(e * nw, w);
            });
            if (ok.load()) { m.s = gpu.alloc(e2.size(), Kind::Vram); m.s.write(0, e2); m.e2 = true; return m; }
            m.s = gpu.alloc(ns * k, Kind::Vram);
            parallelFor(k, [&, ns = ns](usize e) { std::vector<u8> b(rows * t.rowBytes()); g.readAt(t, e * b.size(), b); const auto p = packMxfp4(b, cols); m.s.write(e * ns, p.s); });
            return m;
        }
        Mat m{gpu.alloc(nw * k, Kind::Vram), gpu.alloc(ns * k, Kind::Vram), rows, cols, Fmt::Mxfp4, byColumn};
        parallelFor(k, [&, nw = nw, ns = ns](usize e) { std::vector<u8> b(rows * t.rowBytes()); g.readAt(t, e * b.size(), b); const auto p = byColumn ? packMxfp4Col(b, cols) : packMxfp4(b, cols); m.w.write(e * nw, p.w); m.s.write(e * ns, p.s); }); return m;
    }
    Mqa loadMqa(const std::function<std::string(const char*)>& n) {
        Mqa m; m.qn = vec(n("indexer.q_norm.weight")); m.qnb = vec(n("indexer.q_norm.bias")); m.kn = vec(n("indexer.k_norm.weight")); m.knb = vec(n("indexer.k_norm.bias")); m.qb = loadMat({n("indexer.attn_q_b.weight")}, o.mode);
        m.kc = each(o.ctx * 512); m.vc = each(o.ctx * 512); m.ic = each(o.ctx * 256); m.vt = each(roundUp(o.ctx, 64) * 512); return m;
    }
    Moe loadMoe(const std::function<std::string(const char*)>& n, bool read) {
        Moe m; if (read) m.read = three(n("hc_moe_read.weight")); m.norm = vec(n("ffn_pre_exp_norm.weight")); m.gate = loadMat({n("ffn_gate_inp.weight")}, o.mode); m.bias = vec(n("exp_probs_b.bias")); m.down = loadMat({n("ffn_latent_down.weight")}, o.mode); m.up = loadMat({n("ffn_latent_up.weight")}, o.mode);
        m.rnorm = vec(n("ffn_routed_norm.weight")); m.eu = loadExperts(n("ffn_up_exps.weight"), false); m.ed = loadExperts(n("ffn_down_exps.weight"), true); return m;
    }
    Layer loadLayer(usize i) {
        const std::function<std::string(const char*)> n = [i](const char* s) { return std::format("blk.{}.{}", i, s); }; Layer l;
        if (g.has(n("ssm_a.weight"))) { Gdp m; m.state = each(STATE * (5 + SNAPS)); m.ring = each(CH * 32 * (1 + SNAPS)); m.a = vec(n("ssm_a.weight")); m.dt = vec(n("ssm_dt.bias")); m.onorm = vec(n("ssm_norm.weight")); m.conv = vec(n("ssm_conv1d.weight")); l.gdp = m; }
        else l.mqa = loadMqa(n);
        if (g.has(n("ffn_norm.weight"))) {
            Ffn f; if (g.has(n("ffn_gate_inp.weight"))) f.moe = loadMoe(n, true); const auto up = n(f.moe ? "ffn_up_shexp.weight" : "ffn_up.weight"), down = n(f.moe ? "ffn_down_shexp.weight" : "ffn_down.weight");
            f.read = three(n("hc_ffn_read.weight")); f.write = three(n("hc_ffn_write.weight")); f.keep = diagonal(n("hc_ffn_mix.weight")); f.norm = vec(n("ffn_norm.weight")); f.up = loadMat({up}, o.mode); f.down = loadDown(down); if (o.mode != Mode::Exact) f.downBatch = loadMat({down}, o.mode); l.ffn = std::move(f);
        }
        l.read = three(n("hc_attn_read.weight")); l.write = three(n("hc_attn_write.weight")); l.keep = diagonal(n("hc_attn_mix.weight")); l.norm = vec(n("attn_norm.weight"));
        std::vector<std::string> q{n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")}; if (l.gdp) q.push_back(n("attn_gate.weight")); l.qkv = loadMat(q, o.mode);
        // small projections in BF16
        l.small = loadMat(l.gdp ? std::vector{n("ssm_alpha.weight"), n("ssm_beta.weight")} : std::vector{n("indexer.attn_k.weight"), n("indexer.proj.weight")}, Mode::Exact); l.wo = loadMat({n("attn_output.weight")}, o.mode); return l;
    }
    void loadSieve() {
        const auto& t = g.t("output.weight"); const auto [nw, ns] = sizes(VOCAB, D, Fmt::I4); Sieve c; c.m = {gpu.alloc(nw, Kind::Vram), gpu.alloc(ns, Kind::Vram), VOCAB, D, Fmt::I4, false}; c.err = gpu.alloc(VOCAB * 4, Kind::Vram); std::mutex m;
        parallelFor(VOCAB / 64, [&](usize i) { const auto q = packI4(g.rows(t, i * 64, 64), D); c.m.w.write(i * q.first.w.size(), q.first.w); c.m.s.write(i * q.first.s.size(), q.first.s); std::vector<float> e; float x = 0; for (const auto& [norm, err] : q.second) { e.push_back(err); x = std::max(x, norm); } c.err.write(i * 256, bytesOf(e)); const std::scoped_lock l(m); c.nmax = std::max(c.nmax, x); });
        c.app = gpu.alloc(4 * VOCAB * 4, Kind::Vram); c.list = gpu.alloc(4 * STEP * 4, Kind::Host); c.val = gpu.alloc(4 * CAP * 4, Kind::Host); sieve_ = c;
        if (signs_) loadSigns();
    }
    void loadSigns() {
        const auto& t = g.t("output.weight"); constexpr usize K = 1536, KW = K / 32;
        std::vector<std::atomic<double>> energy(D); for (auto& e : energy) e.store(0.0);
        parallelFor(VOCAB / 64, [&](usize i) {
            const auto rows = g.rows(t, i * 64, 64); std::vector<double> ee(D);
            for (usize r = 0; r < 64; ++r) { const float* row = rows.data() + r * D;
                for (usize b = 0; b < D / 32; ++b) { const float sc = scaleI8(absMax(row + b * 32)); alignas(32) float q[32]; quantise(row + b * 32, sc, -127.f, 127.f, q);
                    for (int c = 0; c < 32; ++c) { const double v = q[c] * static_cast<double>(sc); ee[b * 32 + c] += v * v; } } }
            for (usize c = 0; c < D; ++c) energy[c].fetch_add(ee[c], std::memory_order_relaxed); });
        std::vector<u32> places(K); for (u32 c = 0; c < K; ++c) places[c] = c;
        std::stable_sort(places.begin(), places.end(), [&](u32 a, u32 b) { return energy[a].load() > energy[b].load(); });
        sign_.places = gpu.alloc(K * 4, Kind::Vram); sign_.places.write(0, bytesOf(std::span<const u32>(places.data(), K))); // explicit element type: CTAD here breaks MSVC's module attachment
        sign_.bits = gpu.alloc(KW * VOCAB * 4, Kind::Vram); sign_.scale = gpu.alloc(VOCAB * 4, Kind::Vram);
        const usize many = o.seats > 1 ? 4 : 1; sign_.list = gpu.alloc(many * (8 + Sign::FOUND) * 4, Kind::Vram); for (usize i = 0; i < many; ++i) sign_.list.write(i * (8 + Sign::FOUND) * 4, bytesOf(std::span<const u32>(&Sign::FOUND, 1))); sign_.val = gpu.alloc(many * Sign::FOUND * 4, Kind::Vram);
        parallelFor(VOCAB / 64, [&](usize i) {
            const auto rows = g.rows(t, i * 64, 64); std::vector<u32> word(KW * 64); std::vector<float> sc(64);
            for (usize r = 0; r < 64; ++r) {
                const float* row = rows.data() + r * D; float scl[D / 32]; alignas(32) float q[D];
                for (usize b = 0; b < D / 32; ++b) { scl[b] = scaleI8(absMax(row + b * 32)); quantise(row + b * 32, scl[b], -127.f, 127.f, q + b * 32); }
                double sum = 0;
                for (usize w = 0; w < KW; ++w) { u32 bits = 0;
                    for (u32 n = 0; n < 8; ++n) for (u32 c = 0; c < 4; ++c) { const u32 col = places[(w * 8 + n) * 4 + c]; const float v = q[col] * scl[col >> 5]; bits |= (v >= 0.f ? 1u : 0u) << (4 * n + c); sum += std::fabs(v); }
                    word[w * 64 + r] = bits; }
                sc[r] = static_cast<float>(sum / K);
            }
            for (u32 w = 0; w < KW; ++w) sign_.bits.write((w * VOCAB + i * 64) * 4, bytesOf(std::span<const u32>(word.data() + w * 64, 64)));
            sign_.scale.write(i * 64 * 4, bytesOf(std::span<const float>(sc.data(), 64))); });
    }
    void loadMtp() {
        const std::function<std::string(const char*)> n = [](const char* s) { return std::format("blk.40.{}", s); }; const auto& te = g.t("token_embd.weight"); ensure(te.ty == Ty::Bf16 || te.ty == Ty::Q8_0, "BF16 or Q8 embeddings expected for the drafts"); Mtp m; const usize row = te.rowBytes(); m.emb = gpu.alloc(VOCAB * row, Kind::Vram);
        parallelFor(256, [&](usize k) { std::vector<u8> b(1024 * row); g.readAt(te, k * b.size(), b); m.emb.write(k * b.size(), b); });
        m.eh = loadMat({n("nextn.eh_proj.weight")}, o.mode); m.ne = vec(n("nextn.enorm.weight")); m.nh = vec(n("nextn.hnorm.weight")); m.norm = vec(n("attn_norm.weight")); m.qkv = loadMat({n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")}, o.mode); m.small = loadMat({n("indexer.attn_k.weight"), n("indexer.proj.weight")}, Mode::Exact); m.wo = loadMat({n("attn_output.weight")}, o.mode);
        m.mix = loadMqa(n); m.fnorm = vec(n("ffn_norm.weight")); m.up = loadMat({n("ffn_up_shexp.weight")}, o.mode); m.down = loadDown(n("ffn_down_shexp.weight")); m.moe = loadMoe(n, false); m.onorm = vec(n("nextn.shared_head_norm.weight")); if (!sieve_) m.head = loadMat({"output.weight"}, o.mode); mtp_ = std::move(m);
    }
    void allocate() {
        const usize n = o.ub; ensure(n % 16 == 0 && n >= 32, "--ub must be a multiple of 16, 32 or more"); const auto fh = [&](usize k) { return gpu.alloc(n * k * 6, Kind::Vram); }; const auto f = [&](usize k) { return gpu.alloc(n * k * 4, Kind::Vram); }; auto& t = tmp_;
        const usize most = o.seats > 1 ? WORDS : 4; t.pa = gpu.alloc(most * 32 * 16 * 1024, Kind::Vram); t.pm = gpu.alloc(most * 32 * 16 * 8, Kind::Vram); t.emb = gpu.alloc(n * D * 4, Kind::Host); t.st = f(3 * D); t.xa = fh(D); t.xm = fh(D); t.xf = fh(D); t.y = f(21504); t.sm = f(256); t.conv = f(CH); t.o = f(1536); t.on = fh(4096); t.ua = f(D); t.h = fh(12288); t.us = f(D); t.ur = f(D); t.g = f(512); t.lat = fh(768); t.ids = f(10); t.w = f(10);
        t.tiles = f(40); t.sorted = f(20); t.ind = gpu.alloc(256, Kind::Vram); t.eh = gpu.alloc(std::max<usize>(4 * 40960 * 4, (n * 10 + 7680) * 4096 * 2), Kind::Vram); t.ed = gpu.alloc((n * 10 + 7680) * 768 * 4, Kind::Vram); t.lo = fh(768); t.qin = f(D); t.iq = f(512); t.score = gpu.alloc(std::min(n, PACKET) * roundUp(o.ctx, 64) * 4, Kind::Vram); t.sel = f(TOPK);
        t.logits = gpu.alloc(most * VOCAB * 4, Kind::Host); t.hid = gpu.alloc((n + 1) * D * 4, Kind::Vram); t.hsnap = each(SNAPS * D * 4); t.tok = gpu.alloc(n * 4 + 64, Kind::Host); t.ctok = gpu.alloc(256, Kind::Host); t.e2 = f(D); t.cat = fh(2 * D); t.mx = f(D); t.mr = f(D); t.mh = f(D); t.dl = gpu.alloc(VOCAB * 4, Kind::Vram); if (o.seats > 1) hold_ = each(ROWS * D * 4);
    }
    void pipelines() {
        auto& s = pipes_; const auto pipe = [&](const char* n, std::initializer_list<u32> spec, u32 sg = 64) { const std::string_view v = n; gpu.flat = v == "gdp_batch" || v == "expert_sum"; const auto r = gpu.pipe(haloSpirv(n), spec, sg); gpu.flat = false; return r; };
        for (const bool act : {false, true}) s.gemm[act] = pipe("gemm_reg", {act}, 32);
        s.mqaBatch = pipe("mqa_batch", {}, 32); s.moeUp[0] = pipe("moe_up_reg", {0}, 32); s.moeUp[1] = pipe("moe_up_reg", {1}, 32); s.moeDown = pipe("moe_down_reg", {}, 32);
        for (const u32 n : {1u, 2u, 3u, 4u, 8u}) {
            for (const Fmt f : {Fmt::Bf16, Fmt::Fp8, Fmt::I8, Fmt::Mxfp4, Fmt::I4}) for (const bool a : {false, true}) s.mm[{f, n, a}] = pipe("matmul", {static_cast<u32>(f), n, a, ahead(f, n)});
            const u32 pe = u(partsOf(Fmt::Mxfp4, n)), pi = u(partsOf(Fmt::I8, n)); if (n == 8) s.col[{n, 8}] = pipe("colmul", {2, n, 8}); for (const bool e2 : {false, true}) s.eu[{n, e2}] = pipe("expert", {3, n, 1, n <= 4 ? 1u : ahead(Fmt::Mxfp4, n), u(e2)}); s.ed[n] = pipe("expert_col", {3, n, pe}); s.col[{n, pi}] = pipe("colmul", {2, n, pi}); s.score[n] = pipe("idx_score", {0, n}); s.tiles[n] = pipe("tiles", {0, n});
        }
        for (const auto& [k, file, a, b] : {std::tuple{"stream", "stream", 1u, 8u}, {"mix", "mix", 1u, 8u}, {"sum", "expert_sum", 1u, 4u}}) for (const u32 v : {a, b}) s.sp[{k, v}] = pipe(file, {v});
        s.p["real"] = pipe("gemm_real", {0}, 32); s.p["gdp"] = pipe("gdp_batch", {}, 32); s.p["ring"] = pipe("gdp_ring", {}); s.p["wave"] = pipe("mqa_wave", {}, 32); s.p["embed"] = pipe("embed", {0, g.t("token_embd.weight").ty == Ty::Q8_0}); s.p["rows"] = pipe("rows", {2, 1, 0, 1}); s.p["moetiles"] = pipe("moetiles", {16});
        for (const auto& [k, file] : {std::pair{"conv", "gdp_conv"}, {"level", "sieve_level"}, {"sort", "sieve_sort"}, {"half", "tohalf"}, {"part", "mqa_part"}, {"comb", "mqa_comb"}, {"delta", "gdp_delta"}, {"out", "gdp_out"}, {"route", "route"}, {"kv", "kv_write"}, {"ln", "layernorm"}, {"ln_h", "layernorm_h"}, {"topk", "idx_topk"}, {"argmax", "argmax"}, {"cat", "cat"}, {"copy", "copy"}, {"steer", "steer"}, {"sign head", "sign_head"}, {"sign best", "sign_best"}}) s.p[k] = pipe(file, {});
    }

    // --- commands --------------------------------------------------------------------------------------------------------
    void submit(const Phases& ph, Profile* prof) {
        const auto us = gpu.run(ph, prof != nullptr || (probing_ && probe->levels().timings));
        if (prof) for (usize i = 0; i < us.size(); ++i) (*prof)[labels_[i]] += us[i];
        if (probing_) { steps_.clear(); if (!us.empty()) for (usize i = 0; i < us.size(); ++i) steps_.add(labels_[i], us[i]); }
    }
    std::vector<u32> drafted(const Lane& l) const { const auto w = tmp_.tok.uints(l.from + l.size).subspan(l.from + 1); return {w.begin(), w.end()}; }
    void together(std::span<const usize> seats, std::span<const u32> tokens, std::span<const usize> sizes, Profile* prof) {
        ensure(!seats.empty() && seats.size() <= batchSeats() && tokens.size() == seats.size(), "batch of {} conversations", seats.size()); ensure(!probe && steering() == 0 && !raw, "conversations that move together are neither watched nor steered"); kept_[seat_] = {pos, slot_, row_, owed_}; shared_.clear(); usize t = 0;
        for (usize j = 0; j < seats.size(); ++j) { const usize k = seats[j]; ensure(k < o.seats && !std::ranges::contains(seats.first(j), k), "conversation {}, out of range or given twice", k); const auto& p = kept_[k]; ensure(p.pos + sizes[j] <= o.ctx, "context full ({} tokens)", o.ctx); ensure(tokens[j] < VOCAB, "token outside the vocabulary"); shared_.push_back({k, p.pos, p.slot, t, sizes[j]}); t += sizes[j]; }
        ensure(t <= WORDS && (t <= 4 || !filtered()), "step of {} words", t); const auto home = [&](usize k) { return k == seat_ ? tmp_.hid.addr : of(hold_, k); }; const auto row = [](usize i) { return i * D * 4; }; struct Back { usize& few; ~Back() { few = 4; } } back{few_}; few_ = WORDS; Phases ph; labels_.clear(); usize used = 0;
        const bool aside = row_ != 0 && !std::ranges::contains(seats, seat_); if (aside) ph.push_back({copy(tmp_.hid.addr, of(hold_, seat_), ROWS * D)});
        for (usize j = 0; j < seats.size(); ++j) { const u32 w = tokens[j]; const usize to = shared_[j].from; if (mtp_) tmp_.tok.write(to * 4, bytesOf(std::span(&w, 1))); else tmp_.emb.write(row(to), bytesOf(g.rows(g.t("token_embd.weight"), w, 1))); }
        if (mtp_) {
            for (const auto& l : shared_) if (auto& p = kept_[l.seat]; l.size == 1 && p.row != 0) { const usize a = p.owed.size(); if (a > 0) { const Intake f{tmp_.ctok.addr + used * 4, home(l.seat) + row(p.row), {l.seat, p.pos - 1 - a, 0, 0, a}}; tmp_.ctok.write(used * 4, bytesOf(p.owed)); used += a; mtpKeys(ph, a, {&f, 1}); } ph.push_back({copy(home(l.seat) + row(p.row + a), home(l.seat), D)}); p.row = 0; p.owed.clear(); }
            draftAll(ph, used, home); labels_.assign(ph.size(), "draft");
        }
        record(ph, t, t, shared_); std::vector<Intake> late; if (mtp_) for (const auto& l : shared_) if (l.size == 1 && l.pos > 0) late.push_back({tmp_.tok.addr + l.from * 4, home(l.seat), {l.seat, l.pos - 1, 0, late.size(), 1}}); if (!late.empty()) mtpKeys(ph, late.size(), late);
        Phase out, in; if (aside) in.push_back(copy(of(hold_, seat_), tmp_.hid.addr, ROWS * D)); for (const auto& l : shared_) { const usize to = l.size > 1; out.push_back(copy(tmp_.hid.addr + row(1 + l.from), of(hold_, l.seat) + row(to), l.size * D)); if (l.seat == seat_) in.push_back(copy(of(hold_, l.seat) + row(to), tmp_.hid.addr + row(to), l.size * D)); }
        if (!forgetful) { ph.push_back(std::move(out)); if (!in.empty()) ph.push_back(std::move(in)); } labels_.resize(ph.size(), "mtp"); submit(ph, prof);
        for (const auto& l : shared_) { auto& p = kept_[l.seat]; p.pos += l.size; p.slot = (p.slot + l.size) % 5; } const auto& p = kept_[seat_]; pos = p.pos; slot_ = p.slot; row_ = p.row; owed_ = p.owed;
    }
    void note(usize nlog) { for (usize i = 0; i < nlog; ++i) steps_.kept[i] = kept(i); probe->finish(steps_); }
    void beginProbe(usize t, bool speculative) { probing_ = probe && probe->begin(t, pos, speculative); }

    u64 hx(u64 x, usize cols) const { return x + o.ub * cols * 4; }
    Cmd half(u64 x, usize cols, usize from, usize t) const { const usize n = t * cols / 4; return go(pipes_["half"], Pc().p(x + from * cols * 4).p(hx(x, cols)).u(u(n)), ceilDiv(n, 512), 1); }
    Cmd copy(u64 a, u64 b, usize n) const { return go(pipes_["copy"], Pc().p(a).p(b), ceilDiv(n, 64), 1); }
    Phase gemm(const Mat& m, u64 xh, u64 y, usize t, usize ys, bool act) const {
        Phase v;
        for (usize b = 0; b < t; b += PACKET) { const usize n = std::min(PACKET, t - b); v.push_back(go(pipes_.gemm.at(act), Pc().p(m.w.addr).p(m.s.addr).p(xh + b * m.cols * 2).p(y + b * ys * (act ? 2 : 4)).u(u(m.cols)).u(u(m.rows)).u(u(n)).u(u(m.cols)).u(u(ys)).u(0x44444444u), ceilDiv(n, 128), ceilDiv(m.rows, 128))); } return v;
    }
    Phase real(const Mat& m, u64 x, u64 xh, u64 y, usize t, usize ys) const {
        if (batched(m, t)) return gemm(m, xh, y, t, ys, false); /* a file whose router is not BF16 */ if (!wide(t) || m.fmt != Fmt::Bf16 || m.byColumn) return {mul(m, x, y, t, ys, false)}; Phase v;
        for (usize b = 0; b < t; b += PACKET) { const usize n = std::min(PACKET, t - b); v.push_back(go(pipes_["real"], Pc().p(m.w.addr).p(m.s.addr).p(xh + b * m.cols * 2).p(y + b * ys * 4).u(u(m.cols)).u(u(m.rows)).u(u(n)).u(u(m.cols)).u(u(ys)).u(0x44444444u), ceilDiv(n, 128), ceilDiv(m.rows, 64))); } return v;
    }
    /// y[t] = W x[t]
    Cmd mul(const Mat& m, u64 x, u64 y, usize t, usize ys, bool act) const {
        const u32 n = width(t); if (m.byColumn) { const usize k = partsOf(m.fmt, t); return go(pipes_.col.at({n, u(k)}), Pc().p(m.w.addr).p(m.s.addr).p(x).p(y).u(u(m.cols)).u(u(m.rows)).u(u(t)), m.rows / 256 * k, ceilDiv(t, n)); }
        return go(pipes_.mm.at({m.fmt, n, act}), Pc().p(m.w.addr).p(m.s.addr).p(x).p(y).u(u(m.cols)).u(u(m.rows)).u(u(t)).u(u(m.cols)).u(u(ys)), ceilDiv(m.rows, 64), ceilDiv(t, n));
    }
    Phase prod(Phase& pre, const Mat& m, u64 x, usize from, u64 y, usize t, usize ys, bool ready = false) const { if (!batched(m, t)) return {mul(m, x + from * m.cols * 4, y, t, ys, false)}; if (ready) return gemm(m, hx(x, m.cols) + from * m.cols * 2, y, t, ys, false); pre.push_back(half(x, m.cols, from, t)); return gemm(m, hx(x, m.cols), y, t, ys, false); }

    struct Write { u64 a; std::optional<u64> b; Vec3 keep, write; }; struct Read { u64 norm, to; Vec3 weights; int half = 0; /* 1: also in f16, 2: in f16 only */ };
    Cmd stream(usize t, usize sp, const std::optional<Write>& w, const std::optional<Read>& a, const std::optional<Read>& b, usize from = 0) const {
        const u32 flags = (w ? 1 : 0) | (w && w->b ? 2 : 0) | (a ? 4 : 0) | (b ? 8 : 0) | (a && a->half ? 16 : 0) | (b && b->half ? 32 : 0) | (a && a->half == 2 ? 64 : 0) | (b && b->half == 2 ? 128 : 0); const Vec3 z{}; const Write w0 = w.value_or(Write{0, {}, z, z}); const Read ra = a.value_or(Read{0, 0, z}), rb = b.value_or(Read{0, 0, z});
        return go(pipes_.sp.at({"stream", u(sp)}), Pc().p(tmp_.st.addr + from * 3 * D * 4).p(w0.a).p(w0.b.value_or(0)).p(ra.norm).p(ra.to).p(rb.norm).p(rb.to).f(w0.keep).f(w0.write).f(ra.weights).f(rb.weights).u(flags).u(u(o.ub)), t, 1);
    }
    Cmd cache(const Mqa& m, const Lane& l) const { const auto& b = tmp_; return go(pipes_["kv"], Pc().p(b.y.addr + l.from * 21504 * 4 + 4096 * 4).p(b.sm.addr + l.from * 256 * 4).p(m.kn.addr).p(m.knb.addr).p(of(m.kc, l.seat)).p(of(m.vc, l.seat)).p(of(m.ic, l.seat)).p(of(m.vt, l.seat)).u(u(l.pos)).u(21504).u(256), l.size, 1); }
    /// Embedding + hidden state -> input of the MTP block -> K, V and indexer key for `t` positions.
    void mtpKeys(Phases& ph, usize t, u64 ids, u64 h, usize mpos) const {
        if (t > PACKET) { for (const auto& [b, n] : packets(t)) mtpKeys(ph, n, ids + b * 4, h + b * D * 4, mpos + b); return; }
        const Intake one{ids, h, {seat_, mpos, 0, 0, t}}; mtpKeys(ph, t, {&one, 1});
    }
    void mtpKeys(Phases& ph, usize t, std::span<const Intake> who) const {
        const auto& b = tmp_; const auto& m = *mtp_; const auto& x = m.mix; const auto add = [&](Phase&& pre, Phase&& c) { if (!pre.empty()) ph.push_back(std::move(pre)); ph.push_back(std::move(c)); };
        Phase in, cat, kv, first; for (const auto& [ids, h, l] : who) in.push_back(go(pipes_["embed"], Pc().p(ids).p(m.emb.addr).p(b.e2.addr + l.from * D * 4).p(shown_.addr), l.size, 1)); ph.push_back(std::move(in)); for (const auto& [ids, h, l] : who) cat.push_back(go(pipes_["cat"], Pc().p(b.e2.addr + l.from * D * 4).p(h).p(m.ne.addr).p(m.nh.addr).p(b.cat.addr + l.from * 2 * D * 4), l.size, 1)); ph.push_back(std::move(cat));
        { Phase pre; auto c = prod(pre, m.eh, b.cat.addr, 0, b.mx.addr, t, D); add(std::move(pre), std::move(c)); }
        ph.push_back({go(pipes_.sp.at({"mix", 1}), Pc().p(b.mx.addr).p(0).p(0).p(0).p(m.norm.addr).p(b.xa.addr).p(m.moe.norm.addr).p(b.xm.addr).u(8), t, 1)});
        { Phase pre; auto c = prod(pre, m.qkv, b.xa.addr, 0, b.y.addr, t, 21504); c.push_back(mul(m.small, b.xa.addr, b.sm.addr, t, 256, false)); add(std::move(pre), std::move(c)); }
        for (usize i = 0; i < who.size(); ++i) (std::ranges::any_of(who.first(i), [&](const Intake& f) { return f.lane.seat == who[i].lane.seat; }) ? first : kv).push_back(cache(x, who[i].lane)); if (!first.empty()) ph.push_back(std::move(first)); ph.push_back(std::move(kv));
    }
    /// One draft token: `t` rows to catch up, of which only the last goes to the head; writes the argmax to `dst`.
    void draft(Phases& ph, usize t, u64 ids, u64 h, usize mpos, u64 dst) const {
        mtpKeys(ph, t, ids, h, mpos); const auto& b = tmp_; const auto& m = *mtp_; const auto& x = m.mix; const auto at = [&](const Buf& k, usize s) { return k.addr + (t - 1) * 4 * s; }; const usize last = mpos + t - 1;
        Phases a(1); if (last + 1 > TOPK) { a[0].push_back(go(pipes_["ln"], Pc().p(at(b.xa, D)).p(x.qn.addr).p(x.qnb.addr).p(b.qin.addr), 1, 1)); a.push_back({mul(x.qb, b.qin.addr, b.iq.addr, 1, 512, false)}); for (auto& c : index(x.ic, at(b.sm, 256), {seat_, last, 0, 0, 1})) a.push_back(std::move(c)); a.emplace_back(); }
        { auto v = attention(at(b.y, 21504), x, {seat_, last, 0, 0, 1}); a.back().insert(a.back().end(), v[0].begin(), v[0].end()); for (usize i = 1; i < v.size(); ++i) a.push_back(std::move(v[i])); }
        a.push_back({mul(m.wo, b.on.addr, b.ua.addr, 1, D, false)}); a.push_back({go(pipes_.sp.at({"mix", 1}), Pc().p(at(b.mx, D)).p(b.ua.addr).p(0).p(b.mr.addr).p(m.fnorm.addr).p(b.xf.addr).p(0).p(0).u(5), 1, 1)});
        a.push_back({mul(m.up, b.xf.addr, b.h.addr, 1, 4096, true)}); a.push_back({mul(m.down, b.h.addr, b.us.addr, 1, D, false)});
        auto r = experts(m.moe, at(b.xm, D), 1);
        if (a.size() > r.size()) {
            const usize sh = a.size() - r.size();
            for (usize i = 0; i < r.size(); ++i) { const usize j = i < 2 ? i : i + sh; a[j].insert(a[j].end(), r[i].begin(), r[i].end()); }
        } else {
            for (usize i = 0; i < r.size(); ++i) if (i < a.size()) a[i].insert(a[i].end(), r[i].begin(), r[i].end()); else a.push_back(std::move(r[i]));
        }
        for (auto& c : a) ph.push_back(std::move(c));
        ph.push_back({go(pipes_.sp.at({"mix", m.down.byColumn ? u(partsOf(m.down.fmt, 1)) : 1}), Pc().p(b.mr.addr).p(b.us.addr).p(b.ur.addr).p(0).p(m.onorm.addr).p(b.mh.addr).p(0).p(0).u(3), 1, 1)});
        if (signs_) {
            ph.push_back({go(pipes_["sign head"], Pc().p(sign_.bits.addr).p(sign_.scale.addr).p(sign_.places.addr).p(b.mh.addr).p(sign_.list.addr), 80, 1)});
            Cmd exact = go(pipes_["rows"], Pc().p(head_->w.addr).p(head_->s.addr).p(b.mh.addr).p(sign_.val.addr).p(sign_.list.addr).u(u(D)).u(u(VOCAB)).u(1).u(u(D)).u(u(VOCAB)), Sign::FOUND / 64, 1);
           
            ph.push_back({std::move(exact)}); ph.push_back({go(pipes_["sign best"], Pc().p(sign_.val.addr).p(sign_.list.addr).p(dst), 1, 1)});
        } else { ph.push_back({mul(m.head ? *m.head : sieve_->m, b.mh.addr, b.dl.addr, 1, VOCAB, false)}); ph.push_back({go(pipes_["argmax"], Pc().p(b.dl.addr).p(dst).u(u(VOCAB)), 1, 1)}); }
    }
    void draftAll(Phases& ph, usize used, const std::function<u64(usize)>& home) const {
        const auto& b = tmp_; const auto& m = *mtp_; const auto& x = m.mix; const auto row = [](usize i) { return i * D * 4; }; std::vector<const Lane*> was;
        for (usize r = 0;; ++r) {
            std::vector<const Lane*> on; for (const auto& l : shared_) if (l.size > r + 1) on.push_back(&l); if (on.empty()) return; const usize n = on.size(); usize t = n; std::vector<Intake> who; std::vector<Lane> last;
            for (usize i = 0; i < n; ++i) {
                const auto& l = *on[i]; const auto& p = kept_[l.seat]; const usize a = r ? 0 : p.owed.size(); last.push_back({l.seat, l.pos - 1 + r, 0, i, 1}); who.push_back({b.tok.addr + (l.from + r) * 4, r ? b.mh.addr + row(static_cast<usize>(std::ranges::find(was, on[i]) - was.begin())) : home(l.seat) + row(p.row + a), last.back()}); if (a == 0) continue;
                b.ctok.write(used * 4, bytesOf(p.owed)); Intake f{b.ctok.addr + used * 4, home(l.seat) + row(p.row), {l.seat, l.pos - 1 - a, 0, t, a}}; used += a; if (t + a <= WORDS) { who.push_back(f); t += a; } else { f.lane.from = 0; mtpKeys(ph, a, {&f, 1}); }
            }
            mtpKeys(ph, t, who); was = on; Phases a(1); auto [chosen, heads] = attend(x, last);
            if (std::ranges::any_of(last, beyond)) { a[0].push_back(go(pipes_["ln"], Pc().p(b.xa.addr).p(x.qn.addr).p(x.qnb.addr).p(b.qin.addr), n, 1)); a.push_back({mul(x.qb, b.qin.addr, b.iq.addr, n, 512, false)}); for (auto& c : chosen) a.push_back(std::move(c)); a.emplace_back(); }
            a.back().insert(a.back().end(), heads[0].begin(), heads[0].end()); for (usize i = 1; i < heads.size(); ++i) a.push_back(std::move(heads[i]));
            a.push_back({mul(m.wo, b.on.addr, b.ua.addr, n, D, false)}); a.push_back({go(pipes_.sp.at({"mix", 1}), Pc().p(b.mx.addr).p(b.ua.addr).p(0).p(b.mr.addr).p(m.fnorm.addr).p(b.xf.addr).p(0).p(0).u(5), n, 1)}); a.push_back({mul(m.up, b.xf.addr, b.h.addr, n, 4096, true)}); a.push_back({mul(m.down, b.h.addr, b.us.addr, n, D, false)});
            auto e = experts(m.moe, b.xm.addr, n); const usize hold = n > 1 ? 3 : 2, shift = a.size() > e.size() ? a.size() - e.size() : 0; for (usize i = 0; i < e.size(); ++i) { const usize j = i < hold ? i : i + shift; if (j < a.size()) a[j].insert(a[j].end(), e[i].begin(), e[i].end()); else a.push_back(std::move(e[i])); } for (auto& c : a) ph.push_back(std::move(c));
            ph.push_back({go(pipes_.sp.at({"mix", m.down.byColumn ? u(partsOf(m.down.fmt, n)) : 1}), Pc().p(b.mr.addr).p(b.us.addr).p(b.ur.addr).p(0).p(m.onorm.addr).p(b.mh.addr).p(0).p(0).u(3), n, 1)}); Phase find, exact, best;
            for (usize i = 0; i < n; ++i) {
                const u64 h = b.mh.addr + row(i), to = b.tok.addr + (on[i]->from + r + 1) * 4, list = sign_.list.addr + i * (8 + Sign::FOUND) * 4, val = sign_.val.addr + i * Sign::FOUND * 4;
                if (!signs_) { ph.push_back({mul(m.head ? *m.head : sieve_->m, h, b.dl.addr, 1, VOCAB, false)}); ph.push_back({go(pipes_["argmax"], Pc().p(b.dl.addr).p(to).u(u(VOCAB)), 1, 1)}); continue; }
                find.push_back(go(pipes_["sign head"], Pc().p(sign_.bits.addr).p(sign_.scale.addr).p(sign_.places.addr).p(h).p(list), 80, 1)); exact.push_back(go(pipes_["rows"], Pc().p(head_->w.addr).p(head_->s.addr).p(h).p(val).p(list).u(u(D)).u(u(VOCAB)).u(1).u(u(D)).u(u(VOCAB)), Sign::FOUND / 64, 1)); best.push_back(go(pipes_["sign best"], Pc().p(val).p(list).p(to), 1, 1));
            }
            if (signs_) { ph.push_back(std::move(find)); ph.push_back(std::move(exact)); ph.push_back(std::move(best)); }
        }
    }
    std::array<Phase, 2> index(const Buf& ic, u64 sm, const Lane& l) const {
        const auto& b = tmp_; const u32 n = width(l.size), cap = u(roundUp(o.ctx, 64)); const u64 score = b.score.addr + l.from * cap * 4;
        return {Phase{go(pipes_.score.at(n), Pc().p(b.iq.addr + l.from * 512 * 4).p(sm).p(of(ic, l.seat)).p(score).u(u(l.pos)).u(u(l.size)).u(512).u(256).u(128).u(cap), ceilDiv(l.pos + l.size, 256), ceilDiv(l.size, n))}, Phase{go(pipes_["topk"], Pc().p(score).p(b.sel.addr + l.from * TOPK * 4).u(u(l.pos)).u(cap), l.size, 1)}};
    }
    Phases attention(u64 q, const Mqa& m, const Lane& l) const {
        const auto& b = tmp_; const u64 kc = of(m.kc, l.seat), vc = of(m.vc, l.seat); const usize at = l.pos, t = l.size;
        if (t > 4 && at + t <= WAVE) return {{go(pipes_["wave"], Pc().p(q).p(kc).p(of(m.vt, l.seat)).p(b.sel.addr).p(b.on.addr).u(u(at)).u(21504).u(u(t)), t, 1)}};
        const u64 pa = b.pa.addr + l.from * 32 * 16 * 1024, pm = b.pm.addr + l.from * 32 * 16 * 8;
        if (t > 4) return {{go(pipes_.mqaBatch, Pc().p(q).p(kc).p(vc).p(kc).p(vc).p(b.sel.addr).p(b.on.addr).u(u(at)).u(21504).u(u(t)), t, 1)}};
        return {{go(pipes_["part"], Pc().p(q).p(kc).p(vc).p(b.sel.addr + l.from * TOPK * 4).p(pa).p(pm).u(u(at)).u(21504), ceilDiv(std::min(at + t, TOPK), 64), t)}, {go(pipes_["comb"], Pc().p(pa).p(pm).p(b.on.addr + l.from * 4096 * 4).u(u(at)), 16, t)}};
    }
    static bool beyond(const Lane& l) { return l.pos + l.size > TOPK; }
    std::pair<std::array<Phase, 2>, Phases> attend(const Mqa& m, std::span<const Lane> who) const {
        std::pair<std::array<Phase, 2>, Phases> r; auto& [chosen, heads] = r; for (const auto& x : who) {
            if (beyond(x)) { auto c = index(m.ic, tmp_.sm.addr + x.from * 256 * 4, x); for (usize k = 0; k < 2; ++k) std::ranges::move(c[k], std::back_inserter(chosen[k])); }
            auto c = attention(tmp_.y.addr + x.from * 21504 * 4, m, x); heads.resize(c.size()); for (usize k = 0; k < c.size(); ++k) std::ranges::move(c[k], std::back_inserter(heads[k]));
        } return r;
    }
    /// Chain of the routed experts, from the routing to the way back up to the width of the model.
    Phases experts(const Moe& e, u64 xm, usize t, bool ready = false) const {
        const auto& b = tmp_; const u32 n = wide(t) ? 8 : std::min(u(t), 4u); Phases m; Phase pre; auto dn = prod(pre, e.down, xm, 0, b.lat.addr, t, 768, ready); if (!pre.empty()) m.push_back(std::move(pre)); for (auto& x : real(e.gate, xm, hx(xm, D), b.g.addr, t, 512)) dn.push_back(std::move(x)); m.push_back(std::move(dn));
        const u64 inv = b.sorted.addr + o.ub * 40; m.push_back({go(pipes_["route"], Pc().p(b.g.addr).p(e.bias.addr).p(b.ids.addr).p(b.w.addr).p(b.tiles.addr).p(b.sorted.addr).p(b.ind.addr).u(u(t)), t, 1)});
        const auto indirect = [&](VkPipeline p, Pc&& pc, u64 off) { Cmd c{p, std::move(pc)}; c.indirect = b.ind.buf; c.offset = off; return c; }; const auto base = [&](const Mat& k, u64 x, u64 y) { return Pc().p(k.w.addr).p(k.s.addr).p(x).p(y).p(b.tiles.addr).p(b.sorted.addr).u(u(k.cols)).u(u(k.rows)); };
        if (wide(t)) {
            m.push_back({go(pipes_["moetiles"], Pc().p(b.ids.addr).p(b.tiles.addr).p(b.sorted.addr).p(inv).p(b.ind.addr).u(u(t * 10)), 1, 1), half(b.lat.addr, 768, 0, t)});
            m.push_back({indirect(pipes_.moeUp[e.eu.e2], base(e.eu, hx(b.lat.addr, 768), b.eh.addr), 0)}); m.push_back({indirect(pipes_.moeDown, base(e.ed, b.eh.addr, b.ed.addr), 12)});
        } else {
            if (t > 1) m.push_back({go(pipes_.tiles.at(n), Pc().p(b.ids.addr).p(b.tiles.addr).p(b.sorted.addr).p(b.ind.addr).u(u(t * 10)), 1, 1)});
            const auto ex = [&](VkPipeline p, const Mat& k, u64 x, u64 y, u64 off) { auto c = base(k, x, y); c = std::move(c).u(u(t)); if (!k.byColumn) c = std::move(c).u(u(k.cols)).u(u(k.rows)).u(10); return indirect(p, std::move(c), off); };
            m.push_back({ex(pipes_.eu.at({n, e.eu.e2}), e.eu, b.lat.addr, b.eh.addr, 0)}); m.push_back({ex(pipes_.ed.at(n), e.ed, b.eh.addr, b.ed.addr, 12)});
        }
        m.push_back({go(pipes_.sp.at({"sum", u(partsOf(Fmt::Mxfp4, t))}), Pc().p(b.ed.addr).p(b.w.addr).p(e.rnorm.addr).p(b.lo.addr).p(inv), t, 1)});
        Phase pre2; auto c = prod(pre2, e.up, b.lo.addr, 0, b.ur.addr, t, D); if (!pre2.empty()) m.push_back(std::move(pre2)); m.push_back(std::move(c)); return m;
    }
    /// Output head for `n` states at `x`.
    void headCommands(Phases& out, u64 x, usize n) const {
        if (!head_) return; const auto& h = *head_; if (!filtered() || n > 4) { out.push_back({mul(h, x, tmp_.logits.addr, n, VOCAB, false)}); return; } const auto& c = *sieve_; const float f[2] = {*margin, c.nmax};
        out.push_back({mul(c.m, x, c.app.addr, n, VOCAB, false)}); out.push_back({go(pipes_["level"], Pc().p(c.app.addr).p(x).p(h.w.addr).p(h.s.addr).p(c.list.addr).u(u(VOCAB)).u(u(D)).u(u(STEP)).f(f), n, 1)});
        out.push_back({go(pipes_["sort"], Pc().p(c.app.addr).p(c.err.addr).p(c.list.addr).u(u(VOCAB)).u(u(STEP)).u(u(CAP)), VOCAB / 1024, n)}); Phase exact;
        for (usize i = 0; i < n; ++i) { const u64 l = i * STEP * 4; Cmd k{pipes_["rows"], Pc().p(h.w.addr).p(h.s.addr).p(x + i * D * 4).p(c.val.addr + i * CAP * 4).p(c.list.addr + l).u(u(D)).u(u(VOCAB)).u(1).u(u(D)).u(u(VOCAB))}; k.indirect = c.list.buf; k.offset = l + 4; exact.push_back(std::move(k)); } out.push_back(std::move(exact));
    }

    void record(Phases& out, usize t, usize nlog, std::span<const Lane> lanes = {}) {
        const auto& b = tmp_; auto lab = labels_; lab.resize(out.size(), "mtp"); const auto push = [&](std::string_view n, Phase&& c) { out.push_back(std::move(c)); lab.push_back(n); };
        if (mtp_) push("streams", {go(pipes_["embed"], Pc().p(b.tok.addr).p(mtp_->emb.addr).p(b.emb.addr).p(shown_.addr), t, 1)});
        std::optional<Write> pending = Write{b.emb.addr, {}, Vec3{}, Vec3{1, 1, 1}}; usize sp = 1; Probe* look = probing_ ? probe.get() : nullptr; usize ear = 0;
        // the state after block i is in `st` from the stream command of the next block until its second one: the probes read it in between
        const auto after = [&](Phase& to, usize i) { if (look) { look->state(to, i, b.st.addr); if (const auto x = look->hidden(i)) to.push_back(stream(t, 1, {}, Read{onorm_.addr, *x, oread_}, {})); if (const auto x = look->lensRow(i)) to.push_back(stream(1, 1, {}, Read{onorm_.addr, *x, oread_}, {}, look->lensToken())); if (const auto x = look->pathRow(i, 1)) to.push_back(stream(1, 1, {}, Read{onorm_.addr, *x, oread_}, {}, look->lensToken())); look->flows(to, i, b.st.addr); if (i + 1 == layers_.size()) for (usize k = 0; k < look->choiceRows(); ++k) to.push_back(stream(1, 1, {}, Read{onorm_.addr, look->choiceRow(k), oread_}, {}, look->choiceToken(k))); } };
        for (usize il = 0; il < layers_.size(); ++il) {
            const auto& l = layers_[il]; const Moe* moe = l.ffn && l.ffn->moe ? &*l.ffn->moe : nullptr; if (raw && il == 0) pending.reset();
            if (il > 0 && steering() != 0 && *steered_ == il - 1) { push("streams", {stream(t, sp, pending, {}, {})}); push("steering", {go(pipes_["steer"], Pc().p(b.st.addr).p(push_.addr).f(std::array{strength_}), t, 1)}); pending.reset(); sp = 1; }
            const auto coop = [&](const Mat& k) { return wide(t) && !k.byColumn && (k.fmt == Fmt::I8 || k.fmt == Fmt::Bf16); }; const int ha = batched(l.qkv, t) ? (!look && coop(l.small) && (l.gdp || pos + t <= TOPK) ? 2 : 1) : coop(l.small), hm = !moe ? 0 : batched(moe->down, t) ? (!look && coop(moe->gate) ? 2 : 1) : coop(moe->gate);
            push("streams", {stream(t, sp, pending, Read{l.norm.addr, b.xa.addr, l.read, ha}, moe ? std::optional(Read{moe->norm.addr, b.xm.addr, moe->read, hm}) : std::nullopt)});
            std::vector<std::pair<std::string_view, Phase>> a; const auto add = [&](std::string_view n, Phase&& c) { a.emplace_back(n, std::move(c)); }; const auto addPre = [&](Phase&& c) { if (!c.empty()) add("f16 conversion", std::move(c)); };
            const auto split = packets(t);
            for (usize i = 0; i < split.size(); ++i) {
                const auto [from, n] = split[i]; const u64 xo = from * D * 4; const usize at = pos + from, slot = (slot_ + i) % 5; const Lane self{seat_, at, slot, 0, n}; const auto who = lanes.empty() ? std::span(&self, 1) : lanes;
                Phase pre; auto c = prod(pre, l.qkv, b.xa.addr, from, b.y.addr, n, 21504, batched(l.qkv, t)); addPre(std::move(pre)); auto sm = real(l.small, b.xa.addr + xo, hx(b.xa.addr, D) + from * D * 2, b.sm.addr, n, 256); c.push_back(std::move(sm[0]));
                if (l.gdp) {
                    const auto& m = *l.gdp; add("projections", std::move(c));
                    if (wide(n)) {
                        add("gdp", {go(pipes_["gdp"], Pc().p(b.y.addr).p(m.conv.addr).p(own(m.ring)).p(b.sm.addr).p(m.a.addr).p(m.dt.addr).p(own(m.state)).p(b.o.addr).u(u(n)).u(u(at)).u(u(slot)).u(21504).u(256), 4, 24)});
                        add("gdp", {go(pipes_["ring"], Pc().p(b.y.addr).p(own(m.ring)).u(u(n)).u(u(at)).u(21504), 66, 8)});
                    } else {
                        Phase conv, delta; for (const auto& x : who) {
                            conv.push_back(go(pipes_["conv"], Pc().p(b.y.addr + x.from * 21504 * 4).p(m.conv.addr).p(of(m.ring, x.seat)).p(b.conv.addr + x.from * CH * 4).u(u(x.size)).u(u(x.pos)).u(21504), 168, 1));
                            delta.push_back(go(pipes_["delta"], Pc().p(b.conv.addr + x.from * CH * 4).p(b.sm.addr + x.from * 256 * 4).p(m.a.addr).p(m.dt.addr).p(of(m.state, x.seat)).p(b.o.addr + x.from * 1536 * 4).u(u(x.size)).u(u(x.slot)).u(256), 384, 1));
                        }
                        add("gdp conv", std::move(conv)); add("gdp delta", std::move(delta));
                    }
                    add("gdp output", {go(pipes_["out"], Pc().p(b.o.addr).p(b.y.addr + CH * 4).p(m.onorm.addr).p(b.on.addr).u(21504), 24, n)});
                    if (look && i + 1 == split.size()) look->gdpState(a.back().second, il, own(m.state), slot, n);
                } else {
                    const auto& m = *l.mqa; const bool distant = std::ranges::any_of(who, beyond); const bool qh = batched(m.qb, n); if (distant) c.push_back(go(pipes_[qh ? "ln_h" : "ln"], Pc().p(b.xa.addr + xo).p(m.qn.addr).p(m.qnb.addr).p(b.qin.addr), n, 1)); add("projections", std::move(c));
                    Phase v; for (const auto& x : who) v.push_back(cache(m, x)); if (distant) for (auto& x : qh ? gemm(m.qb, b.qin.addr, b.iq.addr, n, 512, false) : Phase{mul(m.qb, b.qin.addr, b.iq.addr, n, 512, false)}) v.push_back(std::move(x)); add("cache kv", std::move(v));
                    auto [chosen, heads] = attend(m, who);
                    if (distant) for (auto& x : chosen) add("indexer", std::move(x)); for (auto& x : heads) add("attention", std::move(x));
                    if (look && distant && i + 1 == split.size()) look->selection(a.back().second, il, b.sel.addr, n);
                    if (look && i + 1 == split.size()) { const usize k = t <= 4 ? look->lensToken() : n - 1; look->threads(a.back().second, il, b.y.addr + k * 21504 * 4, own(m.kc), own(m.vc), b.sel.addr + k * TOPK * 4, at + k + 1); }
                }
                Phase pre2; auto w = prod(pre2, l.wo, b.on.addr, 0, b.ua.addr + xo, n, D); addPre(std::move(pre2)); add("projections", std::move(w));
            }
            if (il > 0) after(a.front().second, il - 1);
            Phases m;
            if (l.ffn) {
                const auto& f = *l.ffn; const Mat* d = f.downBatch && batched(*f.downBatch, t) && batched(f.up, t) ? &*f.downBatch : nullptr; add("streams", {stream(t, 1, Write{b.ua.addr, {}, l.keep, l.write}, Read{f.norm.addr, b.xf.addr, f.read, d ? 2 : 0}, {})}); const usize next = a.size();
                if (d) { const u64 hh = hx(b.h.addr, f.up.rows); for (const auto& [from, n] : packets(t)) { add("ffn", gemm(f.up, hx(b.xf.addr, D) + from * D * 2, hh, n, f.up.rows, true)); add("ffn", gemm(*d, hh, b.us.addr + from * D * 4, n, D, false)); if (look && from + n == t) look->units(a.back().second, il, hh, f.up.rows, n, true); } }
                else { add("ffn", {mul(f.up, b.xf.addr, b.h.addr, t, f.up.rows, true)}); add("ffn", {mul(f.down, b.h.addr, b.us.addr, t, D, false)}); if (look) look->units(a.back().second, il, b.h.addr, f.up.rows, t, false); }
                if (look) if (const auto x = look->pathRow(il, 0)) a[next].second.push_back(stream(1, 1, {}, Read{onorm_.addr, *x, oread_}, {}, look->lensToken()));
                if (moe) { m = experts(*moe, b.xm.addr, t, batched(moe->down, t)); if (ear_.buf && t == 1) m.back().push_back(copy(b.ed.addr, ear_.addr + ear * 40 * 768 * 4, 40 * 768)); ++ear; if (look) { look->routes(m.back(), il, b.ids.addr, b.w.addr); if (t <= 4) look->expertUnits(m.back(), il, b.eh.addr); } }
                sp = f.down.byColumn && !d ? partsOf(f.down.fmt, t) : 1; pending = Write{b.us.addr, f.moe ? std::optional(b.ur.addr) : std::nullopt, f.keep, f.write};
            } else { sp = 1; pending = Write{b.ua.addr, {}, l.keep, l.write}; }
            if (serial_) { // one label per stage
                static constexpr std::string_view big[] = {"f16 conversion", "moe router+latent", "moe choice", "moe sort", "moe up", "moe down", "moe sum", "f16 conversion", "moe latent output"}, small[] = {"moe router+latent", "moe choice", "moe sort", "moe up", "moe down", "moe sum", "moe latent output"};
                const auto names = wide(t) ? std::span<const std::string_view>(big) : std::span<const std::string_view>(small); const usize k = m.size(); for (usize i = 0; i < k; ++i) { const usize j = k >= 7 || i < 2 ? i : i + 1; add(j < names.size() ? names[j] : "moe", std::move(m[i])); } m.clear();
            }
            if (!wide(t) && !m.empty() && a.size() > m.size()) {
                const usize sh = a.size() - m.size(), hk = t > 1 ? 3 : 2;
                for (usize i = 0; i < m.size(); ++i) { const usize j = i < hk ? i : i + sh; a[j].second.insert(a[j].second.end(), m[i].begin(), m[i].end()); }
                for (auto& [nm, cs] : a) push(nm, std::move(cs));
            } else {
                for (usize i = 0; i < std::max(a.size(), m.size()); ++i) {
                    if (i >= a.size()) { push("experts", std::move(m[i])); continue; }
                    if (i < m.size()) a[i].second.insert(a[i].second.end(), m[i].begin(), m[i].end()); push(a[i].first, std::move(a[i].second));
                }
            }
        }
        push("streams", {stream(t, sp, pending, Read{onorm_.addr, b.hid.addr + D * 4, oread_}, {})}); view_ = t + 1 - nlog; const usize before = out.size(); if (nlog > 0) headCommands(out, b.hid.addr + view_ * D * 4, nlog); lab.resize(out.size(), "head");
        if (look) {
            if (out.size() == before) push("probes", {});
            after(out[before], layers_.size() - 1);
            if (const auto x = look->lensStates()) {
                const usize n = look->lensRows(); if (batched(*head_, n)) { const u64 h = *x + roundUp(n, 16) * D * 4; push("probes", {go(pipes_["half"], Pc().p(*x).p(h).u(u(n * D / 4)), ceilDiv(n * D / 4, 512), 1)}); push("probes", gemm(*head_, h, look->lensLogits(), n, VOCAB, false)); }
                else push("probes", {mul(*head_, *x, look->lensLogits(), n, VOCAB, false)});
                push("probes", look->lensBest());
            }
        }
        labels_ = std::move(lab);
    }
};

} // namespace halo
