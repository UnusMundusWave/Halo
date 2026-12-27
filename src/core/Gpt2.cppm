// Author: UnusMundusWave
//
// Halo — GPT-2 (2019): learned positions, one stream, and twelve times an attention then a dense network. Small enough for the processor, in 32 bits:
// it is the witness of the family, and its figures are compared with the reference implementation to the fourth decimal.
module;
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <format>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <immintrin.h>
export module halo.gpt2;
export import halo.model;
import halo.util;
import halo.gguf;

namespace halo {

float dot(const float* a, const float* b, usize n) {
    __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()}; usize i = 0;
    for (; i + 32 <= n; i += 32) for (usize k = 0; k < 4; ++k) s[k] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8 * k), _mm256_loadu_ps(b + i + 8 * k), s[k]);
    alignas(32) float t[8]; _mm256_store_ps(t, _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]))); float r = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]; for (; i < n; ++i) r += a[i] * b[i]; return r;
}
void add(float* y, const float* x, float k, usize n) { const __m256 w = _mm256_set1_ps(k); usize i = 0; for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i))); for (; i < n; ++i) y[i] += k * x[i]; }

} // namespace halo

export namespace halo {

class Gpt2 final : public Model {
public:
    explicit Gpt2(const Gguf& g, usize ctx) {
        ensure(g.text("general.architecture") == "gpt2", "a GPT-2 file expected"); auto& p = plan_; p.architecture = "gpt2"; p.title = g.text("general.name"); p.width = g.num("gpt2.embedding_length"); p.blocks = g.num("gpt2.block_count"); p.heads = g.num("gpt2.attention.head_count"); p.context = g.num("gpt2.context_length");
        for (usize b = 0; b < p.blocks; ++b) { p.writes.push_back({b, Part::Attention, 2 * b}); p.writes.push_back({b, Part::Dense, 2 * b + 1}); p.units.push_back(static_cast<u32>(4 * p.width)); } p.probes = "norms,timings,words,choices,units,latent,path,attention,pushes";
        const usize D = p.width; ensure(p.heads > 0 && D % p.heads == 0, "{} heads for a state of {}", p.heads, D); ctx_ = std::min(ctx, p.context); words_ = g.all("token_embd.weight"); places_ = g.all("position_embd.weight"); p.words = words_.size() / D; ensure(places_.size() == p.context * D, "positions");
        out_ = norm(g, "output_norm", D); for (usize b = 0; b < p.blocks; ++b) { const auto n = [&](const char* s) { return std::format("blk.{}.{}", b, s); }; blocks_.push_back({norm(g, n("attn_norm"), D), mat(g, n("attn_qkv"), D, 3 * D), mat(g, n("attn_output"), D, D), norm(g, n("ffn_norm"), D), mat(g, n("ffn_up"), D, 4 * D), mat(g, n("ffn_down"), 4 * D, D), std::vector<float>(ctx_ * D), std::vector<float>(ctx_ * D)}); }
        if (g.has("output.weight")) head_ = g.all("output.weight"); last_.resize(D); logits_.resize(4 * p.words);
    }
    const Plan& plan() const override { return plan_; }
    usize context() const override { return ctx_; }
    usize batch() const override { return 256; }
    void reset() override { pos = 0; }
    std::span<const float> step(std::span<const u32> tokens, usize nlog, Profile* = nullptr) override {
        const usize t = tokens.size(), D = plan_.width, H = plan_.heads, W = D / H; ensure(t >= 1 && t <= batch() && nlog <= std::min<usize>(t, 4), "batch of {} tokens", t); ensure(pos + t <= ctx_, "context full ({} tokens)", ctx_);
        ensure(std::ranges::all_of(tokens, [&](u32 k) { return k < plan_.words; }), "token outside the vocabulary"); std::optional<Frame> f; const auto began = std::chrono::steady_clock::now(); if (levels_.any()) f = begin(tokens);
        std::vector<float> x(t * D), q(t * 3 * D); for (usize i = 0; i < t; ++i) for (usize k = 0; k < D; ++k) x[i * D + k] = words_[tokens[i] * D + k] + places_[(pos + i) * D + k];
        for (usize b = 0; b < blocks_.size(); ++b) {
            auto& l = blocks_[b]; const bool threads = f && levels_.threads == static_cast<int>(b);
            parallelFor(t, [&](usize i) { std::vector<float> n(D); l.before.of(&x[i * D], n.data()); l.qkv.of(n.data(), &q[i * 3 * D]); std::copy_n(&q[(i * 3 + 1) * D], D, &l.keys[(pos + i) * D]); std::copy_n(&q[(i * 3 + 2) * D], D, &l.values[(pos + i) * D]); });
            std::vector<float> seen; if (threads) seen.resize(H * (pos + t));
            parallelFor(t, [&](usize i) {
                std::vector<float> y(D), o(D), w(pos + i + 1); const float s = 1 / std::sqrt(static_cast<float>(W));
                for (usize h = 0; h < H; ++h) { float top = -1e30f; for (usize k = 0; k < w.size(); ++k) top = std::max(top, w[k] = dot(&q[i * 3 * D + h * W], &l.keys[k * D + h * W], W) * s); float z = 0; for (float& v : w) z += v = std::exp(v - top); for (usize k = 0; k < w.size(); ++k) add(&y[h * W], &l.values[k * D + h * W], w[k] / z, W); if (threads && i + 1 == t) for (usize k = 0; k < w.size(); ++k) seen[h * w.size() + k] = w[k] / z; }
                l.out.of(y.data(), o.data()); add(&x[i * D], o.data(), 1, D);
            });
            if (f) { point(*f, b, 0, x, t); if (threads) attention(*f, seen); }
            parallelFor(t, [&](usize i) { std::vector<float> n(D), h(4 * D), o(D); l.middle.of(&x[i * D], n.data()); l.up.of(n.data(), h.data()); for (float& v : h) v = .5f * v * (1 + std::tanh(.7978845608f * (v + .044715f * v * v * v))); if (f && levels_.units == static_cast<int>(b) && i + 1 == t) units(*f, h); if (f && levels_.pushes && i + 1 == t) pushes(*f, b, h); l.down.of(h.data(), o.data()); add(&x[i * D], o.data(), 1, D); });
            if (f) { point(*f, b, 1, x, t); norms(*f, b, x, t); }
        }
        std::copy_n(&x[(t - 1) * D], D, last_.data()); for (usize i = 0; i < nlog; ++i) scores(&x[(t - nlog + i) * D], &logits_[i * plan_.words]);
        if (f) { if (levels_.timings) f->info.add("whole step", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count()); choices(*f, x, t); finish(std::move(*f)); } pos += t; return std::span(logits_).first(nlog * plan_.words);
    }
    std::span<const float> again() override { ensure(pos > 0, "nothing read yet"); scores(last_.data(), logits_.data()); return std::span(logits_).first(plan_.words); }
    std::span<const float> logitsOf(usize i) const override { return std::span(logits_).subspan(i * plan_.words, plan_.words); }
    /// The keys and values of a prefix are never written again by what follows it: only the position and the last state are to be kept.
    void snapshot(usize k, std::optional<usize> restore) override { ensure(k < SNAPS, "snapshot {}", k); if (restore) { pos = *restore; last_ = saved_[k]; } else saved_[k] = last_; }
    void look(const ProbeLevels& v) override {
        if (v.pushes && force_.empty()) for (const auto& l : blocks_) { auto& f = force_.emplace_back(4 * plan_.width); for (usize r = 0; r < plan_.width; ++r) for (usize k = 0; k < f.size(); ++k) f[k] += l.down.w[r * f.size() + k] * l.down.w[r * f.size() + k]; for (float& x : f) x = std::sqrt(x); }
        const std::scoped_lock l(reading_); levels_ = v; frames_.clear();
    }
    bool frame(Frame& f) override { const std::scoped_lock l(reading_); if (frames_.empty()) return false; f = std::move(frames_.front()); frames_.pop_front(); return true; }
    u64 published() const override { return seq_; }
    std::string device() const override { return "processor"; }
    std::string formats() const override { return "F32"; }
    std::vector<float> wordVector(u32 id) const override { const auto& h = head(); const auto at = h.begin() + static_cast<std::ptrdiff_t>(id * plan_.width); return {at, at + static_cast<std::ptrdiff_t>(plan_.width)}; }

private:
    struct Norm { std::vector<float> gain, shift; float eps; void of(const float* x, float* y) const { const usize n = gain.size(); double m = 0, v = 0; for (usize i = 0; i < n; ++i) m += x[i]; m /= static_cast<double>(n); for (usize i = 0; i < n; ++i) v += (x[i] - m) * (x[i] - m); const auto s = static_cast<float>(1 / std::sqrt(v / static_cast<double>(n) + eps)); for (usize i = 0; i < n; ++i) y[i] = (x[i] - static_cast<float>(m)) * s * gain[i] + shift[i]; } };
    struct Mat { std::vector<float> w, bias; usize in; void of(const float* x, float* y) const { for (usize r = 0; r < bias.size(); ++r) y[r] = dot(&w[r * in], x, in) + bias[r]; } };
    struct Block { Norm before; Mat qkv, out; Norm middle; Mat up, down; std::vector<float> keys, values; };
    Plan plan_; usize ctx_ = 0; std::vector<float> words_, places_, head_, last_, logits_; Norm out_; std::vector<Block> blocks_; std::array<std::vector<float>, SNAPS> saved_; ProbeLevels levels_; std::mutex reading_; std::deque<Frame> frames_; u64 seq_ = 0; std::vector<std::vector<float>> force_; // [block][unit] length of what a unit writes

    static Norm norm(const Gguf& g, const std::string& n, usize d) { Norm r{g.all(n + ".weight"), g.all(n + ".bias"), 1e-5f}; ensure(r.gain.size() == d && r.shift.size() == d, "{}", n); return r; }
    static Mat mat(const Gguf& g, const std::string& n, usize in, usize rows) { Mat m{g.all(n + ".weight"), g.all(n + ".bias"), in}; ensure(m.w.size() == in * rows && m.bias.size() == rows, "{}", n); return m; }
    const std::vector<float>& head() const { return head_.empty() ? words_ : head_; }
    void scores(const float* x, float* y) const { const usize D = plan_.width; std::vector<float> n(D); out_.of(x, n.data()); const auto& h = head(); parallelFor(ceilDiv(plan_.words, 1024), [&](usize k) { for (usize i = k * 1024; i < std::min(plan_.words, (k + 1) * 1024); ++i) y[i] = dot(&h[i * D], n.data(), D); }); }

    // --- probes: the state is always given as the head would read it
    Frame begin(std::span<const u32> tokens) { Frame f; const usize t = tokens.size(), B = plan_.blocks, D = plan_.width; f.pos = pos; f.t = f.accepted = t; f.blocks = B; f.width = D; f.heads = plan_.heads; f.streams = 1; f.levels = levels_; f.tokens.assign(tokens.begin(), tokens.end()); f.lensToken = t - 1; if (levels_.path) f.path.resize(B * 2 * D); if (levels_.norms) f.norms.resize(B * t * 2); if (levels_.latent >= 0) f.latent.resize(t * D); return f; }
    void best(std::vector<Unit>& to, const float* x) const { std::vector<float> y(plan_.words); scores(x, y.data()); std::vector<u32> o(y.size()); std::iota(o.begin(), o.end(), 0u); std::ranges::partial_sort(o, o.begin() + Frame::LENS, std::greater{}, [&](u32 i) { return y[i]; }); double z = 0; for (const float v : y) z += std::exp(static_cast<double>(v) - y[o[0]]); for (usize k = 0; k < Frame::LENS; ++k) to.push_back({o[k], static_cast<float>(y[o[k]] - y[o[0]] - std::log(z))}); }
    void point(Frame& f, usize b, usize half, std::span<const float> x, usize t) const { const usize D = plan_.width; if (levels_.path) out_.of(&x[(t - 1) * D], &f.path[(b * 2 + half) * D]); if (half == 0) return; if (levels_.lens) best(f.lens, &x[(t - 1) * D]); if (levels_.latent == static_cast<int>(b)) for (usize i = 0; i < t; ++i) out_.of(&x[i * D], &f.latent[i * D]); }
    void norms(Frame& f, usize b, std::span<const float> x, usize t) const { if (!levels_.norms) return; const usize D = plan_.width; for (usize i = 0; i < t; ++i) { const float n = std::sqrt(dot(&x[i * D], &x[i * D], D)); float* o = &f.norms[(b * t + i) * 2]; o[0] = n / std::sqrt(static_cast<float>(D)); o[1] = n; } }
    static void units(Frame& f, std::span<const float> h) { std::vector<u32> o(h.size()); std::iota(o.begin(), o.end(), 0u); const usize n = std::min(Frame::UNITS, o.size()); std::ranges::partial_sort(o, o.begin() + static_cast<std::ptrdiff_t>(n), std::greater{}, [&](u32 i) { return std::fabs(h[i]); }); for (usize k = 0; k < n; ++k) f.units.push_back({o[k], h[o[k]]}); }
    void pushes(Frame& f, usize b, std::span<const float> h) const { std::vector<float> v(h.size()); float all = 0; for (usize i = 0; i < v.size(); ++i) all += v[i] = std::fabs(h[i]) * force_[b][i]; std::vector<u32> o(v.size()); std::iota(o.begin(), o.end(), 0u); std::ranges::partial_sort(o, o.begin() + Frame::PUSHES, std::greater{}, [&](u32 i) { return v[i]; }); for (usize k = 0; k < Frame::PUSHES; ++k) f.pushes.push_back({o[k], v[o[k]]}); f.pushed.push_back(all); }
    void attention(Frame& f, std::span<const float> w) const { const usize n = w.size() / plan_.heads; for (usize h = 0; h < plan_.heads; ++h) { std::vector<u32> o(n); std::iota(o.begin(), o.end(), 0u); const usize m = std::min(Frame::THREADS, n); std::ranges::partial_sort(o, o.begin() + static_cast<std::ptrdiff_t>(m), std::greater{}, [&](u32 i) { return w[h * n + i]; }); for (usize k = 0; k < Frame::THREADS; ++k) f.threads.push_back(k < m ? Thread{o[k], w[h * n + o[k]], {}} : Thread{}); } }
    void choices(Frame& f, std::span<const float> x, usize t) const { if (!levels_.choices) return; const usize rows = t <= 4 ? t : 1; f.choiceFrom = t - rows; for (usize i = t - rows; i < t; ++i) best(f.choices, &x[i * plan_.width]); }
    void finish(Frame f) { const std::scoped_lock l(reading_); f.seq = ++seq_; if (frames_.size() >= 16) frames_.pop_front(); frames_.push_back(std::move(f)); }
};

} // namespace halo
