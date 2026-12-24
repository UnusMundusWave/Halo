// Author: UnusMundusWave
//
// Halo — reference: forward pass on the CPU in f32, written straight from the specification. Slow and simple: it judges the GPU.
module;
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <format>
#include <fstream>
#include <immintrin.h>
#include <numeric>
#include <span>
#include <string>
#include <vector>
export module halo.reference;
import halo.util;
import halo.gguf;

namespace halo::reference {
constexpr usize D = 3072, CH = 16896;
using Vec = std::vector<float>;

float dot(const float* a, const float* b, usize n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0; usize i = 0; for (; i + 16 <= n; i += 16) { s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i))); s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8))); }
    alignas(32) float t[16]; _mm256_store_ps(t, s0); _mm256_store_ps(t + 8, s1); float s = 0; for (const float x : t) s += x; float r = 0; for (; i < n; ++i) r += a[i] * b[i]; return s + r;
}
/// y = W x for every row of x.
Vec mul(const Gguf& g, const std::string& n, const Vec& x) {
    const auto& t = g.t(n); const usize c = t.cols(), r = t.rows(), tt = x.size() / c; Vec y(tt * r);
    parallelFor(ceilDiv(r, 64), [&](usize b) { const usize k = std::min<usize>(64, r - b * 64); const auto w = g.rows(t, b * 64, k); for (usize i = 0; i < tt; ++i) for (usize j = 0; j < k; ++j) y[i * r + b * 64 + j] = dot(&w[j * c], &x[i * c], c); }); return y;
}
void rms(std::span<float> x, std::span<const float> w) { const usize n = w.size(); for (usize i = 0; i + n <= x.size(); i += n) { float s = 0; for (usize j = 0; j < n; ++j) s += x[i + j] * x[i + j]; const float k = 1.f / std::sqrt(s / static_cast<float>(n) + 1e-5f); for (usize j = 0; j < n; ++j) x[i + j] *= k * w[j]; } }
void act(std::span<float> x) { for (float& v : x) { const float r = 16.f * std::tanh(std::max(v, 0.f) / 16.f); v = r * r; } }
float silu(float x) { return x / (1.f + std::exp(-x)); }
float sig(float x) { return 1.f / (1.f + std::exp(-x)); }
void l2(float* x, usize n) { const float k = 1.f / std::sqrt(dot(x, x, n) + 1e-6f); for (usize i = 0; i < n; ++i) x[i] *= k; }
void ln(Vec& x, const Vec& w, const Vec& b) { const usize n = w.size(); for (usize i = 0; i + n <= x.size(); i += n) { float* r = &x[i]; float s = 0; for (usize j = 0; j < n; ++j) s += r[j]; const float m = s / static_cast<float>(n); for (usize j = 0; j < n; ++j) r[j] -= m; const float k = 1.f / std::sqrt(dot(r, r, n) / static_cast<float>(n) + 1e-6f); for (usize j = 0; j < n; ++j) r[j] = r[j] * k * w[j] + b[j]; } }
} // namespace halo::reference

export namespace halo::reference {

/// [non-zero, total, useful pairs of columns, pairs, useful blocks of 32, blocks] per kind (0 shared, 1 dense, 2 routed); [3]: experts in common with the previous token.
inline std::array<std::array<std::atomic<u64>, 6>, 4> activity{};
}
namespace halo::reference {
void count(usize kind, const Vec& h) { const auto c = [&](usize n) { u64 k = 0; for (usize i = 0; i < h.size(); i += n) k += std::any_of(h.begin() + i, h.begin() + std::min(i + n, h.size()), [](float v) { return v != 0; }); return k; }; const u64 n = h.size(), v[6] = {c(1), n, c(2), n / 2, c(32), n / 32}; for (usize i = 0; i < 6; ++i) activity[kind][i] += v[i]; }

Vec gdp(const Gguf& g, usize il, const Vec& x, usize t) {
    const auto w = [&](const char* s) { return std::format("blk.{}.{}.weight", il, s); }; const auto q = mul(g, w("attn_q"), x), k = mul(g, w("attn_k"), x), v = mul(g, w("attn_v"), x), z = mul(g, w("attn_gate"), x), al = mul(g, w("ssm_alpha"), x), be = mul(g, w("ssm_beta"), x);
    const auto a = g.all(w("ssm_a")), dt = g.all(std::format("blk.{}.ssm_dt.bias", il)), cv = g.all(w("ssm_conv1d")); Vec raw((t + 3) * CH), s(24 * 64 * 128), o(t * 1536), m(CH);
    for (usize i = 0; i < t; ++i) { float* r = &raw[(i + 3) * CH]; std::copy_n(&q[i * 3072], 3072, r); std::copy_n(&k[i * 9216], 9216, r + 3072); std::copy_n(&v[i * 4608], 4608, r + 12288); }
    const float scale = std::pow(128.f, -0.5f);
    for (usize i = 0; i < t; ++i) {
        for (usize c = 0; c < CH; ++c) { float y = 0; for (usize j = 0; j < 4; ++j) y += raw[(i + j) * CH + c] * cv[c * 4 + j]; m[c] = silu(y); } for (usize r = 0; r < 12288; r += 128) l2(&m[r], 128);
        parallelFor(24, [&](usize h) {
            const float y = al[i * 24 + h] + dt[h], e = std::exp(a[h] * (y > 20.f ? y : std::log(1.f + std::exp(y)))); float* sh = &s[h * 8192]; for (usize c = 0; c < 8192; ++c) sh[c] *= e;
            for (usize j = 0; j < 3; ++j) { const usize u = j * 24 + h; const float b = sig(be[i * 72 + u]); const float* kk = &m[3072 + u * 128]; for (usize c = 0; c < 64; ++c) { float* r = sh + c * 128; const float d = b * (m[12288 + u * 64 + c] - dot(r, kk, 128)); for (usize n = 0; n < 128; ++n) r[n] += d * kk[n]; } }
            for (usize c = 0; c < 64; ++c) o[i * 1536 + h * 64 + c] = dot(sh + c * 128, &m[h * 128], 128) * scale * silu(z[i * 1536 + h * 64 + c]);
        });
    }
    const Vec one(64, 1.f); rms(o, one); const auto n = g.all(w("ssm_norm")); for (usize i = 0; i < o.size(); ++i) o[i] *= n[i % 1536]; return mul(g, w("attn_output"), o);
}
Vec mqa(const Gguf& g, usize il, const Vec& x, usize t) {
    const auto w = [&](const char* s) { return std::format("blk.{}.{}.weight", il, s); }; const auto b = [&](const char* s) { return std::format("blk.{}.{}.bias", il, s); }; const auto q = mul(g, w("attn_q"), x), k = mul(g, w("attn_k"), x), v = mul(g, w("attn_v"), x);
    // beyond 2048 positions the indexer chooses: sum over 4 heads of weight * relu(q.k)
    Vec iq, ik, hw; if (t > 2048) { auto y = x; ln(y, g.all(w("indexer.q_norm")), g.all(b("indexer.q_norm"))); iq = mul(g, w("indexer.attn_q_b"), y); ik = mul(g, w("indexer.attn_k"), x); ln(ik, g.all(w("indexer.k_norm")), g.all(b("indexer.k_norm"))); hw = mul(g, w("indexer.proj"), x); }
    Vec o(t * 4096);
    parallelFor(t, [&](usize i) {
        std::vector<u32> sel(i + 1); std::iota(sel.begin(), sel.end(), 0u);
        if (i >= 2048) { Vec s(i + 1); for (usize j = 0; j <= i; ++j) { float y = 0; for (usize h = 0; h < 4; ++h) y += hw[i * 4 + h] * std::max(dot(&iq[i * 512 + h * 128], &ik[j * 128], 128), 0.f); s[j] = y; } std::ranges::sort(sel, [&](u32 a, u32 c) { return s[a] > s[c] || (s[a] == s[c] && a < c); }); sel.resize(2048); std::ranges::sort(sel); }
        Vec p(sel.size()); for (usize h = 0; h < 16; ++h) { float mx = -FLT_MAX; for (usize n = 0; n < sel.size(); ++n) { p[n] = dot(&q[i * 4096 + h * 256], &k[sel[n] * 256], 256) / 16.f; mx = std::max(mx, p[n]); } float s = 0; for (const float y : p) s += std::exp(y - mx); for (usize n = 0; n < sel.size(); ++n) { const float e = std::exp(p[n] - mx) / s; float* r = &o[i * 4096 + h * 256]; const float* y = &v[sel[n] * 256]; for (usize c = 0; c < 256; ++c) r[c] += e * y[c]; } }
    });
    return mul(g, w("attn_output"), o);
}
} // namespace halo::reference

export namespace halo::reference {

/// Blocks [first, last) applied to given streams (T, 3, D), from an empty state.
inline Vec blocks(const Gguf& g, Vec st, usize first, usize last) {
    const usize t = st.size() / (3 * D);
    const auto read = [&](const std::string& wn, const std::string& nn) { const auto w = g.all(wn), n = g.all(nn); Vec x(t * D); for (usize i = 0; i < t; ++i) for (usize s = 0; s < 3; ++s) for (usize c = 0; c < D; ++c) x[i * D + c] += w[s] * st[(i * 3 + s) * D + c]; rms(x, n); return x; };
    const auto write = [&](const std::string& mn, const std::string& wn, const Vec& u) { const auto m = g.all(mn), w = g.all(wn); for (usize i = 0; i < t; ++i) for (usize s = 0; s < 3; ++s) for (usize c = 0; c < D; ++c) { float& v = st[(i * 3 + s) * D + c]; v = v * m[s * 4] + w[s] * u[i * D + c]; } };
    for (usize il = first; il < last; ++il) {
        const auto w = [&](const char* s) { return std::format("blk.{}.{}.weight", il, s); }; const auto x = read(w("hc_attn_read"), w("attn_norm")); const bool moe = g.has(w("ffn_gate_inp")); const auto xm = moe ? read(w("hc_moe_read"), w("ffn_pre_exp_norm")) : Vec{};
        write(w("hc_attn_mix"), w("hc_attn_write"), g.has(w("ssm_a")) ? gdp(g, il, x, t) : mqa(g, il, x, t)); if (!g.has(w("ffn_norm"))) continue;
        auto h = mul(g, w(moe ? "ffn_up_shexp" : "ffn_up"), read(w("hc_ffn_read"), w("ffn_norm"))); act(h); count(moe ? 0 : 1, h); auto u = mul(g, w(moe ? "ffn_down_shexp" : "ffn_down"), h);
        if (moe) {
            const auto lg = mul(g, w("ffn_gate_inp"), xm), bias = g.all(std::format("blk.{}.exp_probs_b.bias", il)), lat = mul(g, w("ffn_latent_down"), xm); Vec o(t * 768); std::vector<u32> prev; const auto &eu = g.t(w("ffn_up_exps")), &ed = g.t(w("ffn_down_exps"));
            for (usize i = 0; i < t; ++i) {
                Vec s(512); for (usize e = 0; e < 512; ++e) s[e] = sig(lg[i * 512 + e]); std::vector<u32> id(512); std::iota(id.begin(), id.end(), 0u); std::ranges::sort(id, [&](u32 a, u32 b) { const float p = s[a] + bias[a], q = s[b] + bias[b]; return p > q || (p == q && a < b); }); id.resize(10);
                if (i > 0) { activity[3][0] += static_cast<u64>(std::ranges::count_if(id, [&](u32 e) { return std::ranges::contains(prev, e); })); activity[3][1] += 10; } prev = id; float sum = 0; for (const u32 e : id) sum += s[e]; std::vector<Vec> outs(10);
                parallelFor(10, [&](usize r) { const u32 e = id[r]; const auto a = g.rows(eu, e * 4096ull, 4096); Vec hh(4096); for (usize j = 0; j < 4096; ++j) hh[j] = dot(&a[j * 768], &lat[i * 768], 768); act(hh); count(2, hh); const auto b = g.rows(ed, e * 768ull, 768); outs[r].resize(768); for (usize j = 0; j < 768; ++j) outs[r][j] = dot(&b[j * 4096], hh.data(), 4096) * s[e] / sum * 3.16f; });
                for (const auto& r : outs) for (usize c = 0; c < 768; ++c) o[i * 768 + c] += r[c];
            }
            rms(o, g.all(w("ffn_routed_norm"))); const auto r = mul(g, w("ffn_latent_up"), o); for (usize i = 0; i < u.size(); ++i) u[i] += r[i];
        }
        write(w("hc_ffn_mix"), w("hc_ffn_write"), u);
    }
    return st;
}
/// Residual streams (T, 3, D) after `layers` blocks, from an empty state.
inline Vec streams(const Gguf& g, std::span<const u32> tokens, usize layers) { const auto& te = g.t("token_embd.weight"); Vec st; st.reserve(tokens.size() * 3 * D); for (const u32 k : tokens) { const auto r = g.rows(te, k, 1); for (int s = 0; s < 3; ++s) st.insert(st.end(), r.begin(), r.end()); } return blocks(g, std::move(st), 0, layers); }
/// Logits of every position from `from`, one after the other. HALO_ETATS=file writes the states given to the head.
inline Vec logitsFrom(const Gguf& g, const Vec& st, usize from) {
    const auto r = g.all("hc_head_read.weight"); const usize t = st.size() / (3 * D); Vec x((t - from) * D); for (usize i = from; i < t; ++i) for (usize c = 0; c < D; ++c) { float y = 0; for (usize s = 0; s < 3; ++s) y += r[s] * st[(i * 3 + s) * D + c]; x[(i - from) * D + c] = y; }
    rms(x, g.all("output_norm.weight")); if (const auto f = env("HALO_ETATS"); !f.empty()) std::ofstream(f, std::ios::binary).write(reinterpret_cast<const char*>(x.data()), static_cast<std::streamsize>(x.size() * 4)); return mul(g, "output.weight", x);
}
inline Vec logits(const Gguf& g, const Vec& st) { return logitsFrom(g, st, st.size() / (3 * D) - 1); }

} // namespace halo::reference
