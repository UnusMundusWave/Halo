// Author: UnusMundusWave
//
// Halo — quant: weight formats and their layout for the GPU.
// Every function gives the same bytes as the original engine: `halo-mistral digests` prints them.
module;
#include <format>
#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <span>
#include <utility>
#include <vector>
export module halo.quant;
import halo.util;

export namespace halo {

enum class Fmt : u32 { Bf16 = 0, Fp8 = 1, I8 = 2, Mxfp4 = 3, I4 = 4 };
constexpr const char* name(Fmt f) { constexpr const char* n[] = {"Bf16", "Fp8", "I8", "Mxfp4", "I4"}; return n[static_cast<u32>(f)]; }

inline float pow2(int e) { return std::ldexp(1.f, e); }
inline float bits(u32 b) { return std::bit_cast<float>(b); }
inline u32 bits(float f) { return std::bit_cast<u32>(f); }
/// Half away from zero, as `f32::round`.
inline float roundAway(float x) { const __m128 v = _mm_set_ss(x), h = _mm_or_ps(_mm_and_ps(v, _mm_set_ss(-0.f)), _mm_set_ss(0.49999997f)); return _mm_cvtss_f32(_mm_round_ss(v, _mm_add_ss(v, h), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)); }
inline __m256 roundAway(__m256 v) { const __m256 h = _mm256_or_ps(_mm256_and_ps(v, _mm256_set1_ps(-0.f)), _mm256_set1_ps(0.49999997f)); return _mm256_round_ps(_mm256_add_ps(v, h), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); }

inline float half(u16 h) {
    const u32 s = (static_cast<u32>(h) >> 15) << 31, e = (h >> 10) & 31, m = h & 1023u;
    if (e == 0) { const float v = static_cast<float>(m) * pow2(-24); return s ? -v : v; }
    return bits(s | (e == 31 ? 0x7F800000u | m << 13 : (e + 112) << 23 | m << 13));
}
/// Rounds to the nearest, ties to even, towards BF16.
inline u16 toHalf(float x) {
    const u32 b = bits(x), sign = b >> 16 & 0x8000, m = b & 0x7FFFFF; const int e = static_cast<int>(b >> 23 & 255) - 112; if (e >= 31) return static_cast<u16>(sign | 0x7C00); if (e < -10) return static_cast<u16>(sign);
    const u32 whole = e > 0 ? static_cast<u32>(e) << 23 | m : m | 0x800000, down = e > 0 ? 13 : static_cast<u32>(14 - e), r = whole >> down, rest = whole & ((1u << down) - 1), mid = 1u << (down - 1); return static_cast<u16>(sign | (r + (rest > mid || (rest == mid && (r & 1)))));
}
inline u16 bf16(float x) { const u32 b = bits(x), h = b >> 16, l = b & 0xFFFF; return static_cast<u16>(h + (l > 0x8000 || (l == 0x8000 && (h & 1)))); }
inline float bf16v(float x) { return bits(static_cast<u32>(bf16(x)) << 16); }
inline float fp8Dec(u8 b) {
    const int e = (b >> 3) & 15; const auto m = static_cast<float>(b & 7);
    const float v = e == 0 ? m * pow2(-9) : (8.f + m) * pow2(e - 10);
    return b & 128 ? -v : v;
}
/// Rounds to the nearest, ties to even, towards FP8 E4M3 (|x| <= 448).
inline u8 fp8Enc(float x) {
    const u8 s = std::signbit(x) ? 128 : 0; const float a = std::min(std::fabs(x), 448.f);
    const int e = std::max(static_cast<int>(bits(a) >> 23) - 127, -6), q = _mm_cvtss_si32(_mm_set_ss(a * pow2(3 - e))); // 0..=16
    return s | static_cast<u8>(std::max(((e + 7 - 1) << 3) + q, 0));
}
/// Smallest power of two s such that amax / s <= 448.
inline float fp8Scale(float amax) { return amax == 0 ? pow2(-100) : bits((bits(amax / 448.f) + 0x7FFFFF) & 0x7F800000u); }

struct Tile { std::vector<u8> w, s; };
constexpr std::pair<usize, usize> sizes(usize rows, usize cols, Fmt f) {
    const usize r = roundUp(rows, 64);
    switch (f) { case Fmt::Bf16: return {r * cols * 2, 0}; case Fmt::Fp8: case Fmt::I8: return {r * cols, r * cols / 16}; case Fmt::Mxfp4: return {r * cols / 2, r * cols / 32}; default: return {r * cols / 2, r * cols / 16}; }
}

inline float absMax(const float* k) { __m256 m = _mm256_setzero_ps(); const __m256 a = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)); for (int i = 0; i < 32; i += 8) m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(k + i), a)); alignas(32) float v[8]; _mm256_store_ps(v, m); return *std::max_element(v, v + 8); }
/// 32 values divided by the scale, rounded and clamped to [lo, hi].
inline void quantise(const float* k, float sc, float lo, float hi, float* o) { const __m256 d = _mm256_set1_ps(sc), l = _mm256_set1_ps(lo), h = _mm256_set1_ps(hi); for (int i = 0; i < 32; i += 8) _mm256_storeu_ps(o + i, _mm256_min_ps(_mm256_max_ps(roundAway(_mm256_div_ps(_mm256_loadu_ps(k + i), d)), l), h)); }
/// Scale of a block of 32 values in INT8, as the shader reads it.
inline float scaleI8(float a) { const float v = bf16v(a / 127.f); return bf16v(v == 0 ? 1e-30f : v); }
inline void put16(u8* p, u16 v) { std::memcpy(p, &v, 2); }

inline void paired(std::span<u8> w) { for (usize i = 0; i + 3 < w.size(); i += 4) { const u8 b = w[i + 1]; w[i] ^= 128; w[i + 1] = w[i + 2] ^ 128; w[i + 2] = b ^ 128; w[i + 3] ^= 128; } }
/// Lays out one tile (at most 64 rows of `cols` floats). The second value tells whether the encoding is lossless.
inline std::pair<Tile, bool> packTile(std::span<const float> src, usize cols, Fmt f) {
    const usize rows = src.size() / cols; const auto [nw, ns] = sizes(64, cols, f); Tile t{std::vector<u8>(nw), std::vector<u8>(ns)}; auto& [w, s] = t; bool ok = true;
    for (usize l = 0; l < rows; ++l) {
        const float* row = src.data() + l * cols;
        if (f == Fmt::Bf16) {
            for (usize c = 0; c < cols; ++c) { const u16 b = bf16(row[c]); ok &= bits(static_cast<u32>(b) << 16) == row[c]; put16(&w[((c / 8) * 64 + l) * 16 + (c % 8) * 2], b); }
        } else if (f == Fmt::Fp8 || f == Fmt::I8) {
            for (usize b = 0; b < cols / 32; ++b) {
                const float* k = row + b * 32; const float a = absMax(k); u8* so = &s[((b / 2) * 64 + l) * 4 + (b % 2) * 2]; u8* o0 = &w[((b * 2) * 64 + l) * 16]; u8* o1 = &w[((b * 2 + 1) * 64 + l) * 16];
                if (f == Fmt::Fp8) {
                    const float sc = fp8Scale(a); put16(so, bf16(sc * 256.f));
                    for (int i = 0; i < 32; ++i) { const u8 q = fp8Enc(k[i] / sc); ok &= fp8Dec(q) * sc == k[i]; (i < 16 ? o0 : o1)[i % 16] = q; }
                } else {
                    const float sc = scaleI8(a); put16(so, bf16(sc)); float q[32]; quantise(k, sc, -127.f, 127.f, q);
                    for (int i = 0; i < 32; ++i) { ok &= q[i] * sc == k[i]; (i < 16 ? o0 : o1)[i % 16] = static_cast<u8>(static_cast<i8>(q[i])); }
                }
            }
        } else if (f == Fmt::Mxfp4) {
            for (usize b = 0; b < cols / 32; ++b) {
                static constexpr float V[8] = {0, 1, 2, 3, 4, 6, 8, 12};
                const float* k = row + b * 32; const float a = std::max(absMax(k), 1e-30f); const int e0 = static_cast<int>(std::ceil(std::log2(a / 12.f))); float best = FLT_MAX; std::array<u8, 32> keep{}; int be = 0;
                for (const int e : {e0, e0 - 1}) {
                    const float sc = pow2(e); std::array<u8, 32> q{}; float er = 0;
                    for (int i = 0; i < 32; ++i) { const float v = std::fabs(k[i]) / sc; int j = 0; for (int c = 1; c < 8; ++c) if (std::fabs(V[c] - v) < std::fabs(V[j] - v)) j = c; const float d = V[j] * sc - std::fabs(k[i]); er += d * d; q[i] = static_cast<u8>(j | (k[i] < 0 ? 8 : 0)); }
                    if (er < best) { best = er; keep = q; be = e; }
                }
                u8* o = &w[(b * 64 + l) * 16]; for (int i = 0; i < 32; ++i) o[i / 2] |= static_cast<u8>(keep[i] << (4 * (i % 2)));
                s[((b / 4) * 64 + l) * 4 + b % 4] = static_cast<u8>(std::clamp(be + 127, 0, 254)); ok = false;
            }
        } else fail("see packI4");
    }
    return {std::move(t), ok};
}

inline std::pair<Tile, std::vector<std::pair<float, float>>> packI4(std::span<const float> src, usize cols) {
    const auto [nw, ns] = sizes(64, cols, Fmt::I4); Tile t{std::vector<u8>(nw), std::vector<u8>(ns)}; auto& [w, s] = t; std::vector<std::pair<float, float>> er; const usize rows = src.size() / cols;
    for (usize l = 0; l < rows; ++l) {
        double e2 = 0, n8 = 0, n4 = 0;
        for (usize b = 0; b < cols / 32; ++b) {
            const float* k = src.data() + l * cols + b * 32; const float s8 = scaleI8(absMax(k)); alignas(32) float v8[32], v[32]; quantise(k, s8, -127.f, 127.f, v8); for (auto& x : v8) x *= s8;
            float m = v8[0]; for (int i = 1; i < 32; ++i) if (std::fabs(v8[i]) > std::fabs(m)) m = v8[i];
            float best = FLT_MAX, d = 1e-30f;
            if (m != 0) for (int q = 0; q < 16; ++q) {
                float c = bf16v(m / ((q % 2 == 0 ? -8.f : 7.f) * (0.7f + 0.04f * static_cast<float>(q))));
                for (int it = 0; it < 2; ++it) {
                    if (c == 0) break;
                    quantise(v8, c, -8.f, 7.f, v); float e = 0, sv = 0, vv = 0;
                    for (int i = 0; i < 32; ++i) { const float r = v8[i] - c * v[i]; e += r * r; sv += v8[i] * v[i]; vv += v[i] * v[i]; }
                    if (e < best) { best = e; d = c; }
                    if (vv == 0) break;
                    c = bf16v(sv / vv);
                }
            }
            d = bf16v(d); put16(&s[((b / 2) * 64 + l) * 4 + (b % 2) * 2], bf16(d)); u8* o = &w[(b * 64 + l) * 16]; quantise(v8, d, -8.f, 7.f, v);
            for (int i = 0; i < 32; ++i) { o[i / 2] |= static_cast<u8>((static_cast<u8>(static_cast<i8>(v[i])) & 15) << (4 * (i % 2))); const double x = v8[i], y = static_cast<double>(v[i]) * static_cast<double>(d); e2 += (x - y) * (x - y); n8 += x * x; n4 += y * y; }
        }
        er.emplace_back(static_cast<float>(std::sqrt(n8)) * 1.0001f, static_cast<float>((std::sqrt(e2) + 8e-5 * (std::sqrt(n8) + std::sqrt(n4))) * 1.0001));
    }
    return {std::move(t), std::move(er)};
}

/// Rearranges MXFP4 rows of ggml (blocks of 17 bytes) without decoding them.
inline Tile packMxfp4(std::span<const u8> src, usize cols) {
    const usize rb = cols / 32 * 17, rows = src.size() / rb, tiles = ceilDiv(rows, 64); const auto [tw, ts] = sizes(64, cols, Fmt::Mxfp4); Tile o{std::vector<u8>(tw * tiles), std::vector<u8>(ts * tiles)};
    const auto nib = [](u64 x) { return static_cast<u32>(_pext_u64(x, 0x0F0F0F0F0F0F0F0Full)); };
    for (usize r = 0; r < rows; ++r) {
        const usize t = r / 64, l = r % 64;
        for (usize b = 0; b < cols / 32; ++b) {
            const u8* k = src.data() + r * rb + b * 17; u64 a, c; std::memcpy(&a, k + 1, 8); std::memcpy(&c, k + 9, 8);
            const u32 v[4] = {nib(a), nib(c), nib(a >> 4), nib(c >> 4)}; std::memcpy(&o.w[t * tw + (b * 64 + l) * 16], v, 16);
            o.s[t * ts + ((b / 4) * 64 + l) * 4 + b % 4] = k[0] ? k[0] - 1 : 0;
        }
    }
    return o;
}
/// Rearranges MXFP4 rows and packs their scales; false when they do not fit.
/// Adapted from Gufo, Copyright (c) 2026 gufo contributors, MIT licence: see NOTICE.
inline bool packMxfp4E2(std::span<const u8> src, usize cols, std::span<u8> outW, std::span<u8> outE2) {
    const usize rb = cols / 32 * 17, rows = src.size() / rb; const auto [tw, ts] = sizes(64, cols, Fmt::Mxfp4); (void)ts;
    const auto nib = [](u64 x) { return static_cast<u32>(_pext_u64(x, 0x0F0F0F0F0F0F0F0Full)); };
    bool ok = cols == 768;
    for (usize r = 0; r < rows; ++r) {
        const usize t = r / 64, l = r % 64; u8 eb[24]{}; bool nz[24]{}; u8 lo = 255, hi = 0;
        for (usize b = 0; b < cols / 32; ++b) {
            const u8* k = src.data() + r * rb + b * 17; u64 a, c; std::memcpy(&a, k + 1, 8); std::memcpy(&c, k + 9, 8);
            const u32 v[4] = {nib(a), nib(c), nib(a >> 4), nib(c >> 4)}; std::memcpy(&outW[t * tw + (b * 64 + l) * 16], v, 16);
            if (ok) {
                const u8 e = k[0] ? k[0] - 1 : 0; eb[b] = e; nz[b] = ((v[0] | v[1] | v[2] | v[3]) & 0x77777777u) != 0;
                if (nz[b]) { lo = std::min(lo, e); hi = std::max(hi, e); }
            }
        }
        if (ok) {
            if (lo > hi) { const u32 z[2] = {0, 0}; std::memcpy(&outE2[(t * 64 + l) * 8], z, 8); }
            else if (hi - lo > 3) { ok = false; }
            else {
                u32 x = lo, y = 0;
                for (usize b = 0; b < 12; ++b) x |= (nz[b] ? static_cast<u32>(eb[b] - lo) : 0u) << (8 + 2 * b);
                for (usize b = 12; b < 24; ++b) y |= (nz[b] ? static_cast<u32>(eb[b] - lo) : 0u) << (2 * (b - 12));
                const u32 pk[2] = {x, y}; std::memcpy(&outE2[(t * 64 + l) * 8], pk, 8);
            }
        }
    }
    return ok;
}
inline Tile packI8Col(std::span<const float> src, usize cols) {
    Tile t{std::vector<u8>(256 * cols), std::vector<u8>(256 * cols / 16)}; const usize rows = src.size() / cols;
    for (usize r = 0; r < rows; ++r) {
        const usize l = r / 4, k = r % 4;
        for (usize b = 0; b < cols / 32; ++b) {
            const float* x = src.data() + r * cols + b * 32; const float sc = scaleI8(absMax(x)); put16(&t.s[(((b / 2) * 64 + l) * 8 + (b % 2) * 4 + k) * 2], bf16(sc));
            float q[32]; quantise(x, sc, -127.f, 127.f, q); for (usize i = 0; i < 32; ++i) t.w[((b * 32 + i) * 64 + l) * 4 + k] = static_cast<u8>(static_cast<i8>(q[i]));
        }
    }
    return t;
}
inline Tile packMxfp4Col(std::span<const u8> src, usize cols) {
    const usize rb = cols / 32 * 17, rows = src.size() / rb, groups = ceilDiv(rows, 256); Tile t{std::vector<u8>(groups * 256 * cols / 2), std::vector<u8>(groups * 256 * cols / 32)};
    for (usize r = 0; r < rows; ++r) {
        const usize g = r / 256, l = r % 256 / 4, k = r % 4;
        for (usize b = 0; b < cols / 32; ++b) {
            const u8* x = src.data() + r * rb + b * 17; t.s[((g * (cols / 128) + b / 4) * 64 + l) * 16 + (b % 4) * 4 + k] = x[0] ? x[0] - 1 : 0;
            const auto o = [&](usize u) -> u8& { return t.w[((g * (cols / 2) + b * 16 + u) * 64 + l) * 4 + k]; };
            for (usize u = 0; u < 8; ++u) { const u8 a = x[1 + 2 * u], c = x[2 + 2 * u]; o(u) = static_cast<u8>((a & 15) | (c << 4)); o(u + 8) = static_cast<u8>((a >> 4) | (c & 0xF0)); }
        }
    }
    return t;
}

} // namespace halo
