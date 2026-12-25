// Author: UnusMundusWave
//
// Halo — bench: isolated benches of the kernels, and the study of the head filter. Same inputs as the Rust commands of the same name.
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
#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>
export module halo.bench;
import halo.util;
import halo.gguf;
import halo.quant;
import halo.vk;

extern "C++" std::span<const std::uint32_t> haloSpirv(std::string_view name);

namespace halo::bench {
constexpr usize D = 3072, VOCAB = 262144;
u32 u(usize x) { return static_cast<u32>(x); }
double median(std::vector<double> v) { std::ranges::sort(v); return v[v.size() / 2]; }
struct Noise { u32 r = 1; float operator()() { r = r * 1664525u + 1013904223u; return static_cast<float>(r >> 8) / 8388608.f - 1.f; } };
Cmd go(VkPipeline p, Pc&& pc, usize x, usize y) { return {p, std::move(pc), u(x), u(y)}; }
/// Packs `rows` rows by groups of `n`, then joins the tiles.
Tile pack(std::span<const float> src, usize cols, usize n, const std::function<Tile(std::span<const float>)>& f) { std::vector<Tile> t(ceilDiv(src.size(), n * cols)); parallelFor(t.size(), [&](usize i) { t[i] = f(src.subspan(i * n * cols, std::min(n * cols, src.size() - i * n * cols))); }); Tile o; for (const auto& x : t) { o.w.insert(o.w.end(), x.w.begin(), x.w.end()); o.s.insert(o.s.end(), x.s.begin(), x.s.end()); } return o; }
float dot(const float* a, const float* b, usize n) { float s[16] = {}; for (usize i = 0; i + 16 <= n; i += 16) for (usize k = 0; k < 16; ++k) s[k] += a[i + k] * b[i + k]; float r = 0; for (const float x : s) r += x; return r; }
float square(const float* c, usize n) { float s = 0; for (usize i = 0; i < n; ++i) s += c[i] * c[i]; return s; }
/// Block of 32 rounded on the grid [lo, hi] x scale, best scale in the least squares sense.
void integer(const float* w, float lo, float hi, float* o) {
    float m = 0; for (int i = 0; i < 32; ++i) if (std::fabs(w[i]) > std::fabs(m)) m = w[i]; if (m == 0) { std::fill_n(o, 32, 0.f); return; } float best = FLT_MAX, bd = 0;
    for (int t = 0; t < 16; ++t) { float d = m / ((t % 2 == 0 ? lo : hi) * (0.7f + 0.04f * static_cast<float>(t))); for (int k = 0; k < 2; ++k) { float e = 0, sv = 0, vv = 0; for (int i = 0; i < 32; ++i) { const float v = std::clamp(roundAway(w[i] / d), lo, hi), r = w[i] - d * v; e += r * r; sv += w[i] * v; vv += v * v; } if (e < best) { best = e; bd = d; } if (vv == 0) break; d = sv / vv; if (d == 0) break; } }
    for (int i = 0; i < 32; ++i) o[i] = bd * std::clamp(roundAway(w[i] / bd), lo, hi);
}
void mx(const float* w, float* o) { // MXFP4: 0 .5 1 1.5 2 3 4 6, scale a power of two
    constexpr float g[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6}; float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(w[i])); if (m == 0) { std::fill_n(o, 32, 0.f); return; } const float b = std::floor(std::log2(m / 6.f)); float best = FLT_MAX;
    for (int k = 0; k < 2; ++k) { const float d = std::pow(2.f, b + static_cast<float>(k)); float e = 0, q[32]; for (int i = 0; i < 32; ++i) { const float a = std::fabs(w[i]) / d; float c = g[0]; for (const float v : g) if (std::fabs(v - a) < std::fabs(c - a)) c = v; q[i] = c * d * std::copysign(1.f, w[i]); e += (w[i] - q[i]) * (w[i] - q[i]); } if (e < best) { best = e; std::copy_n(q, 32, o); } }
}
} // namespace halo::bench

export namespace halo::bench {

/// Dense product alone: memory throughput on cold weights, with and without reading ahead; the results must be equal to the bit.
inline void dense(usize rows, usize cols) {
    Gpu gpu; Noise n; std::vector<float> src(rows * cols), x(8 * cols); for (auto& v : src) v = n(); for (auto& v : x) v = n(); const auto xb = gpu.alloc(x.size() * 4, Kind::Vram), y = gpu.alloc(8 * rows * 4, Kind::Host); xb.write(0, bytesOf(x));
    for (const Fmt f : {Fmt::I8, Fmt::Mxfp4}) {
        const auto [nw, ns] = sizes(rows, cols, f); const usize copies = std::max<usize>(ceilDiv(512ull << 20, nw), 2); const auto t = pack(src, cols, 64, [&](std::span<const float> c) { auto k = packTile(c, cols, f).first; if (f == Fmt::I8) paired(k.w); return k; }); std::vector<std::pair<Buf, Buf>> m;
        for (usize i = 0; i < copies; ++i) { m.emplace_back(gpu.alloc(nw, Kind::Vram), gpu.alloc(ns, Kind::Vram)); m.back().first.write(0, t.w); m.back().second.write(0, t.s); } std::println("{} x {} {}, {:.0f} Mo, {} copies", rows, cols, name(f), static_cast<double>(nw + ns) / 1e6, copies);
        for (const u32 nt : {1u, 2u, 3u, 4u, 8u}) {
            const VkPipeline p[2] = {gpu.pipe(haloSpirv("matmul"), {static_cast<u32>(f), nt, 0, 0}), gpu.pipe(haloSpirv("matmul"), {static_cast<u32>(f), nt, 0, 1})}; std::vector<double> all[2]; std::vector<u32> out[2];
            for (int k = 0; k < 7; ++k) for (int i = 0; i < 2; ++i) { // alternated: a drift of the clock touches both
                Phases ph; for (const auto& [w, s] : m) ph.push_back({go(p[i], Pc().p(w.addr).p(s.addr).p(xb.addr).p(y.addr).u(u(cols)).u(u(rows)).u(nt).u(u(cols)).u(u(rows)), ceilDiv(rows, 64), 1)});
                auto us = gpu.run(ph, true); us.erase(us.begin()); all[i].push_back(median(us)); const auto o = y.uints(nt * rows); out[i].assign(o.begin(), o.end()); }
            const auto rate = [&](int i) { return static_cast<double>(nw + ns) / median(all[i]) / 1e3; }; std::println("  {} token(s): in order {:>4.0f} GB/s, ahead {:>4.0f} GB/s, outputs equal bit for bit: {}", nt, rate(0), rate(1), out[0] == out[1]);
        }
        for (auto& [a, b] : m) { gpu.release(a); gpu.release(b); }
    }
}

/// Product in cooperative matrices against the 8-token kernel: compute throughput and difference of the results.
inline void gemm(usize rows, usize cols) {
    constexpr usize T = 512; Gpu gpu; Noise n; std::vector<float> src(rows * cols), x(T * cols); for (auto& v : src) v = n() * 0.05f; for (auto& v : x) v = n() * 4.f; const auto [nw, ns] = sizes(rows, cols, Fmt::I8);
    const auto xb = gpu.alloc(T * cols * 4, Kind::Vram), y = gpu.alloc(T * rows * 4, Kind::Host), xh = gpu.alloc(T * cols * 2, Kind::Vram); xb.write(0, bytesOf(x)); const Phase half{go(gpu.pipe(haloSpirv("tohalf"), {}), Pc().p(xb.addr).p(xh.addr).u(u(T * cols / 4)), ceilDiv(T * cols / 4, 512), 1)}; std::println("conversion to f16: {:.0f} µs", gpu.run({&half, 1}, true)[0]);
    const auto t = pack(src, cols, 64, [&](std::span<const float> c) { auto k = packTile(c, cols, Fmt::I8).first; paired(k.w); return k; }); const auto w = gpu.alloc(nw, Kind::Vram), s = gpu.alloc(ns, Kind::Vram); w.write(0, t.w); s.write(0, t.s); std::println("{} x {} INT8, {} tokens", rows, cols, T);
    struct Variant { std::string name; VkPipeline p; usize x, y; }; std::vector<Variant> v{{"8 tokens per group", gpu.pipe(haloSpirv("matmul"), {2, 8, 0, 0}), ceilDiv(rows, 64), T / 8}};
#ifdef _WIN32
    const auto glslc = std::format("\"\"{}\"", env("VULKAN_SDK") + "/Bin/glslc.exe");
#else
    const auto sdk = env("VULKAN_SDK"); const auto glslc = std::format("\"{}\"", sdk.empty() ? std::string("glslc") : sdk + "/bin/glslc");
#endif
    const auto tmp = (std::filesystem::temp_directory_path() / "halo-gemm-cpp.spv").string();
    for (const auto& [sg, lx, tr, tn, kt, nb] : {std::array{32u, 256u, 256u, 128u, 16u, 2u}, {32, 128, 128, 128, 16, 2}, {32, 128, 128, 128, 32, 2}, {32, 256, 128, 128, 32, 2}, {32, 256, 256, 128, 32, 1}}) {
        const auto cmd = std::format("{} --target-env=vulkan1.3 -O -I shaders shaders/gemm.comp -o \"{}\" -DSG={} -DLX={} -DTR={} -DTN={} -DKT={} -DNBUF={}", glslc, tmp, sg, lx, tr, tn, kt, nb); ensure(std::system(cmd.c_str()) == 0, "glslc"); std::ifstream f(tmp, std::ios::binary); const std::string b{std::istreambuf_iterator<char>(f), {}}; std::vector<u32> spv(b.size() / 4); std::memcpy(spv.data(), b.data(), spv.size() * 4);
        v.push_back({std::format("v{} g{} {}x{}x{} tampons {}", sg, lx, tr, tn, kt, nb), gpu.pipe(spv, {0}, sg), ceilDiv(T, tn), ceilDiv(rows, tr)});
    }
    std::vector<float> ref; for (usize i = 0; i < v.size(); ++i) {
        std::vector<double> us; for (int k = 0; k < 7; ++k) { const Phase p{go(v[i].p, Pc().p(w.addr).p(s.addr).p(i == 0 ? xb.addr : xh.addr).p(y.addr).u(u(cols)).u(u(rows)).u(u(T)).u(u(cols)).u(u(rows)), v[i].x, v[i].y)}; us.push_back(gpu.run({&p, 1}, true)[0]); }
        const auto o = y.floats(T * rows); double e = 0, q = 0; if (i == 0) ref.assign(o.begin(), o.end()); else { for (usize k = 0; k < o.size(); ++k) { const double d = static_cast<double>(o[k] - ref[k]); e += d * d; q += static_cast<double>(ref[k]) * static_cast<double>(ref[k]); } e = std::sqrt(e / q); } const double m = median(us); std::println("  {:<40} {:>8.0f} µs  {:>5.1f} TF/s  gap {:.1e}", v[i].name, m, 2. * static_cast<double>(rows * cols * T) / m / 1e6, e);
    }
}

/// MXFP4 experts in batches: time of the two kernels.
inline void experts() {
    constexpr usize NE = 128, NL = 768, NH = 4096, TK = 2048; Gpu gpu; u32 al = 1; const auto rnd = [&] { al = al * 1664525u + 1013904223u; return al >> 16; }; std::vector<u8> w(NE * NL * NH / 2), s(NE * NL * NH / 32); for (auto& v : w) v = static_cast<u8>(rnd()); for (auto& v : s) v = static_cast<u8>(117 + rnd() % 4);
    std::vector<u16> x(TK * NL); for (auto& v : x) { const int k = static_cast<int>(rnd() % 255) - 127; if (k == 0) { v = 0; continue; } const u32 a = static_cast<u32>(std::abs(k)); const int e = 31 - std::countl_zero(a); v = static_cast<u16>((static_cast<u32>(e + 15 - 6) << 10) | ((a << (10 - e)) & 0x3FF) | (k < 0 ? 0x8000 : 0)); }
    const auto mk = [&](std::span<const u8> b) { const auto a = gpu.alloc(b.size(), Kind::Vram); a.write(0, b); return a; }; const auto pw = mk(w), ps = mk(s), px = mk(bytesOf(x)), pw2 = mk(w), ps2 = mk(s); const VkPipeline p[2] = {gpu.pipe(haloSpirv("moe_up_reg"), {}, 32), gpu.pipe(haloSpirv("moe_down_reg"), {}, 32)};
    for (const bool full : {false, true}) {
        std::vector<u32> t; u32 begin = 0, place = 0; for (u32 e = 0; e < NE; ++e) { u32 c = 64; if (!full) switch (rnd() % 4) { case 0: c = 1 + rnd() % 16; break; case 1: case 2: c = 1 + rnd() % 64; break; default: c = 64 + rnd() % 128; } for (u32 k = 0; k < c; k += 64) t.insert(t.end(), {e, begin + k, std::min(c - k, 64u), place + k}); begin += c; place += u(roundUp(c, 16)); }
        const usize n = begin, nt = t.size() / 4; std::vector<u32> tri(n); for (auto& v : tri) v = rnd() % (static_cast<u32>(TK) * 10); const auto pt = mk(bytesOf(t)), pi = mk(bytesOf(tri)), ph = gpu.alloc(place * NH * 2, Kind::Vram), py = gpu.alloc(place * NL * 4, Kind::Vram); std::println("{} experts, {} pairs, {} tiles", NE, n, nt);
        for (int i = 0; i < 2; ++i) { const usize c = i ? NH : NL, r = i ? NL : NH; std::vector<double> us; for (int k = 0; k < 9; ++k) { const Phases q(4, Phase{go(p[i], Pc().p((i ? pw2 : pw).addr).p((i ? ps2 : ps).addr).p((i ? ph : px).addr).p((i ? py : ph).addr).p(pt.addr).p(pi.addr).u(u(c)).u(u(r)), r / 256, nt)}); double z = 0; for (const double y : gpu.run(q, true)) z += y; us.push_back(z / 4); } const double m = median(us);
            std::println("  {:9} {:>6.0f} µs, {:>4.1f} TF/s, weights read {:>3.0f} GB/s", i ? "descente" : "montee", m, 2e-6 * static_cast<double>(n * NL * NH) / m, static_cast<double>(nt * NL * NH) * (0.5 + 1. / 32.) / m * 1e-3); }
    }
}

/// Head filter: how many rows does the bound leave, by format of the reduced copy? `files`: states given to the head (HALO_ETATS), 3072 floats each.
inline void sieveStudy(const Gguf& g, const std::string& files) {
    std::vector<float> x; for (usize i = 0; i <= files.size();) { const auto e = std::min(files.find(',', i), files.size()); std::ifstream f(files.substr(i, e - i), std::ios::binary); ensure(static_cast<bool>(f), "cannot read the file: {}", files.substr(i, e - i)); const std::string b{std::istreambuf_iterator<char>(f), {}}; const usize o = x.size(); x.resize(o + b.size() / 4); std::memcpy(&x[o], b.data(), b.size() / 4 * 4); i = e + 1; }
    const usize n = x.size() / D; const auto& t = g.t("output.weight"); constexpr const char* names[] = {"entier 4 bits", "MXFP4", "entier 3 bits", "entier 2 bits"}; constexpr usize DEC[3] = {3072, 256, 32}; std::vector<float> nx[3]; for (int k = 0; k < 3; ++k) for (usize i = 0; i < n * D; i += DEC[k]) nx[k].push_back(std::sqrt(square(&x[i], DEC[k])));
    const usize step = 1 + n * 3; std::vector<std::vector<float>> exact(VOCAB / 256), bound(VOCAB / 256);
    parallelFor(exact.size(), [&](usize b) { const auto rows = g.rows(t, b * 256, 256); std::vector<float> q(D), d(D); for (usize r = 0; r < 256; ++r) { const float* w = &rows[r * D]; for (usize i = 0; i < n; ++i) exact[b].push_back(dot(w, &x[i * D], D)); const float nw = std::sqrt(dot(w, w, D));
        for (int f = 0; f < 4; ++f) { for (usize i = 0; i < D; i += 32) switch (f) { case 0: integer(w + i, -8, 7, &q[i]); break; case 1: mx(w + i, &q[i]); break; case 2: integer(w + i, -4, 3, &q[i]); break; default: integer(w + i, -2, 1, &q[i]); } for (usize i = 0; i < D; ++i) d[i] = w[i] - q[i]; bound[b].push_back(std::sqrt(dot(d.data(), d.data(), D)) / nw);
            for (usize i = 0; i < n; ++i) { const float s = dot(q.data(), &x[i * D], D); for (int k = 0; k < 3; ++k) { const usize m = D / DEC[k]; float e = 0; for (usize j = 0; j < m; ++j) e += std::sqrt(square(&d[j * DEC[k]], DEC[k])) * nx[k][i * m + j]; bound[b].push_back(s + e); } } } } });
    std::vector<float> best(n, -FLT_MAX); for (const auto& e : exact) for (usize i = 0; i < e.size(); ++i) best[i % n] = std::max(best[i % n], e[i]);
    for (usize f = 0; f < 4; ++f) { double er = 0; std::vector<std::array<std::array<u32, 2>, 3>> c(n); for (const auto& v : bound) for (usize r = 0; r < 256; ++r) { const float* l = &v[(r * 4 + f) * step]; er += l[0]; for (usize i = 0; i < n; ++i) for (usize k = 0; k < 3; ++k) for (usize j = 0; j < 2; ++j) c[i][k][j] += l[1 + i * 3 + k] >= best[i] - (j ? 5.3f : 0.f); }
        std::println("{}: mean relative error {:.3f}", names[f], er / static_cast<double>(VOCAB)); for (usize k = 0; k < 3; ++k) for (usize j = 0; j < 2; ++j) { std::vector<u32> v; for (const auto& y : c) v.push_back(y[k][j]); std::ranges::sort(v); std::println("   bound by {:4}, margin {:3}: rows kept median {:6}, 90 % {:6}, max {:6}", DEC[k], j ? 5.3 : 0., v[n / 2], v[n * 9 / 10], v[n - 1]); } }
}

} // namespace halo::bench
