// Author: UnusMundusWave
//
// Halo — roads: two texts that leave the same place, compared write by write. Every word gives one state per write; what is asked is whether the two groups of states
// stand apart, more than two groups of the same words made by chance.
module;
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <numeric>
#include <random>
#include <span>
#include <vector>
export module halo.roads;
import halo.util;

export namespace halo {

struct Parting {
    usize writes = 0, a = 0, b = 0;
    /// [write][words of the first road, then of the second]: place of a word on the line that joins the middles of the two roads, both computed without this word nor the one at the same place on the other road: two roads that meet again share their words. Above 0: the side of the first.
    std::vector<float> along;
    std::vector<float> gap, low, mid, high;      // [write] distance between the two middles; the same for groups made by chance: 5th centile, median, 95th
    std::vector<float> right, rightLow, rightHigh; // [write] share of the words on the side of their own road; the same for groups made by chance: 5th and 95th centiles
};

/// `states`: [word][write][width], of length 1; the `a` words of the first road, then the `b` words of the second.
inline Parting part(std::span<const float> states, usize width, usize writes, usize a, usize b, usize draws = 500) {
    const usize n = a + b; ensure(a >= 3 && b >= 3 && states.size() == n * writes * width, "roads of {} and {} words", a, b); Parting p{.writes = writes, .a = a, .b = b}; p.along.resize(writes * n); for (auto* v : {&p.gap, &p.low, &p.mid, &p.high, &p.right, &p.rightLow, &p.rightHigh}) v->resize(writes);
    std::vector<std::vector<u8>> chance(draws, std::vector<u8>(n)); std::mt19937_64 r(1); std::vector<usize> o(n); std::iota(o.begin(), o.end(), usize{0}); for (auto& c : chance) { for (usize i = n; i-- > 1;) std::swap(o[i], o[r() % (i + 1)]); for (usize i = 0; i < a; ++i) c[o[i]] = 1; }
    parallelFor(writes, [&](usize w) {
        std::vector<double> g(n * n); for (usize i = 0; i < n; ++i) for (usize j = i; j < n; ++j) { const float *x = &states[(i * writes + w) * width], *y = &states[(j * writes + w) * width]; double s = 0; for (usize k = 0; k < width; ++k) s += static_cast<double>(x[k]) * y[k]; g[i * n + j] = g[j * n + i] = s; }
        // distance between the middles of two groups, and place of each word, from the products of the states alone
        const auto look = [&](const std::vector<u8>& in, float* to) {
            std::vector<double> sa(n), sb(n); for (usize i = 0; i < n; ++i) for (usize j = 0; j < n; ++j) (in[j] ? sa : sb)[i] += g[i * n + j]; double aa = 0, ab = 0, bb = 0; for (usize i = 0; i < n; ++i) { if (in[i]) { aa += sa[i]; ab += sb[i]; } else bb += sb[i]; }
            const auto A = static_cast<double>(a), B = static_cast<double>(b); double good = 0; for (usize i = 0; i < n; ++i) {
                const usize twin = i < a ? (i < b ? a + i : i) : i - a < a ? i - a : i; double ka = A, kb = B, xa = sa[i], xb = sb[i], ma = aa, mb = bb, mab = ab; const auto leave = [&](usize r) { (in[r] ? ka : kb) -= 1; (in[r] ? xa : xb) -= g[i * n + r]; (in[r] ? ma : mb) -= 2 * (in[r] ? sa : sb)[r] - g[r * n + r]; mab -= (in[r] ? sb : sa)[r]; };
                leave(i); if (twin != i) { leave(twin); if (const double both = g[i * n + twin]; in[i] == in[twin]) (in[i] ? ma : mb) += 2 * both; else mab += both; } xa /= ka; xb /= kb; ma /= ka * ka; mb /= kb * kb; mab /= ka * kb;
                const double d = std::sqrt(std::max(ma + mb - 2 * mab, 1e-12)), c = (xa - xb - (ma - mb) / 2) / d; if (to) to[i] = static_cast<float>(c); good += c == 0 ? .5 : (c > 0) == (in[i] != 0) ? 1. : 0.;
            } return std::pair{std::sqrt(std::max(aa / (A * A) + bb / (B * B) - 2 * ab / (A * B), 0.)), good / static_cast<double>(n)};
        };
        std::vector<u8> real(n); std::fill_n(real.begin(), a, u8{1}); const auto [gap, good] = look(real, &p.along[w * n]); std::vector<float> d, s; for (const auto& c : chance) { const auto [x, y] = look(c, nullptr); d.push_back(static_cast<float>(x)); s.push_back(static_cast<float>(y)); }
        std::ranges::sort(d); std::ranges::sort(s); const auto at = [&](const std::vector<float>& v, double q) { return v[static_cast<usize>(q * static_cast<double>(v.size() - 1) + .5)]; }; p.gap[w] = static_cast<float>(gap); p.low[w] = at(d, .05); p.mid[w] = at(d, .5); p.high[w] = at(d, .95); p.right[w] = static_cast<float>(good); p.rightLow[w] = at(s, .05); p.rightHigh[w] = at(s, .95);
    });
    return p;
}

} // namespace halo
