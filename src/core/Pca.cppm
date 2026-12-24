// Author: UnusMundusWave
//
// Halo — pca: the three directions that spread the watched states the most. The basis follows the conversation, or stays frozen so that
// two texts can be compared in the same space. States stay in memory; the oldest ones go first.
module;
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <immintrin.h>
#include <span>
#include <utility>
#include <vector>
export module halo.pca;
import halo.util;

namespace halo {
inline float sum(__m256 v) { alignas(32) float t[8]; _mm256_store_ps(t, v); return ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7])); }
/// (a - m) · b
inline float dotFrom(const float* a, const float* m, const float* b, usize n) { __m256 s = _mm256_setzero_ps(); for (usize i = 0; i < n; i += 8) s = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(m + i)), _mm256_loadu_ps(b + i), s); return sum(s); }
/// y += k (a - m)
inline void addFrom(float* y, float k, const float* a, const float* m, usize n) { const __m256 f = _mm256_set1_ps(k); for (usize i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(f, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(m + i)), _mm256_loadu_ps(y + i))); }
}

export namespace halo {

class Pca {
public:
    static constexpr usize AXES = 3;
    /// `dim` must be a multiple of 8; `keep`: number of states kept.
    Pca(usize dim, usize keep) : d_(dim), keep_(keep), zero_(dim), mean_(dim), x_(dim * keep), p_(keep * AXES), basis_(AXES * dim) { ensure(dim % 8 == 0 && keep > 0, "dimensions of the projection"); clear(); }

    void clear() { n_ = next_ = 0; frozen_ = false; shares_ = {}; std::ranges::fill(mean_, 0.f); for (usize a = 0; a < AXES; ++a) { noise(a); orthogonal(a); } ++version_; }
    /// Forgets the states and keeps the basis when it is frozen.
    void restart() { if (!frozen_) { clear(); return; } n_ = next_ = 0; }
    void add(std::span<const float> state) { ensure(state.size() == d_, "state of {} values", state.size()); std::ranges::copy(state, row(next_)); project(next_); next_ = (next_ + 1) % keep_; n_ = std::min(n_ + 1, keep_); }
    void freeze(bool on) { frozen_ = on; }
    bool frozen() const { return frozen_; }
    usize size() const { return n_; }
    u32 version() const { return version_; }
    /// Share of the spread carried by each axis, then by the three together.
    std::array<float, AXES + 1> shares() const { return shares_; }
    /// Row of the i-th state, from the oldest.
    usize at(usize i) const { return (next_ + keep_ - n_ + i) % keep_; }
    /// Coordinates of the states, from the oldest.
    std::vector<float> points() const { std::vector<float> o; o.reserve(n_ * AXES); for (usize i = 0; i < n_; ++i) { const float* p = &p_[at(i) * AXES]; o.insert(o.end(), p, p + AXES); } return o; }
    /// Coordinates of any vector; `centred`: from the mean of the states kept, otherwise from the origin.
    std::array<float, AXES> place(const float* x, bool centred = true) const { std::array<float, AXES> o; for (usize a = 0; a < AXES; ++a) o[a] = dotFrom(x, centred ? mean_.data() : zero_.data(), &basis_[a * d_], d_); return o; }
    std::span<const float> axis(usize a) const { return {&basis_[a * d_], d_}; }

    /// Turns the basis towards the main directions of the states kept (orthogonal iteration from the current basis, so the view moves without jumps).
    void refine(usize rounds = 2) {
        if (n_ < 2) return; if (frozen_) { measure(); return; }
        std::ranges::fill(mean_, 0.f); for (usize i = 0; i < n_; ++i) addFrom(mean_.data(), 1.f / static_cast<float>(n_), row(i), zero_.data(), d_);
        std::vector<float> old = basis_;
        for (usize r = 0; r < rounds; ++r) { projectAll(); std::ranges::fill(basis_, 0.f); for (usize i = 0; i < n_; ++i) for (usize a = 0; a < AXES; ++a) addFrom(&basis_[a * d_], p_[i * AXES + a], row(i), mean_.data(), d_); for (usize a = 0; a < AXES; ++a) orthogonal(a); }
        projectAll(); order(); for (usize a = 0; a < AXES; ++a) if (dotFrom(&basis_[a * d_], zero_.data(), &old[a * d_], d_) < 0) for (usize i = 0; i < d_; ++i) basis_[a * d_ + i] = -basis_[a * d_ + i];
        projectAll(); measure(); ++version_;
    }

private:
    usize d_, keep_, n_ = 0, next_ = 0; bool frozen_ = false; u32 version_ = 0; std::vector<float> zero_, mean_, x_, p_, basis_; std::array<float, AXES + 1> shares_{}; u64 seed_ = 0x2545F4914F6CDD1Dull;

    float* row(usize i) { return &x_[i * d_]; }
    void project(usize i) { for (usize a = 0; a < AXES; ++a) p_[i * AXES + a] = dotFrom(row(i), mean_.data(), &basis_[a * d_], d_); }
    void projectAll() { for (usize i = 0; i < n_; ++i) project(i); }
    void noise(usize a) { for (usize i = 0; i < d_; ++i) { seed_ ^= seed_ << 13; seed_ ^= seed_ >> 7; seed_ ^= seed_ << 17; basis_[a * d_ + i] = static_cast<float>(static_cast<i64>(seed_ >> 40) - (1 << 23)); } }
    /// Makes axis `a` of length 1 and orthogonal to the previous ones. A direction that vanishes (too few states) is drawn again.
    void orthogonal(usize a) {
        float* b = &basis_[a * d_];
        for (int again = 0; again < 4; ++again) {
            const float before = dotFrom(b, zero_.data(), b, d_); for (int twice = 0; twice < 2; ++twice) for (usize k = 0; k < a; ++k) { const float* o = &basis_[k * d_]; addFrom(b, -dotFrom(b, zero_.data(), o, d_), o, zero_.data(), d_); }
            const float n = dotFrom(b, zero_.data(), b, d_); if (n > before * 1e-8f && n > 1e-20f) { const float k = 1 / std::sqrt(n); for (usize i = 0; i < d_; ++i) b[i] *= k; return; } noise(a);
        }
    }
    /// Sorts the axes by spread: eigenvectors of the 3 × 3 matrix of the coordinates (Jacobi).
    void order() {
        double c[AXES][AXES] = {}, v[AXES][AXES] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}; for (usize i = 0; i < n_; ++i) for (usize a = 0; a < AXES; ++a) for (usize b = 0; b < AXES; ++b) c[a][b] += static_cast<double>(p_[i * AXES + a]) * p_[i * AXES + b];
        for (int sweep = 0; sweep < 12; ++sweep) for (usize a = 0; a < AXES; ++a) for (usize b = a + 1; b < AXES; ++b) {
            if (std::abs(c[a][b]) < 1e-30) continue; const double t0 = (c[b][b] - c[a][a]) / (2 * c[a][b]), t = (t0 >= 0 ? 1 : -1) / (std::abs(t0) + std::sqrt(t0 * t0 + 1)), k = 1 / std::sqrt(t * t + 1), s = t * k;
            for (usize i = 0; i < AXES; ++i) { const double x = c[i][a], y = c[i][b]; c[i][a] = k * x - s * y; c[i][b] = s * x + k * y; } for (usize i = 0; i < AXES; ++i) { const double x = c[a][i], y = c[b][i]; c[a][i] = k * x - s * y; c[b][i] = s * x + k * y; } for (usize i = 0; i < AXES; ++i) { const double x = v[i][a], y = v[i][b]; v[i][a] = k * x - s * y; v[i][b] = s * x + k * y; }
        }
        std::array<usize, AXES> o{0, 1, 2}; std::ranges::sort(o, std::greater{}, [&](usize a) { return c[a][a]; }); std::vector<float> b(AXES * d_); for (usize a = 0; a < AXES; ++a) for (usize k = 0; k < AXES; ++k) addFrom(&b[a * d_], static_cast<float>(v[k][o[a]]), &basis_[k * d_], zero_.data(), d_); basis_ = std::move(b);
    }
    void measure() { double all = 0, on[AXES] = {}; for (usize i = 0; i < n_; ++i) { __m256 s = _mm256_setzero_ps(); const float* r = row(i); for (usize k = 0; k < d_; k += 8) { const __m256 e = _mm256_sub_ps(_mm256_loadu_ps(r + k), _mm256_loadu_ps(&mean_[k])); s = _mm256_fmadd_ps(e, e, s); } all += sum(s); for (usize a = 0; a < AXES; ++a) on[a] += static_cast<double>(p_[i * AXES + a]) * p_[i * AXES + a]; } float t = 0; for (usize a = 0; a < AXES; ++a) t += shares_[a] = all > 0 ? static_cast<float>(on[a] / all) : 0; shares_[AXES] = t; }
};

} // namespace halo
