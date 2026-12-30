// Author: UnusMundusWave
//
// Halo — util: thread pool, hashes, text helpers. Nothing here depends on the model.
module;
#include <algorithm>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
export module halo.util;

export namespace halo {

using u8 = std::uint8_t; using u16 = std::uint16_t; using u32 = std::uint32_t; using u64 = std::uint64_t; using i8 = std::int8_t; using i32 = std::int32_t; using i64 = std::int64_t;
using usize = std::size_t;

/// Every failure outside the hot loops is reported with this type; a step of the engine never throws once it has been submitted.
struct Error : std::runtime_error { using std::runtime_error::runtime_error; };
template <typename... A> [[noreturn]] void fail(std::format_string<A...> f, A&&... a) { throw Error(std::format(f, std::forward<A>(a)...)); }
template <typename... A> void ensure(bool ok, std::format_string<A...> f, A&&... a) { if (!ok) [[unlikely]] throw Error(std::format(f, std::forward<A>(a)...)); }

constexpr usize ceilDiv(usize a, usize b) { return (a + b - 1) / b; }
constexpr usize roundUp(usize a, usize b) { return ceilDiv(a, b) * b; }

#ifdef _WIN32
inline bool hasEnv(const char* name) { char b[2]; usize n = 0; return getenv_s(&n, nullptr, 0, name) == 0 && n > 0 && ((void)b, true); }
inline std::string env(const char* name) { usize n = 0; getenv_s(&n, nullptr, 0, name); if (n == 0) return {}; std::string s(n, '\0'); getenv_s(&n, s.data(), s.size(), name); s.resize(n - 1); return s; }
#else
inline bool hasEnv(const char* name) { const char* v = std::getenv(name); return v != nullptr && *v != '\0'; }
inline std::string env(const char* name) { const char* v = std::getenv(name); return v ? std::string(v) : std::string{}; }
#endif

template <typename T> std::span<const u8> bytesOf(std::span<const T> v) { return {reinterpret_cast<const u8*>(v.data()), v.size_bytes()}; }
template <typename T> std::span<const u8> bytesOf(const std::vector<T>& v) { return bytesOf(std::span<const T>(v)); }

/// 64-bit hash used to compare our bytes with those of the original engine.
inline u64 hash64(std::span<const u8> b) {
    u64 h = 0xcbf29ce484222325ull ^ b.size();
    usize i = 0;
    for (; i + 8 <= b.size(); i += 8) { u64 w; std::memcpy(&w, b.data() + i, 8); h = std::rotl((h ^ w) * 0x9E3779B97F4A7C15ull, 29); }
    if (i < b.size()) { u64 w = 0; std::memcpy(&w, b.data() + i, b.size() - i); h = std::rotl((h ^ w) * 0x9E3779B97F4A7C15ull, 29); }
    return h ^ (h >> 32);
}
inline u64 mix64(u64 a, u64 b) { return std::rotl((a ^ b) * 0x9E3779B97F4A7C15ull, 29); }

/// Replaces what is not UTF-8 by U+FFFD, one per ill-formed sequence (the rule of the Unicode standard, as `String::from_utf8_lossy`).
/// `complete` receives the length of the prefix that does not end inside a character.
inline usize utf8Step(std::string_view s, usize i, bool& ok, bool& cut) {
    const auto at = [&](usize k) { return static_cast<u8>(s[k]); }; const u8 c = at(i); ok = true; cut = false;
    if (c < 0x80) return 1;
    int n = c >= 0xC2 && c <= 0xDF ? 1 : c >= 0xE0 && c <= 0xEF ? 2 : c >= 0xF0 && c <= 0xF4 ? 3 : 0;
    if (n == 0) { ok = false; return 1; }
    u8 lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80, hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
    for (int k = 1; k <= n; ++k) {
        if (i + k >= s.size()) { ok = false; cut = true; return k; }
        if (at(i + k) < lo || at(i + k) > hi) { ok = false; return k; }
        lo = 0x80; hi = 0xBF;
    }
    return n + 1;
}
inline std::string utf8Lossy(std::string_view s) {
    std::string o; o.reserve(s.size()); bool ok, cut;
    for (usize i = 0; i < s.size();) { const usize n = utf8Step(s, i, ok, cut); if (ok) o.append(s, i, n); else o += "\xEF\xBF\xBD"; i += n; }
    return o;
}

/// Threads kept for the whole run; `run` returns when every index has been processed, and rethrows the first failure.
class Pool {
public:
    static Pool& get() { static Pool p; return p; }
    void run(usize n, const std::function<void(usize)>& f) {
        if (n == 0) return;
        if (n == 1) { f(0); return; }
        const usize chunk = n <= size() * 8 ? 1 : std::min<usize>(64, n / (size() * 4));
        const std::scoped_lock one(serial_);
        { const std::scoped_lock l(m_); f_ = &f; n_ = n; chunk_ = chunk; next_ = 0; busy_ = threads_.size(); error_ = nullptr; ++round_; }
        wake_.notify_all(); work(f, n, chunk);
        std::unique_lock l(m_); done_.wait(l, [&] { return busy_ == 0; }); f_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }
    usize size() const { return threads_.size() + 1; }
private:
    Pool() { const usize n = std::max(2u, std::thread::hardware_concurrency()) - 1; for (usize i = 0; i < n; ++i) threads_.emplace_back([this](std::stop_token s) { loop(s); }); }
    ~Pool() { for (auto& t : threads_) t.request_stop(); wake_.notify_all(); }
    void work(const std::function<void(usize)>& f, usize n, usize chunk) {
        for (usize start; (start = next_.fetch_add(chunk, std::memory_order_relaxed)) < n;) {
            const usize end = std::min(start + chunk, n);
            try { for (usize i = start; i < end; ++i) f(i); }
            catch (...) { const std::scoped_lock l(m_); if (!error_) error_ = std::current_exception(); next_.store(n, std::memory_order_relaxed); return; }
        }
    }
    void loop(std::stop_token s) {
        u64 seen = 0;
        for (;;) {
            const std::function<void(usize)>* f; usize n, chunk;
            { std::unique_lock l(m_); wake_.wait(l, [&] { return s.stop_requested() || round_ != seen; }); if (s.stop_requested()) return; seen = round_; f = f_; n = n_; chunk = chunk_; }
            work(*f, n, chunk);
            { const std::scoped_lock l(m_); --busy_; } done_.notify_one();
        }
    }
    std::mutex serial_, m_; std::condition_variable wake_, done_; const std::function<void(usize)>* f_ = nullptr; usize n_ = 0, chunk_ = 1, busy_ = 0; std::atomic<usize> next_{0}; u64 round_ = 0; std::exception_ptr error_;
    std::vector<std::jthread> threads_;
};
template <typename F> void parallelFor(usize n, F&& f) { const std::function<void(usize)> g = std::forward<F>(f); Pool::get().run(n, g); }

} // namespace halo
