// Author: UnusMundusWave
//
// Halo — gguf: metadata and place of each tensor; the data are read on demand, from several threads at once.
module;
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <bit>
#include <numeric>
#include <mutex>
#include <functional>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>
#include <format>
export module halo.gguf;
import halo.util;
export import halo.blocks;
import halo.quant;

export namespace halo {

struct Val; using Array = std::vector<Val>;
struct Val {
    std::variant<u64, i64, double, bool, std::string, Array> v;
    std::optional<u64> u() const { if (auto* x = std::get_if<u64>(&v)) return *x; if (auto* x = std::get_if<i64>(&v)) return static_cast<u64>(*x); return {}; }
    const std::string* s() const { return std::get_if<std::string>(&v); }
    const Array* a() const { return std::get_if<Array>(&v); }
};
struct Tensor {
    std::string name; std::vector<u64> ne; Ty ty; u64 off; usize file;
    usize cols() const { return ne[0]; }
    usize rows() const { usize r = 1; for (usize i = 1; i < ne.size(); ++i) r *= ne[i]; return r; }
    usize rowBytes() const { const auto& i = info(ty); return cols() / i.per * i.bytes; }
};

class Gguf {
public:
    std::unordered_map<std::string, Val> meta; std::unordered_map<std::string, Tensor> tensors;

    static Gguf open(const std::filesystem::path& path) {
        Gguf g; const auto files = parts(path);
        for (usize fi = 0; fi < files.size(); ++fi) g.header(files[fi], fi);
        if (!std::ranges::any_of(g.tensors, [](const auto& x) { return x.first.contains(".nextn."); })) { // the layer that writes drafts may come in a file of its own, next to the model: mtp-*.gguf
            std::vector<std::filesystem::path> side; std::error_code e; for (const auto& x : std::filesystem::directory_iterator(std::filesystem::absolute(path).parent_path(), e)) { const auto n = x.path().filename().string(); if (n.starts_with("mtp-") && n.ends_with(".gguf")) side.push_back(x.path()); }
            if (side.size() == 1) { // its copies of the embeddings and of the head are ignored: the first file wins. Its number of draft layers is not that of the model
                const bool own = g.meta.contains("nemochonk.nextn_predict_layers"); g.header(side[0], files.size()); if (!own) g.meta.erase("nemochonk.nextn_predict_layers"); }
        }
        return g;
    }
    bool has(const std::string& n) const { return tensors.contains(n); }
    const Tensor& t(const std::string& n) const { const auto i = tensors.find(n); ensure(i != tensors.end(), "tenseur absent : {}", n); return i->second; }
    const Val* get(const std::string& k) const { const auto i = meta.find(k); return i == meta.end() ? nullptr : &i->second; }
    u64 num(const std::string& k) const { const auto* v = get(k); const auto u = v ? v->u() : std::nullopt; ensure(u.has_value(), "missing metadata: {}", k); return *u; }
    std::optional<u64> maybe(const std::string& k) const { const auto* v = get(k); return v ? v->u() : std::nullopt; }
    double real(const std::string& k) const { const auto* v = get(k); ensure(v != nullptr, "missing metadata: {}", k); if (const auto* x = std::get_if<double>(&v->v)) return *x; return static_cast<double>(num(k)); }
    std::string text(const std::string& k) const { const auto* v = get(k); return v && v->s() ? *v->s() : std::string{}; }

    /// Positioned read, safe from any thread.
    void readAt(const Tensor& t, u64 off, std::span<u8> b) const {
#ifdef _WIN32
        thread_local struct Ev { HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr); ~Ev() { CloseHandle(h); } } ev;
        for (usize d = 0; d < b.size();) {
            const u64 at = t.off + off + d; OVERLAPPED o{}; o.Offset = static_cast<DWORD>(at); o.OffsetHigh = static_cast<DWORD>(at >> 32); o.hEvent = ev.h;
            DWORD n = 0; const auto want = static_cast<DWORD>(std::min<usize>(b.size() - d, 1u << 30));
            if (!ReadFile(files_[t.file]->h, b.data() + d, want, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) fail("{}: reading refused ({})", t.name, GetLastError());
            if (!GetOverlappedResult(files_[t.file]->h, &o, &n, TRUE) || n == 0) fail("{}: truncated file", t.name);
            d += n;
        }
#else
        for (usize d = 0; d < b.size();) {
            const u64 at = t.off + off + d; const auto want = std::min<usize>(b.size() - d, 1u << 30);
            const ssize_t n = ::pread(files_[t.file]->fd, b.data() + d, want, static_cast<off_t>(at));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) fail("{}: reading refused ({})", t.name, errno);
            if (n == 0) fail("{}: truncated file", t.name);
            d += static_cast<usize>(n);
        }
#endif
    }
    /// Many rows from anywhere in a tensor, in any order: `f` gets the place in `rows` and the bytes of the row, from several threads.
    void scattered(const Tensor& t, std::span<const u64> rows, const std::function<void(usize, const u8*)>& f) const {
        const usize rb = t.rowBytes(); for (const u64 r : rows) ensure(r < t.rows(), "{}: no row {}", t.name, r);
#ifdef _WIN32
        const u8* const base = files_[t.file]->view() + t.off; std::vector<WIN32_MEMORY_RANGE_ENTRY> v(rows.size()); for (usize i = 0; i < rows.size(); ++i) v[i] = {const_cast<u8*>(base + rows[i] * rb), rb};
        if (!v.empty()) PrefetchVirtualMemory(GetCurrentProcess(), v.size(), v.data(), 0); // a refusal changes nothing in the result
        parallelFor(rows.size(), [&](usize i) { f(i, base + rows[i] * rb); });
#else
        parallelFor(rows.size(), [&](usize i) { thread_local std::vector<u8> x; if (x.size() < rb) x.resize(rb); readAt(t, rows[i] * rb, std::span(x).first(rb)); f(i, x.data()); });
#endif
    }
    /// Rows [r0, r0+n) as f32.
    std::vector<float> rows(const Tensor& t, usize r0, usize n) const {
        const usize rb = t.rowBytes(), c = t.cols(); std::vector<u8> b(rb * n); readAt(t, r0 * rb, b); std::vector<float> o(c * n); const u8* p = b.data(); float* q = o.data();
        const auto u16At = [](const u8* x) { u16 v; std::memcpy(&v, x, 2); return v; };
        switch (t.ty) {
            case Ty::F32: std::memcpy(q, p, b.size()); break;
            case Ty::Bf16: for (usize i = 0; i < o.size(); ++i) q[i] = std::bit_cast<float>(static_cast<u32>(u16At(p + 2 * i)) << 16); break;
            case Ty::F16: for (usize i = 0; i < o.size(); ++i) q[i] = half(u16At(p + 2 * i)); break;
            case Ty::Mxfp4:
                for (; p < b.data() + b.size(); p += 17, q += 32) {
                    static constexpr float V[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
                    const float s = p[0] == 0 ? 0.f : std::bit_cast<float>(static_cast<u32>(p[0] - 1) << 23);
                    for (int i = 0; i < 16; ++i) { q[i] = V[p[1 + i] & 15] * s; q[16 + i] = V[p[1 + i] >> 4] * s; }
                }
                break;
            default: for (usize r = 0; r < n; ++r) decode(t.ty, p + r * rb, c, q + r * c);
        }
        return o;
    }
    std::vector<float> all(const std::string& n) const { const auto& x = t(n); return rows(x, 0, x.rows()); }

private:
#ifdef _WIN32
    struct File {
        HANDLE h; const u8* seen = nullptr; std::mutex m; explicit File(HANDLE x) : h(x) {} ~File() { if (seen) UnmapViewOfFile(seen); CloseHandle(h); } File(const File&) = delete;
        /// The whole file, as memory that the system fills when it is read.
        const u8* view() { const std::scoped_lock l(m); if (!seen) { const HANDLE x = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr); ensure(x != nullptr, "mapping refused ({})", GetLastError()); seen = static_cast<const u8*>(MapViewOfFile(x, FILE_MAP_READ, 0, 0, 0)); CloseHandle(x); ensure(seen != nullptr, "mapping refused ({})", GetLastError()); } return seen; }
    };
#else
    struct File { int fd; explicit File(int x) : fd(x) {} ~File() { ::close(fd); } File(const File&) = delete; };
#endif
    std::vector<std::shared_ptr<File>> files_;

    /// Files of a GGUF, split (`-00001-of-0000N`) or not.
    static std::vector<std::filesystem::path> parts(const std::filesystem::path& p) {
        const auto s = p.string(); const auto i = s.find("-00001-of-");
        if (i != std::string::npos && i + 15 <= s.size()) {
            const auto digits = s.substr(i + 10, 5); if (digits.find_first_not_of("0123456789") == std::string::npos) { std::vector<std::filesystem::path> v; for (int k = 1; k <= std::stoi(digits); ++k) v.emplace_back(s.substr(0, i) + std::format("-{:05}-of-", k) + s.substr(i + 10)); return v; }
        }
        return {p};
    }
    struct Reader {
        const u8* b; usize size, p = 0;
        const u8* take(usize n) { ensure(n <= size - p, "truncated GGUF header"); const u8* r = b + p; p += n; return r; }
        template <typename T> T get() { T v; std::memcpy(&v, take(sizeof(T)), sizeof(T)); return v; }
        std::string str() { const u64 n = get<u64>(); const auto* c = take(n); return utf8Lossy({reinterpret_cast<const char*>(c), n}); }
        Val val(u32 t) {
            switch (t) {
                case 0: return {static_cast<u64>(get<u8>())}; case 1: return {static_cast<i64>(get<i8>())}; case 2: return {static_cast<u64>(get<u16>())}; case 3: return {static_cast<i64>(get<std::int16_t>())};
                case 4: return {static_cast<u64>(get<u32>())}; case 5: return {static_cast<i64>(get<i32>())}; case 6: return {static_cast<double>(get<float>())}; case 7: return {get<u8>() != 0}; case 8: return {str()};
                case 9: { const u32 et = get<u32>(); const u64 n = get<u64>(); Array a; a.reserve(std::min<u64>(n, 1 << 20)); for (u64 i = 0; i < n; ++i) a.push_back(val(et)); return {std::move(a)}; }
                case 10: return {get<u64>()}; case 11: return {get<i64>()}; case 12: return {get<double>()}; default: fail("type GGUF {}", t);
            }
        }
    };
    void header(const std::filesystem::path& path, usize fi) {
#ifdef _WIN32
        const HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr); ensure(h != INVALID_HANDLE_VALUE, "cannot read the file: {}", path.string());
        files_.push_back(std::make_shared<File>(h)); LARGE_INTEGER size; GetFileSizeEx(h, &size); const u64 bytes = static_cast<u64>(size.QuadPart);
        const HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr); ensure(m != nullptr, "mapping refused: {}", path.string()); const File mapping(m);
        const auto* base = static_cast<const u8*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0)); ensure(base != nullptr, "mapping refused: {}", path.string());
        const struct View { const void* p; ~View() { UnmapViewOfFile(p); } } view{base};
#else
        const int h = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); ensure(h >= 0, "cannot read the file: {}", path.string());
        files_.push_back(std::make_shared<File>(h)); struct stat st{}; ensure(::fstat(h, &st) == 0, "cannot read the file: {}", path.string()); const u64 bytes = static_cast<u64>(st.st_size);
        const auto* base = static_cast<const u8*>(::mmap(nullptr, static_cast<usize>(bytes), PROT_READ, MAP_PRIVATE, h, 0)); ensure(base != MAP_FAILED, "mapping refused: {}", path.string());
        const struct View { const void* p; usize n; ~View() { ::munmap(const_cast<void*>(p), n); } } view{base, static_cast<usize>(bytes)};
#endif
        Reader r{base, static_cast<usize>(bytes)}; ensure(std::memcmp(r.take(4), "GGUF", 4) == 0, "not a GGUF file: {}", path.string());
        r.get<u32>(); const u64 nt = r.get<u64>(), nk = r.get<u64>();
        for (u64 i = 0; i < nk; ++i) { auto k = r.str(); const u32 t = r.get<u32>(); meta.try_emplace(std::move(k), r.val(t)); }
        std::vector<Tensor> ts;
        for (u64 i = 0; i < nt; ++i) {
            Tensor t; t.name = r.str(); const u32 nd = r.get<u32>(); for (u32 d = 0; d < nd; ++d) t.ne.push_back(r.get<u64>()); while (t.ne.size() > 2 && t.ne.back() == 1) t.ne.pop_back(); /* some writers pad to four dimensions */ if (t.ne.size() == 1) t.ne.push_back(1);
            const u32 g = r.get<u32>(); const auto ty = std::ranges::find(TYPES, g, &TyInfo::number); if (ty == TYPES.end()) fail("{}: ggml format {} not supported", t.name, g); t.ty = static_cast<Ty>(ty - TYPES.begin());
            t.off = r.get<u64>(); t.file = fi; ts.push_back(std::move(t));
        }
        const u64 al = maybe("general.alignment").value_or(32), start = roundUp(r.p, al);
        for (auto& t : ts) { t.off += start; auto n = t.name; tensors.try_emplace(std::move(n), std::move(t)); }
    }
};

/// Weights kept as they are for the GPU (`shaders/qwen/w.glsl`).
struct RawShape { usize per, size, from; }; // columns of a block, its length in uvec4, bytes in the file
inline RawShape rawShape(Ty t) { switch (t) { case Ty::F32: return {64, 16, 256}; case Ty::Bf16: return {64, 8, 128}; case Ty::Q8_0: return {128, 9, 136}; case Ty::Q5_1: return {64, 3, 48}; case Ty::Q4_1: return {64, 3, 40}; case Ty::Q4_K: return {256, 9, 144}; case Ty::Q5_K: return {256, 11, 176}; case Ty::Q6_K: return {256, 14, 210}; default: fail("{}: no kernel for this format", name(t)); } }
inline u32 rawFormat(Ty t) { if (!coded(t)) rawShape(t); return info(t == Ty::Q4_1 ? Ty::Q5_1 : t).number; }
/// Of a row held as codes, in uvec4: its scales, then the rest.
inline std::pair<usize, usize> codedRow(Ty t, usize cols) { switch (t) { case Ty::Q2_0: return {ceilDiv(cols, 512), ceilDiv(cols, 64)}; case Ty::Iq2S: return {ceilDiv(cols, 2048), cols / 256 * 5}; case Ty::Iq3Xxs: return {ceilDiv(cols, 2048) + ceilDiv(cols, 1024), cols / 256 * 6}; case Ty::Iq3S: return {cols / 256, cols / 256 * 6}; default: return {ceilDiv(cols, 256), ceilDiv(cols, 32)}; } }
inline usize rawTile(Ty t, usize cols) { if (coded(t)) { const auto [a, b] = codedRow(t, cols); return (a + b) * 64 * 16; } const auto s = rawShape(t); return ceilDiv(cols, s.per) * s.size * 64 * 16; }
/// At most 64 rows, as the file holds them. The formats held as codes: the scales of the row first, then the codes.
inline std::vector<u8> packRaw(Ty t, std::span<const u8> src, usize cols) {
    const usize rb = Tensor{"", {cols, 1}, t, 0, 0}.rowBytes(), rows = src.size() / rb; std::vector<u8> o(rawTile(t, cols));
    if (coded(t)) {
        const usize head = codedRow(t, cols).first; const auto [none, number, per, bytes] = info(t);
        if (t != Ty::Iq4 && t != Ty::Iq4Xs) {
            for (usize r = 0; r < rows; ++r) for (usize b = 0; b < cols / per; ++b) {
                const u8* x = src.data() + r * rb + b * bytes; const auto at = [&](usize k) { return &o[(k * 64 + r) * 16]; }; const usize n = codedRow(t, cols).second / (cols / per); const auto put = [&](usize k, const u8* y, usize many) { for (usize i = 0; i < many; ++i) std::memcpy(at(head + b * n + k + i), y + 16 * i, 16); };
                if (t == Ty::Q2_0) { u8 c[16]{}; for (usize i = 0; i < 64; ++i) c[i / 16 * 4 + i % 8 / 2] |= static_cast<u8>((x[2 + i / 4] >> i % 4 * 2 & 3) << (i % 2 * 4 + i / 8 % 2 * 2)); std::memcpy(at(b / 8) + b % 8 * 2, x, 2); put(0, c, 1); continue; }
                u8 s[32]{}; const auto sign = [&](usize i, u32 k) { if (k & 1) s[i / 32 * 4 + i % 8 / 2] |= static_cast<u8>(1u << (i % 2 * 4 + i / 8 % 4)); };
                if (t == Ty::Iq3Xxs) { u32 scales = 0; for (usize g = 0; g < 8; ++g) { u32 y; std::memcpy(&y, x + 66 + 4 * g, 4); scales |= y >> 28 << 4 * g; for (usize i = 0; i < 4; ++i) { u32 k = y >> 7 * i & 127; k |= static_cast<u32>(std::popcount(k) & 1) << 7; for (usize j = 0; j < 8; ++j) sign(32 * g + 8 * i + j, k >> j); } } std::memcpy(at(b / 8) + b % 8 * 2, x, 2); std::memcpy(at(ceilDiv(cols, 2048) + b / 4) + b % 4 * 4, &scales, 4); put(0, x + 2, 4); put(4, s, 2); }
                else if (t == Ty::Iq3S) { for (usize i = 0; i < 256; ++i) sign(i, x[74 + i / 8] >> i % 8); std::memcpy(at(b), x, 2); std::memcpy(at(b) + 4, x + 106, 4); std::memcpy(at(b) + 8, x + 66, 8); put(0, x + 2, 4); put(4, s, 2); }
                else { for (usize i = 0; i < 256; ++i) sign(i, x[34 + i / 8] >> i % 8); std::memcpy(at(b / 8) + b % 8 * 2, x, 2); put(0, x + 2, 2); put(2, s, 2); put(4, x + 66, 1); }
            }
            return o;
        }
        std::vector<u32> s(ceilDiv(cols, 64)); std::vector<u8> c(cols);
        for (usize r = 0; r < rows; ++r) { codes(t, src.data() + r * rb, cols, s, c); for (usize i = 0; i < s.size(); ++i) std::memcpy(&o[(i / 4 * 64 + r) * 16 + i % 4 * 4], &s[i], 4); for (usize i = 0; i < cols; i += 2) o[((head + i / 32) * 64 + r) * 16 + i % 32 / 2] = static_cast<u8>(c[i] | c[i + 1] << 4); }
        return o;
    }
    const auto s = rawShape(t); const usize blocks = ceilDiv(cols, s.per);
    for (usize r = 0; r < rows; ++r) for (usize b = 0; b < blocks; ++b) {
        const u8* x = src.data() + r * rb + b * s.from; const usize n = std::min(s.from, rb - b * s.from); const auto at = [&](usize k) { return &o[((b * s.size + k) * 64 + r) * 16]; };
        if (t == Ty::Q8_0) for (usize i = 0; i < n / 34; ++i) { std::memcpy(at(0) + 2 * i, x + 34 * i, 2); for (usize k = 0; k < 32; ++k) at(1 + 2 * i + k / 16)[k % 16] = x[34 * i + 2 + k] ^ 128; }
        else if (t == Ty::Q4_1) for (usize i = 0; i < n / 20; ++i) { std::memcpy(at(0) + 8 * i, x + 20 * i, 4); std::memcpy(at(1 + i), x + 20 * i + 4, 16); }
        else if (t == Ty::Q5_1) for (usize i = 0; i < n / 24; ++i) { std::memcpy(at(0) + 8 * i, x + 24 * i, 8); std::memcpy(at(1 + i), x + 24 * i + 8, 16); }
        else for (usize k = 0; k * 16 < n; ++k) std::memcpy(at(k), x + 16 * k, std::min<usize>(16, n - 16 * k));
    }
    return o;
}

} // namespace halo
