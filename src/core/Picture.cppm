// Author: UnusMundusWave
//
// Halo — picture: from a PNG or JPEG file to pixels, and the tokens that stand for an image in the text.
module;
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#include <wrl/client.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module halo.picture;
import halo.util;

namespace halo {
#ifdef _WIN32
using Microsoft::WRL::ComPtr;
void done(HRESULT r, const char* what) { ensure(SUCCEEDED(r), "the image cannot be read ({}: {:08x})", what, static_cast<u32>(r)); }
struct Com { HRESULT r = CoInitializeEx(nullptr, COINIT_MULTITHREADED); Com() = default; ~Com() { if (SUCCEEDED(r)) CoUninitialize(); } Com(const Com&) = delete; Com& operator=(const Com&) = delete; };
#endif
}

export namespace halo {

/// Three bytes per pixel, row after row, from the top left.
struct Image { usize wide = 0, high = 0; std::vector<u8> rgb; };

/// The image as it should be seen, when the camera says how it was held (`way`: the orientation of EXIF, 1 to 8).
inline Image upright(Image a, usize way) {
    if (way < 2 || way > 8) return a; const usize W = a.wide, H = a.high; Image o{way > 4 ? H : W, way > 4 ? W : H, std::vector<u8>(a.rgb.size())};
    for (usize y = 0; y < o.high; ++y) for (usize x = 0; x < o.wide; ++x) {
        const usize u = way == 2 || way == 3 ? W - 1 - x : way == 4 ? x : way == 5 || way == 6 ? y : W - 1 - y, v = way == 2 ? y : way == 3 || way == 4 ? H - 1 - y : way == 5 || way == 8 ? x : H - 1 - x;
        std::memcpy(&o.rgb[(y * o.wide + x) * 3], &a.rgb[(v * W + u) * 3], 3);
    }
    return o;
}

/// Reads a PNG or a JPEG. What is transparent is laid on white.
inline Image decodeImage(std::span<const u8> file) {
    constexpr std::array<u8, 8> PNG{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'}; constexpr std::array<u8, 3> JPEG{0xFF, 0xD8, 0xFF}; const auto starts = [&](const auto& m) { return file.size() > m.size() && std::equal(m.begin(), m.end(), file.begin()); };
    ensure(starts(PNG) || starts(JPEG), "a PNG or JPEG image expected");
#ifdef _WIN32
    const Com com; ComPtr<IWICImagingFactory> f; done(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f)), "factory");
    ComPtr<IWICStream> s; done(f->CreateStream(&s), "stream"); std::vector<u8> held(file.begin(), file.end()); done(s->InitializeFromMemory(held.data(), static_cast<DWORD>(held.size())), "memory");
    ComPtr<IWICBitmapDecoder> d; done(f->CreateDecoderFromStream(s.Get(), nullptr, WICDecodeMetadataCacheOnDemand, &d), "format"); ComPtr<IWICBitmapFrameDecode> one; done(d->GetFrame(0, &one), "frame");
    UINT w = 0, h = 0; done(one->GetSize(&w, &h), "size"); ensure(w > 0 && h > 0 && static_cast<u64>(w) * h <= 100'000'000, "an image of {} by {} pixels: 100 million at most", w, h);
    ComPtr<IWICFormatConverter> c; done(f->CreateFormatConverter(&c), "converter"); done(c->Initialize(one.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom), "colours");
    std::vector<u8> x(static_cast<usize>(w) * h * 4); done(c->CopyPixels(nullptr, w * 4, static_cast<UINT>(x.size()), x.data()), "pixels");
    usize way = 1; if (ComPtr<IWICMetadataQueryReader> q; SUCCEEDED(one->GetMetadataQueryReader(&q))) { PROPVARIANT v; PropVariantInit(&v); if (SUCCEEDED(q->GetMetadataByName(L"/app1/ifd/{ushort=274}", &v)) && v.vt == VT_UI2) way = v.uiVal; PropVariantClear(&v); }
    Image o{w, h, std::vector<u8>(static_cast<usize>(w) * h * 3)}; for (usize i = 0; i < static_cast<usize>(w) * h; ++i) for (usize k = 0; k < 3; ++k) { const u32 a = x[i * 4 + 3]; o.rgb[i * 3 + k] = static_cast<u8>((x[i * 4 + k] * a + 255 * (255 - a) + 127) / 255); }
    return upright(std::move(o), way);
#else
    fail("this build does not read images");
#endif
}

/// A token at or above this number is a square of an image: the number of its image, then its place in it, row after row. Two images never share a token, so two texts that share their tokens show the same images.
constexpr u32 PICTURE = 0x80000000u; constexpr usize SQUARES = 4096;
constexpr bool isPicture(u32 t) { return t >= PICTURE; }

struct Picture {
    u32 id = 0; usize rows = 0, cols = 0; std::vector<u32> tokens; ///< the squares, and what the model expects after each row
    std::vector<u8> file; std::vector<float> seen; ///< seen: a vector per square, once the model has looked; the file is then let go. Only the thread of the engine writes them.
};

/// How a model takes images. `mark`: the token that stands for one in the text of the template. `shape`: rows and columns of squares for a size in pixels. `row`, `end`: the tokens after each row and after the last one, for a model that wants them.
struct Reading { u32 mark; std::function<std::pair<usize, usize>(usize wide, usize high)> shape; std::optional<u32> row = {}, end = {}; };

/// The images that a model was shown. The same file always gets the same tokens. Usable from any thread.
class Album {
public:
    explicit Album(Reading r) : mark(r.mark), how_(std::move(r)) {}
    const u32 mark;

    std::shared_ptr<Picture> open(std::span<const u8> file) {
        const std::pair key{hash64(file), other(file)}; std::optional<std::pair<usize, usize>> shape; u32 id = 0; { const std::scoped_lock l(m_); if (const auto i = ids_.find(key); i != ids_.end()) { if (auto p = alive_[i->second].lock()) { keep(p); return p; } id = i->second; shape = shapes_[id]; } }
        const bool fresh = !shape; if (fresh) { const auto a = decodeImage(file); shape = how_.shape(a.wide, a.high); ensure(shape->first > 0 && shape->second > 0 && shape->first * shape->second <= SQUARES, "an image of {} by {} squares", shape->first, shape->second); }
        const std::scoped_lock l(m_); if (fresh) { ensure(shapes_.size() < (PICTURE >> 12), "too many images since the start"); const auto [i, added] = ids_.try_emplace(key, static_cast<u32>(shapes_.size())); id = i->second; if (added) { shapes_.push_back(*shape); alive_.emplace_back(); } }
        if (auto p = alive_[id].lock()) { keep(p); return p; } const auto [rows, cols] = *shape; auto p = std::make_shared<Picture>(Picture{id, rows, cols, {}, {file.begin(), file.end()}, {}});
        for (usize r = 0; r < rows; ++r) { for (usize c = 0; c < cols; ++c) p->tokens.push_back(PICTURE | id << 12 | static_cast<u32>(r * cols + c)); if (const auto t = r + 1 < rows ? how_.row : how_.end) p->tokens.push_back(*t); }
        alive_[id] = p; keep(p); return p;
    }
    /// The image of a token.
    std::shared_ptr<Picture> find(u32 t) const { const std::scoped_lock l(m_); auto p = alive_.at((t - PICTURE) >> 12).lock(); ensure(p != nullptr, "this image is gone"); return p; }
    /// Its rows and columns of squares.
    std::pair<usize, usize> shape(u32 t) const { const std::scoped_lock l(m_); return shapes_.at((t - PICTURE) >> 12); }

private:
    static constexpr usize KEEP = 16; ///< images ready to be asked about again; those of a request under way stay with it
    Reading how_; mutable std::mutex m_; std::map<std::pair<u64, u64>, u32> ids_; std::vector<std::pair<usize, usize>> shapes_; std::vector<std::weak_ptr<Picture>> alive_; std::list<std::shared_ptr<Picture>> recent_;
    void keep(const std::shared_ptr<Picture>& p) { recent_.remove(p); recent_.push_front(p); if (recent_.size() > KEEP) recent_.pop_back(); }
    /// Another hash, that does not agree with the first by chance.
    static u64 other(std::span<const u8> b) { u64 h = 0x2545F4914F6CDD1Dull + b.size(); for (const u8 x : b) h = (h ^ x) * 0x100000001B3ull; return h ^ (h >> 29); }
};

/// The bytes of a base64 text.
inline std::vector<u8> fromBase64(std::string_view s) {
    std::vector<u8> o; o.reserve(s.size() / 4 * 3); u32 w = 0; usize n = 0; bool over = false;
    for (const char c : s) {
        if (c == '\r' || c == '\n' || c == ' ' || c == '\t') continue; if (c == '=') { over = true; continue; }
        const int v = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' || c == '-' ? 62 : c == '/' || c == '_' ? 63 : -1; ensure(v >= 0 && !over, "the image is not written in base64");
        w = w << 6 | static_cast<u32>(v); if (++n % 4 != 0) { if (n % 4 > 1) o.push_back(static_cast<u8>(w >> (n % 4 == 2 ? 4 : 2))); } else o.push_back(static_cast<u8>(w));
    }
    ensure(n % 4 != 1, "the image is cut short"); return o;
}

} // namespace halo
