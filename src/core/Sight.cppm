// Author: UnusMundusWave
//
// Halo — sight: how a model sees an image. A few dozen blocks look at its patches, each at all the others; then four neighbours become one vector of the state, which enters the text model in place of a word.
module;
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <initializer_list>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
export module halo.sight;
import halo.util;
import halo.gguf;
import halo.quant;
import halo.vk;
import halo.picture;

extern "C++" std::span<const std::uint32_t> haloSpirv(std::string_view name); // cmake/Shaders.cmake

export namespace halo {

/// The size at which Qwen3.8 reads an image: sides that are multiples of 32, the same shape as near as can be, from 64 to `most` squares of 32 pixels.
inline std::pair<usize, usize> qwenSize(usize wide, usize high, usize most) {
    constexpr double SIDE = 32, LEAST = 64 * SIDE * SIDE; const double w = static_cast<double>(wide), h = static_cast<double>(high), top = static_cast<double>(most) * SIDE * SIDE; ensure(std::max(w, h) <= 200 * std::min(w, h), "an image of {} by {} pixels: one side is more than 200 times the other", wide, high);
    double a = std::nearbyint(w / SIDE) * SIDE, b = std::nearbyint(h / SIDE) * SIDE;
    if (a * b > top) { const double k = std::sqrt(w * h / top); a = std::max(SIDE, std::floor(w / k / SIDE) * SIDE); b = std::max(SIDE, std::floor(h / k / SIDE) * SIDE); }
    else if (a * b < LEAST) { const double k = std::sqrt(LEAST / (w * h)); a = std::ceil(w * k / SIDE) * SIDE; b = std::ceil(h * k / SIDE) * SIDE; }
    return {static_cast<usize>(a), static_cast<usize>(b)};
}

inline std::string sightOf(const Gguf& g) { auto k = g.text("clip.projector_type"); return k.empty() ? g.text("clip.vision.projector_type") : k; }

inline std::pair<usize, usize> museSize(usize wide, usize high, usize most) {
    constexpr double SIDE = 28; const double w = static_cast<double>(wide), h = static_cast<double>(high), top = static_cast<double>(most), shape = h / w; double b = h / SIDE, a = w / SIDE; if (a * b > top) { const double r = a / b; b = std::sqrt(top / r); a = b * r; }
    std::pair<usize, usize> best{0, 0}; double far = 0; for (const double y : {std::floor(b), std::ceil(b)}) for (const double x : {std::floor(a), std::ceil(a)}) { if (y < 1 || x < 1 || y * x > top) continue; const double d = std::abs(y / x - shape); if (best.first == 0 || d < far || (d == far && x * y > static_cast<double>(best.first * best.second))) { best = {static_cast<usize>(x), static_cast<usize>(y)}; far = d; } }
    if (best.first == 0) best = {static_cast<usize>(std::max(1., std::nearbyint(a))), static_cast<usize>(std::max(1., std::nearbyint(b)))}; if (best.first * best.second > most) { if (best.first > best.second) best.first = most / best.second; else best.second = most / best.first; } return {best.first * 28, best.second * 28};
}

inline Image resized(const Image& a, usize wide, usize high, bool lanczos) {
    struct Reach { usize from; std::vector<float> w; };
    const auto reaches = [lanczos](usize in, usize out) {
        const auto cubic = [](double x) { x = std::abs(x); return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0; }; const auto wave = [](double x) { const double y = x * 3.14159265358979323846; return x == 0 ? 1. : std::sin(y) / y; }; const double scale = static_cast<double>(in) / static_cast<double>(out), wider = std::max(scale, 1.), reach = (lanczos ? 3 : 2) * wider; std::vector<Reach> v(out);
        for (usize i = 0; i < out; ++i) { const double c = (static_cast<double>(i) + 0.5) * scale; const auto from = static_cast<usize>(std::max(0., c - reach + 0.5)), to = static_cast<usize>(std::min(static_cast<double>(in), c + reach + 0.5)); std::vector<double> k; double sum = 0; for (usize x = from; x < to; ++x) { const double d = (static_cast<double>(x) - c + 0.5) / wider; k.push_back(!lanczos ? cubic(d) : std::abs(d) < 3 ? wave(d) * wave(d / 3) : 0); sum += k.back(); } v[i].from = from; for (const double x : k) v[i].w.push_back(static_cast<float>(x / sum)); }
        return v;
    };
    const auto byte = [](float x) { return static_cast<u8>(std::clamp(x + 0.5f, 0.f, 255.f)); }; Image m = a;
    if (wide != a.wide) { m = {wide, a.high, std::vector<u8>(wide * a.high * 3)}; const auto r = reaches(a.wide, wide); parallelFor(a.high, [&](usize y) { const u8* s = &a.rgb[y * a.wide * 3]; for (usize x = 0; x < wide; ++x) for (usize k = 0; k < 3; ++k) { float t = 0; for (usize i = 0; i < r[x].w.size(); ++i) t += r[x].w[i] * static_cast<float>(s[(r[x].from + i) * 3 + k]); m.rgb[(y * wide + x) * 3 + k] = byte(t); } }); }
    if (high == a.high) return m; Image o{wide, high, std::vector<u8>(wide * high * 3)}; const auto r = reaches(a.high, high);
    parallelFor(high, [&](usize y) { std::vector<float> t(wide * 3); for (usize i = 0; i < r[y].w.size(); ++i) { const u8* s = &m.rgb[(r[y].from + i) * wide * 3]; for (usize x = 0; x < t.size(); ++x) t[x] += r[y].w[i] * static_cast<float>(s[x]); } for (usize x = 0; x < t.size(); ++x) o.rgb[y * wide * 3 + x] = byte(t[x]); });
    return o;
}

/// What the image parts of the models share: their weights on the GPU, and the steps of a block.
class Sight {
public:
    virtual ~Sight() = default;
    /// What an album has to know. `mark`: the token of an image in the vocabulary.
    virtual Reading reading(u32 mark) const = 0;
    /// The pixels of a file as this model reads them.
    virtual std::vector<u8> pixels(std::span<const u8> file) const = 0;
    /// Looks at an image: a vector for each of its squares.
    virtual void look(Picture& p) = 0;

protected:
    struct Matrix { Buf w; usize rows = 0, cols = 0; u32 fmt = 0; };
    Sight(Gpu& gpu, const std::string& path) : gpu_(gpu), g_(Gguf::open(path)) {}
    Gpu& gpu_; Gguf g_; std::map<std::pair<std::string, std::vector<u32>>, VkPipeline> pipes_; bool near_ = false;

    static u32 u(usize x) { return static_cast<u32>(x); }
    static Pc P(u64 a) { return Pc().p(a); }
    Buf vec(const std::string& k, usize size) { auto v = g_.all(k); ensure(v.size() == size, "{}: {} values", k, v.size()); v.resize(roundUp(size, 64)); const auto b = gpu_.alloc(v.size() * 4, Kind::Vram); b.write(0, bytesOf(v)); return b; }
    Matrix matrix(const std::string& k) { const auto& f = g_.t(k); const usize rb = f.rowBytes(); return packed(f.ty, f.rows(), f.cols(), [&](usize from, usize n) { std::vector<u8> b(n * rb); g_.readAt(f, from * rb, b); return b; }); }
    /// `read`: the bytes of n rows.
    template <typename F> Matrix packed(Ty ty, usize rows, usize cols, F&& read) { const usize tile = rawTile(ty, cols), tiles = ceilDiv(rows, 64); Matrix m{gpu_.alloc(tile * roundUp(tiles, 2), Kind::Vram), rows, roundUp(cols, 64), rawFormat(ty)}; parallelFor(tiles, [&](usize i) { m.w.write(i * tile, packRaw(ty, read(i * 64, std::min<usize>(64, rows - i * 64)), cols)); }); return m; }

    VkPipeline pipe(const std::string& n, std::initializer_list<u32> spec, u32 lanes) { auto& p = pipes_[{n, spec}]; if (!p) p = gpu_.pipe(haloSpirv(n), spec, lanes); return p; }
    /// `x` in half precision, `y` in single: one vector of xs and of ys values per patch.
    Cmd product(const Matrix& m, u64 x, usize xs, u64 y, usize ys, usize n) { return {pipe("qwen_gemm", {m.fmt, u(m.cols), 0, 1, 0}, 32), P(m.w.addr).p(x).p(y).u(u(m.rows)).u(u(n)).u(u(xs)).u(u(ys)), u(ceilDiv(n, 128)), u(ceilDiv(m.rows, 128))}; }
    Cmd norm(usize width, const Buf& x, const Buf& gain, const Buf* off, const Buf& to, usize n, float eps) { return {pipe(near_ ? "sight_norm_near" : "sight_norm", {u(width), off != nullptr}, 64), P(x.addr).p(gain.addr).p(off ? off->addr : 0).p(to.addr).f(std::span(&eps, 1)), u(n), 1}; }
    Cmd sum(usize width, u64 y, const Buf* off, u64 x, usize n) { return {pipe("sight_sum", {u(width), off != nullptr}, 64), P(y).p(off ? off->addr : 0).p(x), u(n), 1}; }
    enum class Bend : u32 { Tanh, Exact, Plain, Gated };
    Cmd bend(Bend how, usize wide, usize there, u64 y, u64 off, u64 to, usize n) { return {pipe(near_ ? "sight_gelu_near" : "sight_gelu", {u(wide), u(there), static_cast<u32>(how)}, 64), P(y).p(off).p(to), u(n), 1}; }
};

/// The one of Qwen3.8: 27 blocks, patches of 16 pixels, a learned place on a grid of 48 by 48.
class QwenSight final : public Sight {
public:
    /// `width`: values of a state of the text model; `most`: squares per image.
    QwenSight(Gpu& gpu, const std::string& path, usize width, usize most) : Sight(gpu, path), most_(std::clamp<usize>(most ? most : 2048, 256, SQUARES)) {
        const auto n = [&](const char* k) { return g_.num(std::format("clip.vision.{}", k)); };
        ensure(g_.text("clip.projector_type") == "qwen3vl_merger" && n("projection_dim") == width && width == OUT && n("embedding_length") == W && n("feed_forward_length") == UNITS && n("attention.head_count") == HEADS && n("patch_size") == SIDE && n("spatial_merge_size") == 2, "{}: the images of Qwen3.8 Flash Next expected (qwen3vl_merger, {} values)", path, OUT);
        // both frames of a still image are the same: their weights are summed; one row per value of the patch
        const auto a = g_.all("v.patch_embd.weight"), b = g_.all("v.patch_embd.weight.1"); ensure(a.size() == PIXELS * W && b.size() == a.size(), "v.patch_embd"); patch_.resize(a.size()); for (usize r = 0; r < W; ++r) for (usize c = 0; c < PIXELS; ++c) patch_[c * W + r] = a[r * PIXELS + c] + b[r * PIXELS + c];
        patchOff_ = g_.all("v.patch_embd.bias"); places_ = g_.all("v.position_embd.weight"); ensure(patchOff_.size() == W && places_.size() == GRID * GRID * W, "v.position_embd");
        for (usize i = 0; i < n("block_count"); ++i) { const auto k = [i](const char* s) { return std::format("v.blk.{}.{}", i, s); }; blocks_.push_back({vec(k("ln1.weight"), W), vec(k("ln1.bias"), W), vec(k("ln2.weight"), W), vec(k("ln2.bias"), W), matrix(k("attn_qkv.weight")), matrix(k("attn_out.weight")), matrix(k("ffn_up.weight")), matrix(k("ffn_down.weight")), vec(k("attn_qkv.bias"), 3 * W), vec(k("attn_out.bias"), W), vec(k("ffn_up.bias"), UNITS), vec(k("ffn_down.bias"), W)}); }
        gain_ = vec("v.post_ln.weight", W); off_ = vec("v.post_ln.bias", W); join_ = matrix("mm.0.weight"); joinOff_ = vec("mm.0.bias", 4 * W); last_ = matrix("mm.2.weight"); lastOff_ = g_.all("mm.2.bias"); ensure(lastOff_.size() == OUT, "mm.2.bias");
        const usize N = roundUp(most_ * 4, 16); const auto v = [&](usize bytes) { return gpu.alloc(N * bytes, Kind::Vram); }; x_ = v(W * 4); low_ = v(W * 2); y_ = v(WIDE * 4); heads_ = v(3 * HEADS * KEPT * 2); units_ = v(WIDE * 2); turn_ = v(TURN * 2 * 4); out_ = gpu.alloc(roundUp(most_, 16) * OUT * 4, Kind::Host);
    }

    Reading reading(u32 mark) const override { return {mark, [most = most_](usize wide, usize high) { const auto [w, h] = qwenSize(wide, high, most); return std::pair{h / 32, w / 32}; }}; }
    std::vector<u8> pixels(std::span<const u8> file) const override { return ready(file).rgb; }
    void look(Picture& p) override {
        const usize R = p.rows * 2, C = p.cols * 2, n = R * C, N = roundUp(n, 16); const auto image = ready(p.file); ensure(n > 0 && p.rows * p.cols <= most_ && image.wide == C * SIDE && image.high == R * SIDE, "an image of {} by {} squares", p.rows, p.cols); enter(image, p.cols, n); const float E = 1e-6f;
        for (const auto& b : blocks_) {
            Phases ph; const auto add = [&](Cmd&& x) { ph.push_back({std::move(x)}); };
            add(norm(W, x_, b.gain, &b.off, low_, n, E)); add(product(b.in, low_.addr, W, y_.addr, 3 * W, n)); add({pipe("sight_turn", {1}, 64), P(y_.addr).p(b.inOff.addr).p(turn_.addr).p(heads_.addr).u(u(n)).u(u(N)).u(0), u(N), 3 * HEADS});
            add({pipe("sight_attention", {}, 32), P(heads_.addr).p(low_.addr).u(u(n)).u(u(N)), u(N / 16), HEADS}); add(product(b.out, low_.addr, W, y_.addr, W, n)); add(sum(W, y_.addr, &b.outOff, x_.addr, n));
            add(norm(W, x_, b.gain2, &b.off2, low_, n, E)); add(product(b.up, low_.addr, W, y_.addr, WIDE, n)); add(bend(Bend::Tanh, WIDE, UNITS, y_.addr, b.upOff.addr, units_.addr, n)); add(product(b.down, units_.addr, WIDE, y_.addr, W, n)); add(sum(W, y_.addr, &b.downOff, x_.addr, n)); gpu_.run(ph, false);
        }
        const usize t = n / 4; const Phases ph{{norm(W, x_, gain_, &off_, low_, n, E)}, {product(join_, low_.addr, 4 * W, y_.addr, 4 * W, t)}, {bend(Bend::Exact, 4 * W, 4 * W, y_.addr, joinOff_.addr, units_.addr, t)}, {product(last_, units_.addr, 4 * W, out_.addr, OUT, t)}}; gpu_.run(ph, false);
        const auto o = out_.floats(t * OUT); p.seen.resize(t * OUT); for (usize i = 0; i < t; ++i) for (usize k = 0; k < OUT; ++k) p.seen[i * OUT + k] = o[i * OUT + k] + lastOff_[k];
    }

private:
    static constexpr usize W = 1152, UNITS = 4304, WIDE = roundUp(UNITS, 64), HEADS = 16, TURN = 36, KEPT = 80, OUT = 2560, SIDE = 16, PIXELS = 3 * SIDE * SIDE, GRID = 48; ///< KEPT: the 72 values of a head, and room up to a multiple of 16
    struct Block { Buf gain, off, gain2, off2; Matrix in, out, up, down; Buf inOff, outOff, upOff, downOff; };
    usize most_; std::vector<float> patch_, patchOff_, places_, lastOff_; std::vector<Block> blocks_; Buf gain_, off_, joinOff_, x_, low_, y_, heads_, units_, turn_, out_; Matrix join_, last_;

    Image ready(std::span<const u8> file) const { const auto a = decodeImage(file); const auto [w, h] = qwenSize(a.wide, a.high, most_); return resized(a, w, h, false); }
    /// What the processor prepares: each patch as a vector, with its place in the image, and the angles of its row and column. The four patches of a square follow one another.
    void enter(const Image& image, usize cols, usize n) {
        const usize C = cols * 2, R = n / C, stride = image.wide * 3; const auto part = [](usize i, usize size) { const float x = size > 1 ? static_cast<float>(i) * static_cast<float>(GRID - 1) / static_cast<float>(size - 1) : 0; const auto a = std::min(static_cast<usize>(x), GRID - 1); return std::tuple{a, std::min(a + 1, GRID - 1), x - static_cast<float>(a)}; };
        parallelFor(n, [&](usize i) {
            const usize s = i / 4, r = s / cols * 2 + (i >> 1 & 1), c = s % cols * 2 + (i & 1); std::vector<float> v = patchOff_;
            for (usize k = 0; k < 3; ++k) for (usize y = 0; y < SIDE; ++y) for (usize x = 0; x < SIDE; ++x) { const float a = static_cast<float>(image.rgb[(r * SIDE + y) * stride + (c * SIDE + x) * 3 + k]) / 127.5f - 1; const float* w = &patch_[((k * SIDE + y) * SIDE + x) * W]; for (usize j = 0; j < W; ++j) v[j] += a * w[j]; }
            const auto [r0, r1, rt] = part(r, R); const auto [c0, c1, ct] = part(c, C); for (const auto& [at, much] : {std::pair{r0 * GRID + c0, (1 - rt) * (1 - ct)}, std::pair{r0 * GRID + c1, (1 - rt) * ct}, std::pair{r1 * GRID + c0, rt * (1 - ct)}, std::pair{r1 * GRID + c1, rt * ct}}) for (usize j = 0; j < W; ++j) v[j] += much * places_[at * W + j];
            x_.write(i * W * 4, bytesOf(v)); std::vector<float> t(TURN * 2); for (usize k = 0; k < TURN; ++k) { const float a = static_cast<float>(k < TURN / 2 ? r : c) / std::pow(10000.f, static_cast<float>(k % (TURN / 2)) / (TURN / 2)); t[k] = std::cos(a); t[TURN + k] = std::sin(a); } turn_.write(i * TURN * 8, bytesOf(t));
        });
    }
};

/// The one of NemoChonk Nano: 30 blocks, patches of 14 pixels, gated units; the text model wants a token after each row.
class NanoSight final : public Sight {
public:
    NanoSight(Gpu& gpu, const std::string& path, usize width, usize most) : Sight(gpu, path), most_(std::clamp<usize>(most ? most : LONGEST * LONGEST, 256, LONGEST * LONGEST)) {
        const auto n = [&](const char* k) { return g_.num(std::format("clip.vision.{}", k)); };
        ensure(g_.text("clip.projector_type") == "pixtral" && n("projection_dim") == width && width == OUT && n("embedding_length") == W && n("feed_forward_length") == UNITS && n("attention.head_count") == HEADS && n("patch_size") == SIDE && n("spatial_merge_size") == 2 && n("image_size") == LONGEST * SQUARE, "{}: the images of NemoChonk Nano expected (pixtral, {} values)", path, OUT);
        const auto a = g_.all("v.patch_embd.weight"); ensure(a.size() == PIXELS * W, "v.patch_embd"); patch_.resize(a.size()); for (usize r = 0; r < W; ++r) for (usize c = 0; c < PIXELS; ++c) patch_[c * W + r] = a[r * PIXELS + c]; first_ = g_.all("v.pre_ln.weight"); ensure(first_.size() == W, "v.pre_ln");
        for (usize i = 0; i < n("block_count"); ++i) { const auto k = [i](const char* s) { return std::format("v.blk.{}.{}.weight", i, s); }; blocks_.push_back({vec(k("ln1"), W), vec(k("ln2"), W), matrix(k("attn_q")), matrix(k("attn_k")), matrix(k("attn_v")), matrix(k("attn_out")), matrix(k("ffn_gate")), matrix(k("ffn_up")), matrix(k("ffn_down"))}); }
        gain_ = vec("mm.input_norm.weight", W); one_ = matrix("mm.1.weight"); two_ = matrix("mm.2.weight"); const auto m = g_.all("mm.patch_merger.weight"); ensure(m.size() == W * 4 * W, "mm.patch_merger"); // its columns: for each value, the four patches; here patch after patch
        join_ = packed(Ty::F32, W, 4 * W, [&](usize from, usize many) { std::vector<float> v(many * 4 * W); for (usize r = 0; r < many; ++r) for (usize q = 0; q < 4; ++q) for (usize c = 0; c < W; ++c) v[(r * 4 + q) * W + c] = m[(from + r) * 4 * W + c * 4 + q]; const auto b = bytesOf(v); return std::vector<u8>(b.begin(), b.end()); });
        const usize N = roundUp(most_ * 4, 16), few = std::min(N, PART); const auto v = [&](usize many, usize bytes) { return gpu.alloc(many * bytes, Kind::Vram); }; x_ = v(N, W * 4); low_ = v(N, W * 2); y_ = v(few, 2 * UNITS * 4); heads_ = v(N, 3 * W * 2); units_ = v(few, UNITS * 2); turn_ = v(N, W / HEADS * 4); out_ = gpu.alloc(roundUp(most_, 16) * OUT * 4, Kind::Host);
    }

    Reading reading(u32 mark) const override { return {mark, [most = most_](usize wide, usize high) { const auto [w, h] = size(wide, high, most); return std::pair{h / SQUARE, w / SQUARE}; }, 12, 13}; }
    std::vector<u8> pixels(std::span<const u8> file) const override { const auto v = ready(file).second; const auto b = bytesOf(v); return {b.begin(), b.end()}; }
    void look(Picture& p) override {
        const usize R = p.rows * 2, C = p.cols * 2, n = R * C, N = roundUp(n, 16); const auto [size, image] = ready(p.file); ensure(n > 0 && p.rows * p.cols <= most_ && size.first == C * SIDE && size.second == R * SIDE, "an image of {} by {} squares", p.rows, p.cols); enter(image, p.cols, n);
        for (const auto& b : blocks_) {
            Phases ph; const auto parts = [&](auto&& f) { for (usize i = 0; i < n; i += PART) f(i, std::min(PART, n - i)); }; const auto add = [&](Phase&& x) { ph.push_back(std::move(x)); };
            add({norm(W, x_, b.gain, nullptr, low_, n, 1e-5f)}); parts([&](usize i, usize t) { const u64 x = low_.addr + i * W * 2; add({product(b.q, x, W, y_.addr, 3 * W, t), product(b.k, x, W, y_.addr + W * 4, 3 * W, t), product(b.v, x, W, y_.addr + 2 * W * 4, 3 * W, t)}); add({{pipe("sight_turn_nano", {0}, 64), P(y_.addr).p(0).p(turn_.addr).p(heads_.addr).u(u(n)).u(u(N)).u(u(i)), u(i + t == n ? N - i : t), 3 * HEADS}}); });
            add({{pipe("sight_attention_nano", {}, 32), P(heads_.addr).p(low_.addr).u(u(n)).u(u(N)), u(N / 16), HEADS}}); parts([&](usize i, usize t) { add({product(b.out, low_.addr + i * W * 2, W, y_.addr, W, t)}); add({sum(W, y_.addr, nullptr, x_.addr + i * W * 4, t)}); }); add({norm(W, x_, b.gain2, nullptr, low_, n, 1e-5f)}); const u64 up = y_.addr + std::min(roundUp(n, 16), PART) * UNITS * 4;
            parts([&](usize i, usize t) { const u64 x = low_.addr + i * W * 2; add({product(b.gate, x, W, y_.addr, UNITS, t), product(b.up, x, W, up, UNITS, t)}); add({bend(Bend::Gated, UNITS, UNITS, up, y_.addr, units_.addr, t)}); add({product(b.down, units_.addr, UNITS, y_.addr, W, t)}); add({sum(W, y_.addr, nullptr, x_.addr + i * W * 4, t)}); }); gpu_.run(ph, false);
        }
        const usize t = n / 4; const Phases ph{{norm(W, x_, gain_, nullptr, low_, n, 1e-5f)}, {product(join_, low_.addr, 4 * W, y_.addr, W, t)}, {half(y_, W, low_, t)}, {product(one_, low_.addr, W, y_.addr, OUT, t)}, {bend(Bend::Plain, OUT, OUT, y_.addr, 0, units_.addr, t)}, {product(two_, units_.addr, OUT, out_.addr, OUT, t)}}; gpu_.run(ph, false);
        const auto o = out_.floats(t * OUT); p.seen.assign(o.begin(), o.end());
    }

private:
    static constexpr usize W = 2048, UNITS = 6144, HEADS = 16, OUT = 3072, SIDE = 14, SQUARE = 2 * SIDE, PIXELS = 3 * SIDE * SIDE, LONGEST = 55, PART = 4096; ///< LONGEST: squares along the longest side; PART: patches whose units are computed together
    struct Block { Buf gain, gain2; Matrix q, k, v, out, gate, up, down; };
    usize most_; std::vector<float> patch_, first_; std::vector<Block> blocks_; Buf gain_, x_, low_, y_, heads_, units_, turn_, out_; Matrix join_, one_, two_;

    Cmd half(const Buf& x, usize width, const Buf& to, usize n) { return {pipe("tohalf", {}, 64), P(x.addr).p(to.addr).u(u(width * n / 4)), u(ceilDiv(width * n, 2048)), 1}; }
    /// Never larger than it is, but for sides that are whole squares.
    static std::pair<usize, usize> size(usize wide, usize high, usize most) {
        const double w = static_cast<double>(wide), h = static_cast<double>(high), top = static_cast<double>(LONGEST * SQUARE); double k = std::max({w / top, h / top, 1.});
        for (;; k *= 1.01) { const auto side = [&](double x) { return (static_cast<usize>(std::max(1., k > 1 ? std::nearbyint(x / k) : x)) - 1) / SQUARE + 1; }; const usize a = side(w), b = side(h); if (a * b <= most) return {a * SQUARE, b * SQUARE}; }
    }
    /// The size, and three values per pixel: cubic interpolation between the four nearest, then around the mean of the images it learned from.
    std::pair<std::pair<usize, usize>, std::vector<float>> ready(std::span<const u8> file) const {
        const auto a = decodeImage(file); const auto [w, h] = size(a.wide, a.high, most_); struct Reach { std::array<usize, 4> at; std::array<float, 4> w; };
        const auto reaches = [](usize in, usize out) { std::vector<Reach> v(out); const double scale = static_cast<double>(in) / static_cast<double>(out); for (usize i = 0; i < out; ++i) { const auto c = static_cast<float>((static_cast<double>(i) + 0.5) * scale - 0.5); const auto from = static_cast<i64>(std::floor(c)); const float x = c - static_cast<float>(from), A = -0.75f; auto& r = v[i]; r.w = {((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A, ((A + 2) * x - (A + 3)) * x * x + 1, ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1, 0}; r.w[3] = 1 - r.w[0] - r.w[1] - r.w[2]; for (i64 k = 0; k < 4; ++k) r.at[static_cast<usize>(k)] = static_cast<usize>(std::clamp<i64>(from - 1 + k, 0, static_cast<i64>(in) - 1)); } return v; };
        const auto across = reaches(a.wide, w), down = reaches(a.high, h); std::vector<float> m(a.high * w * 3), o(w * h * 3); constexpr std::array<float, 3> MEAN{0.48145466f, 0.4578275f, 0.40821073f}, SPREAD{0.26862954f, 0.26130258f, 0.27577711f};
        parallelFor(a.high, [&](usize y) { const u8* s = &a.rgb[y * a.wide * 3]; for (usize x = 0; x < w; ++x) for (usize c = 0; c < 3; ++c) { float t = 0; for (usize k = 0; k < 4; ++k) t += across[x].w[k] * static_cast<float>(s[across[x].at[k] * 3 + c]); m[(y * w + x) * 3 + c] = t; } });
        parallelFor(h, [&](usize y) { for (usize x = 0; x < w; ++x) for (usize c = 0; c < 3; ++c) { float t = 0; for (usize k = 0; k < 4; ++k) t += down[y].w[k] * m[(down[y].at[k] * w + x) * 3 + c]; o[(y * w + x) * 3 + c] = (t / 255 - MEAN[c]) / SPREAD[c]; } }); return {{w, h}, std::move(o)};
    }
    /// Each patch as a vector, and the angles of its row and column. The four patches of a square follow one another.
    void enter(const std::vector<float>& image, usize cols, usize n) {
        constexpr usize T = W / HEADS / 2; const usize stride = cols * SQUARE * 3; parallelFor(n, [&](usize i) {
            const usize s = i / 4, r = s / cols * 2 + (i >> 1 & 1), c = s % cols * 2 + (i & 1); std::vector<float> v(W); for (usize k = 0; k < 3; ++k) for (usize y = 0; y < SIDE; ++y) for (usize x = 0; x < SIDE; ++x) { const float a = image[(r * SIDE + y) * stride + (c * SIDE + x) * 3 + k]; const float* w = &patch_[((k * SIDE + y) * SIDE + x) * W]; for (usize j = 0; j < W; ++j) v[j] += a * w[j]; }
            double e = 0; for (const float x : v) e += static_cast<double>(x) * x; const auto g = static_cast<float>(1 / std::sqrt(e / W + 1e-5)); for (usize j = 0; j < W; ++j) v[j] *= g * first_[j]; x_.write(i * W * 4, bytesOf(v));
            std::vector<float> t(2 * T); for (usize k = 0; k < T; ++k) { const bool row = k < T / 2; const float a = static_cast<float>(row ? r : c) / std::pow(10000.f, static_cast<float>(row ? 2 * k : 2 * (k - T / 2) + 1) / static_cast<float>(T)); t[k] = std::cos(a); t[T + k] = std::sin(a); } turn_.write(i * T * 8, bytesOf(t));
        });
    }
};

class MuseSight final : public Sight {
public:
    MuseSight(Gpu& gpu, const std::string& path, usize width, usize most) : Sight(gpu, path), most_(std::clamp<usize>(most ? most : SQUARES, 256, SQUARES)) {
        near_ = true; const auto n = [&](const char* k) { return g_.num(std::format("clip.vision.{}", k)); };
        ensure(sightOf(g_) == "muse-glimmer-1.5" && n("projection_dim") == width && width == OUT && n("embedding_length") == W && n("feed_forward_length") == UNITS && n("attention.head_count") == HEADS && n("patch_size") == SIDE && n("spatial_merge_size") == 2, "{}: the images of Muse Glimmer 1.5 expected (muse-glimmer-1.5, {} values)", path, OUT);
        const auto a = g_.all("v.patch_embd.weight"), b = g_.all("v.patch_embd.weight.1"); ensure(a.size() == PIXELS * W && b.size() == a.size(), "v.patch_embd"); patch_.resize(a.size()); for (usize r = 0; r < W; ++r) for (usize c = 0; c < PIXELS; ++c) patch_[c * W + r] = a[r * PIXELS + c] + b[r * PIXELS + c];
        places_ = g_.all("v.position_embd.weight"); first_ = g_.all("v.pre_ln.weight"); firstOff_ = g_.all("v.pre_ln.bias"); ensure(places_.size() == GRID * GRID * W && first_.size() == W && firstOff_.size() == W, "v.position_embd");
        for (usize i = 0; i < n("block_count"); ++i) {
            const auto k = [i](const char* s) { return std::format("v.blk.{}.{}", i, s); }; std::vector<float> off; for (const auto* s : {"attn_q.bias", "attn_k.bias", "attn_v.bias"}) { const auto v = g_.all(k(s)); ensure(v.size() == W, "{}", k(s)); off.insert(off.end(), v.begin(), v.end()); } const auto in = gpu.alloc(off.size() * 4, Kind::Vram); in.write(0, bytesOf(off));
            blocks_.push_back({vec(k("ln1.weight"), W), vec(k("ln1.bias"), W), vec(k("ln2.weight"), W), vec(k("ln2.bias"), W), matrix(k("attn_q.weight")), matrix(k("attn_k.weight")), matrix(k("attn_v.weight")), matrix(k("attn_out.weight")), matrix(k("ffn_up.weight")), matrix(k("ffn_down.weight")), in, vec(k("attn_out.bias"), W), vec(k("ffn_up.bias"), UNITS), vec(k("ffn_down.bias"), W)});
        }
        gain_ = vec("v.post_ln.weight", W); off_ = vec("v.post_ln.bias", W); one_ = matrix("mm.1.weight"); two_ = matrix("mm.2.weight"); const auto m = g_.all("mm.0.weight"); ensure(m.size() == MID * 4 * W, "mm.0");
        join_ = packed(Ty::F32, MID, 4 * W, [&](usize from, usize many) { std::vector<float> v(many * 4 * W); for (usize r = 0; r < many; ++r) for (usize q = 0; q < 4; ++q) for (usize c = 0; c < W; ++c) v[(r * 4 + q) * W + c] = m[(from + r) * 4 * W + c * 4 + q]; const auto y = bytesOf(v); return std::vector<u8>(y.begin(), y.end()); });
        const usize N = roundUp(most_ * 4, 16), few = std::min(N, PART); const auto v = [&](usize many, usize bytes) { return gpu.alloc(many * bytes, Kind::Vram); }; x_ = v(N, W * 4); low_ = v(N, W * 2); y_ = v(few, UNITS * 4); heads_ = v(N, 3 * W * 2); units_ = v(few, UNITS * 2); turn_ = v(N, W / HEADS * 4); out_ = gpu.alloc(roundUp(most_, 16) * OUT * 4, Kind::Host);
    }

    Reading reading(u32 mark) const override { return {mark, [most = most_](usize wide, usize high) { const auto [w, h] = museSize(wide, high, most); return std::pair{h / SQUARE, w / SQUARE}; }}; }
    std::vector<u8> pixels(std::span<const u8> file) const override { return ready(file).rgb; }
    void look(Picture& p) override {
        const usize R = p.rows * 2, C = p.cols * 2, n = R * C, N = roundUp(n, 16); const auto image = ready(p.file); ensure(n > 0 && p.rows * p.cols <= most_ && image.wide == C * SIDE && image.high == R * SIDE, "an image of {} by {} squares", p.rows, p.cols);
        std::vector<usize> order; std::vector<std::pair<usize, usize>> windows; constexpr usize G = GRID / 2; for (usize wy = 0; wy < p.rows; wy += G) for (usize wx = 0; wx < p.cols; wx += G) { const usize from = order.size(); for (usize r = wy; r < std::min(wy + G, p.rows); ++r) for (usize c = wx; c < std::min(wx + G, p.cols); ++c) order.push_back(r * p.cols + c); windows.emplace_back(from * 4, (order.size() - from) * 4); }
        enter(image, p.cols, order); const float E = 1e-5f; const auto parts = [&](auto&& f) { for (usize i = 0; i < n; i += PART) f(i, std::min(PART, n - i)); };
        for (usize l = 0; l < blocks_.size(); ++l) {
            const auto& b = blocks_[l]; Phases ph; const auto add = [&](Phase&& x) { ph.push_back(std::move(x)); };
            add({norm(W, x_, b.gain, &b.off, low_, n, E)}); parts([&](usize i, usize t) { const u64 x = low_.addr + i * W * 2; add({product(b.q, x, W, y_.addr, 3 * W, t), product(b.k, x, W, y_.addr + W * 4, 3 * W, t), product(b.v, x, W, y_.addr + 2 * W * 4, 3 * W, t)}); add({{pipe("sight_turn_muse", {1}, 64), P(y_.addr).p(b.inOff.addr).p(turn_.addr).p(heads_.addr).u(u(n)).u(u(N)).u(u(i)), u(i + t == n ? N - i : t), 3 * HEADS}}); });
            Phase look; for (const auto& [from, many] : l % 4 == 3 || l + 1 == blocks_.size() ? std::vector{std::pair{usize{0}, n}} : windows) look.push_back({pipe("sight_attention_muse", {}, 32), P(heads_.addr).p(low_.addr).u(u(many)).u(u(N)).u(u(from)), u(ceilDiv(many, 16)), HEADS}); add(std::move(look));
            parts([&](usize i, usize t) { add({product(b.out, low_.addr + i * W * 2, W, y_.addr, W, t)}); add({sum(W, y_.addr, &b.outOff, x_.addr + i * W * 4, t)}); }); add({norm(W, x_, b.gain2, &b.off2, low_, n, E)});
            parts([&](usize i, usize t) { add({product(b.up, low_.addr + i * W * 2, W, y_.addr, UNITS, t)}); add({bend(Bend::Exact, UNITS, UNITS, y_.addr, b.upOff.addr, units_.addr, t)}); add({product(b.down, units_.addr, UNITS, y_.addr, W, t)}); add({sum(W, y_.addr, &b.downOff, x_.addr + i * W * 4, t)}); }); gpu_.run(ph, false);
        }
        const usize t = n / 4; const Phases ph{{norm(W, x_, gain_, &off_, low_, n, E)}, {product(join_, low_.addr, 4 * W, y_.addr, MID, t)}, {bend(Bend::Plain, MID, MID, y_.addr, 0, units_.addr, t)}, {product(one_, units_.addr, MID, y_.addr, MID, t)}, {bend(Bend::Plain, MID, MID, y_.addr, 0, units_.addr, t)}, {product(two_, units_.addr, MID, out_.addr, OUT, t)}}; gpu_.run(ph, false);
        const auto o = out_.floats(t * OUT); p.seen.resize(t * OUT); for (usize i = 0; i < t; ++i) std::ranges::copy(o.subspan(i * OUT, OUT), p.seen.begin() + static_cast<std::ptrdiff_t>(order[i] * OUT));
    }

private:
    static constexpr usize W = 1536, UNITS = 8960, HEADS = 16, MID = 4096, OUT = 6656, SIDE = 14, SQUARE = 2 * SIDE, PIXELS = 3 * SIDE * SIDE, GRID = 32, PART = 4096;
    struct Block { Buf gain, off, gain2, off2; Matrix q, k, v, out, up, down; Buf inOff, outOff, upOff, downOff; };
    usize most_; std::vector<float> patch_, places_, first_, firstOff_; std::vector<Block> blocks_; Buf gain_, off_, x_, low_, y_, heads_, units_, turn_, out_; Matrix join_, one_, two_;

    Image ready(std::span<const u8> file) const { const auto a = decodeImage(file); const auto [w, h] = museSize(a.wide, a.high, most_); return resized(a, w, h, true); }
    void enter(const Image& image, usize cols, const std::vector<usize>& order) {
        constexpr usize T = W / HEADS / 2; const usize C = cols * 2, n = order.size() * 4, R = n / C, stride = image.wide * 3;
        const auto part = [](usize i, usize size) { const float x = (static_cast<float>(i) + 0.5f) * static_cast<float>(GRID) / static_cast<float>(size) - 0.5f, f = std::floor(x); const auto a = static_cast<i64>(f); return std::array{std::pair{a, 1 - (x - f)}, std::pair{a + 1, x - f}}; };
        parallelFor(n, [&](usize i) {
            const usize s = order[i / 4], r = s / cols * 2 + (i >> 1 & 1), c = s % cols * 2 + (i & 1); std::vector<float> v(W); for (usize k = 0; k < 3; ++k) for (usize y = 0; y < SIDE; ++y) for (usize x = 0; x < SIDE; ++x) { const float a = static_cast<float>(image.rgb[(r * SIDE + y) * stride + (c * SIDE + x) * 3 + k]) / 127.5f - 1; const float* w = &patch_[((k * SIDE + y) * SIDE + x) * W]; for (usize j = 0; j < W; ++j) v[j] += a * w[j]; }
            for (const auto& [y, a] : part(r, R)) for (const auto& [x, b] : part(c, C)) if (y >= 0 && x >= 0 && y < static_cast<i64>(GRID) && x < static_cast<i64>(GRID)) { const float* w = &places_[static_cast<usize>(y * static_cast<i64>(GRID) + x) * W]; for (usize j = 0; j < W; ++j) v[j] += a * b * w[j]; }
            double m = 0, e = 0; for (const float x : v) m += x; m /= W; for (const float x : v) e += (x - m) * (x - m); const double g = 1 / std::sqrt(e / W + 1e-5); for (usize j = 0; j < W; ++j) v[j] = static_cast<float>((v[j] - m) * g) * first_[j] + firstOff_[j]; x_.write(i * W * 4, bytesOf(v));
            std::vector<float> t(2 * T); for (usize k = 0; k < T; ++k) { const float a = static_cast<float>((k < T / 2 ? c : r) + 1) / std::pow(10000.f, static_cast<float>(k % (T / 2)) / (T / 2)); t[k] = std::cos(a); t[T + k] = std::sin(a); } turn_.write(i * T * 8, bytesOf(t));
        });
    }
};

/// The image part of a file, for a text model of `width` values. `most`: squares per image, 0 for what the model is made for.
inline std::unique_ptr<Sight> openSight(Gpu& gpu, const std::string& path, usize width, usize most) {
    const auto kind = sightOf(Gguf::open(path)); ensure(kind == "qwen3vl_merger" || kind == "pixtral" || kind == "muse-glimmer-1.5", "{}: a file that sees images for Qwen3.8 Flash Next, NemoChonk Nano or Muse Glimmer 1.5 expected", path); if (kind == "muse-glimmer-1.5") return std::make_unique<MuseSight>(gpu, path, width, most); if (kind == "pixtral") return std::make_unique<NanoSight>(gpu, path, width, most); return std::make_unique<QwenSight>(gpu, path, width, most);
}

/// What a text model needs to read images: their part of the model, and the album of those it was shown.
class Eyes {
    std::unique_ptr<Sight> sight_; std::vector<std::shared_ptr<Picture>> held_;
public:
    /// `mark`: the token of an image in the vocabulary.
    Eyes(Gpu& gpu, const std::string& path, usize width, usize most, u32 mark) : sight_(openSight(gpu, path, width, most)), album(sight_->reading(mark)) {}
    Album album;
    /// Looks at the images of these tokens that were not seen yet. `hold`: they stay until others are announced.
    void look(std::span<const u32> tokens, bool hold) {
        std::vector<std::shared_ptr<Picture>> v; for (const u32 k : tokens) if (isPicture(k) && (v.empty() || v.back()->id != (k - PICTURE) / SQUARES)) { auto p = album.find(k); if (p->seen.empty()) { sight_->look(*p); p->file = {}; } v.push_back(std::move(p)); } if (hold) held_ = std::move(v);
    }
    /// Writes what stands for a square in the place of the vector of a word.
    void put(u32 k, void* to) const { const auto p = album.find(k); const usize n = p->seen.size() / (p->rows * p->cols); std::memcpy(to, &p->seen.at(k % SQUARES * n), n * 4); }
    /// The token as the vocabulary knows it.
    u32 known(u32 k) const { return isPicture(k) ? album.mark : k; }
};

} // namespace halo
