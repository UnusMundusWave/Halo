// Author: UnusMundusWave
//
// Halo — json: a small ordered JSON value: what the OpenAI interface and the chat template need, and nothing else.
module;
#include <format>
#include <charconv>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
export module halo.json;
import halo.util;

export namespace halo {

struct Json;
using JsonArray = std::vector<Json>;
using JsonObject = std::vector<std::pair<std::string, Json>>; // insertion order kept: the template prints objects as they came

struct Json {
    std::variant<std::nullptr_t, bool, i64, u64, double, std::string, JsonArray, JsonObject> v = nullptr;
    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool b) : v(b) {}
    Json(int i) : v(static_cast<i64>(i)) {}
    Json(i64 i) : v(i) {}
    Json(u64 i) : v(i) {}
    Json(double d) : v(d) {}
    Json(const char* s) : v(std::string(s)) {}
    Json(std::string s) : v(std::move(s)) {}
    Json(JsonArray a) : v(std::move(a)) {}
    Json(JsonObject o) : v(std::move(o)) {}
    Json(const Json&);
    Json(Json&&) noexcept;
    Json& operator=(const Json&);
    Json& operator=(Json&&) noexcept;
    ~Json();

    bool isNull() const { return v.index() == 0; }
    const bool* boolean() const { return std::get_if<bool>(&v); }
    const std::string* str() const { return std::get_if<std::string>(&v); }
    const JsonArray* array() const { return std::get_if<JsonArray>(&v); }
    const JsonObject* object() const { return std::get_if<JsonObject>(&v); }
    std::optional<double> number() const { if (auto* x = std::get_if<i64>(&v)) return static_cast<double>(*x); if (auto* x = std::get_if<u64>(&v)) return static_cast<double>(*x); if (auto* x = std::get_if<double>(&v)) return *x; return {}; }
    std::optional<u64> natural() const { if (auto* x = std::get_if<i64>(&v)) { if (*x >= 0) return static_cast<u64>(*x); return {}; } if (auto* x = std::get_if<u64>(&v)) return *x; return {}; }
    /// Member of an object; null when there is none.
    const Json& operator[](std::string_view k) const { static const Json none; if (auto* o = object()) for (const auto& [n, x] : *o) if (n == k) return x; return none; }
    void set(std::string k, Json x) { auto& o = std::get<JsonObject>(v); for (auto& [n, y] : o) if (n == k) { y = std::move(x); return; } o.emplace_back(std::move(k), std::move(x)); }
};
// compiled here once: clang 18 stops when another module has to generate them
Json::Json(const Json& o) : v(o.v) {}
Json::Json(Json&& o) noexcept : v(std::move(o.v)) {}
Json& Json::operator=(const Json& o) { v = o.v; return *this; }
Json& Json::operator=(Json&& o) noexcept { v = std::move(o.v); return *this; }
Json::~Json() {}

inline void quoteTo(std::string& o, std::string_view s) {
    static constexpr char hex[] = "0123456789abcdef"; o += '"';
    for (const char c : s) switch (c) {
        case '"': o += "\\\""; break; case '\\': o += "\\\\"; break; case '\b': o += "\\b"; break; case '\f': o += "\\f"; break; case '\n': o += "\\n"; break; case '\r': o += "\\r"; break; case '\t': o += "\\t"; break;
        default: if (static_cast<u8>(c) < 0x20) { o += "\\u00"; o += hex[c >> 4]; o += hex[c & 15]; } else o += c;
    }
    o += '"';
}
/// Shortest digits that read back to the same number, written as serde_json does (1.0, 2.5, 1e+21, 1e-7).
inline void numberTo(std::string& o, double d) {
    if (!std::isfinite(d)) { o += "null"; return; }
    if (d == 0) { o += std::signbit(d) ? "-0.0" : "0.0"; return; }
    char b[40]; const auto r = std::to_chars(b, b + sizeof b, d, std::chars_format::scientific); std::string_view s(b, r.ptr - b); if (s[0] == '-') { o += '-'; s.remove_prefix(1); }
    const auto e = s.find('e'); std::string digits(s.substr(0, 1)); if (e > 1) digits += s.substr(2, e - 2); int x = 0; const char* p = s.data() + e + 1; if (*p == '+') ++p; std::from_chars(p, s.data() + s.size(), x);
    const int n = static_cast<int>(digits.size()), point = x + 1; // the value is 0.digits × 10^point
    if (n <= point && point <= 16) { o += digits; o.append(point - n, '0'); o += ".0"; }
    else if (0 < point && point <= 16) { o += digits.substr(0, point); o += '.'; o += digits.substr(point); }
    else if (-5 < point && point <= 0) { o += "0."; o.append(-point, '0'); o += digits; }
    else { o += digits[0]; if (n > 1) { o += '.'; o += digits.substr(1); } o += 'e'; o += x < 0 ? '-' : '+'; o += std::to_string(std::abs(x)); }
}
/// `spaced`: separators as Python's json.dumps writes them (", " and ": "), as in training.
inline void dumpTo(std::string& o, const Json& j, bool spaced) {
    std::visit([&](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) o += "null";
        else if constexpr (std::is_same_v<T, bool>) o += x ? "true" : "false";
        else if constexpr (std::is_same_v<T, i64> || std::is_same_v<T, u64>) o += std::to_string(x);
        else if constexpr (std::is_same_v<T, double>) numberTo(o, x);
        else if constexpr (std::is_same_v<T, std::string>) quoteTo(o, x);
        else if constexpr (std::is_same_v<T, JsonArray>) { o += '['; bool first = true; for (const auto& y : x) { if (!first) o += spaced ? ", " : ","; first = false; dumpTo(o, y, spaced); } o += ']'; }
        else { o += '{'; bool first = true; for (const auto& [k, y] : x) { if (!first) o += spaced ? ", " : ","; first = false; quoteTo(o, k); o += spaced ? ": " : ":"; dumpTo(o, y, spaced); } o += '}'; }
    }, j.v);
}
inline std::string dump(const Json& j, bool spaced = false) { std::string o; dumpTo(o, j, spaced); return o; }

/// Strict parser (RFC 8259), at most 128 levels deep; the last of two equal keys wins, at the place of the first.
inline Json parseJson(std::string_view s) {
    struct P {
        std::string_view s; usize i = 0;
        [[noreturn]] void bad(const char* w) const { fail("JSON: {} at byte {}", w, i); }
        void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
        char peek() const { return i < s.size() ? s[i] : '\0'; }
        bool lit(std::string_view w) { if (s.substr(i, w.size()) != w) return false; i += w.size(); return true; }
        u32 hex4() { u32 v = 0; if (i + 4 > s.size()) bad("truncated escape"); const auto r = std::from_chars(s.data() + i, s.data() + i + 4, v, 16); if (r.ptr != s.data() + i + 4) bad("escape"); i += 4; return v; }
        std::string str() {
            std::string o; ++i;
            for (;;) {
                if (i >= s.size()) bad("unterminated string");
                const char c = s[i++];
                if (c == '"') break;
                if (static_cast<u8>(c) < 0x20) bad("control character");
                if (c != '\\') { o += c; continue; }
                switch (const char e = i < s.size() ? s[i++] : '\0') {
                    case '"': case '\\': case '/': o += e; break; case 'b': o += '\b'; break; case 'f': o += '\f'; break; case 'n': o += '\n'; break; case 'r': o += '\r'; break; case 't': o += '\t'; break;
                    case 'u': { u32 c1 = hex4(); if (c1 >= 0xDC00 && c1 < 0xE000) bad("lone surrogate"); if (c1 >= 0xD800 && c1 < 0xDC00) { if (!lit("\\u")) bad("lone surrogate"); const u32 c2 = hex4(); if (c2 < 0xDC00 || c2 >= 0xE000) bad("lone surrogate"); c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00); }
                        if (c1 < 0x80) o += static_cast<char>(c1); else if (c1 < 0x800) { o += static_cast<char>(0xC0 | c1 >> 6); o += static_cast<char>(0x80 | (c1 & 63)); } else if (c1 < 0x10000) { o += static_cast<char>(0xE0 | c1 >> 12); o += static_cast<char>(0x80 | (c1 >> 6 & 63)); o += static_cast<char>(0x80 | (c1 & 63)); } else { o += static_cast<char>(0xF0 | c1 >> 18); o += static_cast<char>(0x80 | (c1 >> 12 & 63)); o += static_cast<char>(0x80 | (c1 >> 6 & 63)); o += static_cast<char>(0x80 | (c1 & 63)); } break; }
                    default: bad("escape");
                }
            }
            bool ok, cut; for (usize k = 0; k < o.size();) { k += utf8Step(o, k, ok, cut); if (!ok) bad("UTF-8"); } return o;
        }
        Json num() {
            const usize b = i; if (peek() == '-') ++i; const usize d0 = i; while (peek() >= '0' && peek() <= '9') ++i; if (i == d0 || (s[d0] == '0' && i > d0 + 1)) bad("nombre"); bool real = false;
            if (peek() == '.') { real = true; ++i; const usize d = i; while (peek() >= '0' && peek() <= '9') ++i; if (i == d) bad("nombre"); }
            if (peek() == 'e' || peek() == 'E') { real = true; ++i; if (peek() == '+' || peek() == '-') ++i; const usize d = i; while (peek() >= '0' && peek() <= '9') ++i; if (i == d) bad("nombre"); }
            const char *f = s.data() + b, *l = s.data() + i;
            if (!real) { if (*f == '-') { i64 x; if (auto r = std::from_chars(f, l, x); r.ec == std::errc{} && r.ptr == l) { if (x == 0) return -0.0; return x; } } else { u64 x; if (auto r = std::from_chars(f, l, x); r.ec == std::errc{} && r.ptr == l) { if (x <= static_cast<u64>(INT64_MAX)) return static_cast<i64>(x); return x; } } }
            double x = 0; if (std::from_chars(f, l, x).ec != std::errc{}) bad("nombre hors limites"); return x;
        }
        Json value(int depth) {
            if (depth > 128) bad("imbrication"); ws(); const char c = peek();
            if (c == '{') { JsonObject o; ++i; ws(); if (peek() == '}') { ++i; return o; } Json r(std::move(o)); for (;;) { ws(); if (peek() != '"') bad("key expected"); auto k = str(); ws(); if (peek() != ':') bad("“:” expected"); ++i; r.set(std::move(k), value(depth + 1)); ws(); if (peek() == ',') { ++i; continue; } if (peek() == '}') { ++i; return r; } bad("“,” or “}” expected"); } }
            if (c == '[') { JsonArray a; ++i; ws(); if (peek() == ']') { ++i; return a; } for (;;) { a.push_back(value(depth + 1)); ws(); if (peek() == ',') { ++i; continue; } if (peek() == ']') { ++i; return a; } bad("“,” or “]” expected"); } }
            if (c == '"') return str(); if (lit("true")) return true; if (lit("false")) return false; if (lit("null")) return nullptr; if (c == '-' || (c >= '0' && c <= '9')) return num(); bad("valeur attendue");
        }
    } p{s};
    auto v = p.value(0); p.ws(); if (p.i != s.size()) p.bad("text after the value"); return v;
}

} // namespace halo
