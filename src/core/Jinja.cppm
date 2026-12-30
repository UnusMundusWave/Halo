// Author: UnusMundusWave
//
// Halo — jinja: interpreter of the part of Jinja that chat templates use; the template itself comes from the GGUF.
// Covered: text, {{ }}, {% if/elif/else, for (filter, loop), set (names, namespace fields), macro %}, comments, `-` trimming,
// or/and/not, comparisons, in, is, + - * // % ~, inline if, literals, attributes, indexes, slices, calls, the filters and methods below.
module;
#include <format>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
export module halo.jinja;
import halo.util;
import halo.json;

namespace halo::jinja {

struct Value; struct Macro;
using List = std::vector<Value>; using Dict = std::vector<std::pair<std::string, Value>>; using Args = std::pair<List, Dict>;
struct Undefined {}; struct None {};
struct Space { Dict fields; };                                   // namespace(): the one value that changes in place
using Native = std::function<Value(Args&)>;
struct Value {
    std::variant<Undefined, None, bool, i64, double, std::string, std::shared_ptr<const List>, std::shared_ptr<const Dict>, std::shared_ptr<Space>, std::shared_ptr<const Native>> v;
    template <typename T> const T* get() const { return std::get_if<T>(&v); }
    bool undefined() const { return v.index() == 0; }
    const std::string* str() const { return get<std::string>(); }
    const List* list() const { auto* p = get<std::shared_ptr<const List>>(); return p ? p->get() : nullptr; }
    const Dict* dict() const { auto* p = get<std::shared_ptr<const Dict>>(); if (p) return p->get(); auto* n = get<std::shared_ptr<Space>>(); return n ? &(*n)->fields : nullptr; }
};
Value list(List l) { return {std::make_shared<const List>(std::move(l))}; }
Value dict(Dict d) { return {std::make_shared<const Dict>(std::move(d))}; }
const Value* find(const Dict& d, std::string_view k) { for (const auto& [n, x] : d) if (n == k) return &x; return nullptr; }
void put(Dict& d, std::string k, Value x) { for (auto& [n, y] : d) if (n == k) { y = std::move(x); return; } d.emplace_back(std::move(k), std::move(x)); }

bool truthy(const Value& x) {
    if (auto* b = x.get<bool>()) return *b; if (auto* i = x.get<i64>()) return *i != 0; if (auto* d = x.get<double>()) return *d != 0; if (auto* s = x.str()) return !s->empty();
    if (auto* l = x.list()) return !l->empty(); if (x.get<std::shared_ptr<Space>>()) return true; if (auto* d = x.dict()) return !d->empty(); return x.v.index() > 1;
}
std::optional<double> num(const Value& x) { if (auto* i = x.get<i64>()) return static_cast<double>(*i); if (auto* d = x.get<double>()) return *d; if (auto* b = x.get<bool>()) return *b ? 1. : 0.; return {}; }
bool equal(const Value& a, const Value& b) {
    if (const auto x = num(a), y = num(b); x && y) return *x == *y; if (a.str() && b.str()) return *a.str() == *b.str(); if (a.list() && b.list()) return std::ranges::equal(*a.list(), *b.list(), equal);
    if (a.dict() && b.dict()) return a.dict()->size() == b.dict()->size() && std::ranges::all_of(*a.dict(), [&](const auto& e) { const auto* o = find(*b.dict(), e.first); return o && equal(e.second, *o); });
    return a.v.index() == b.v.index() && a.v.index() < 2;
}
Json toJson(const Value& x) {
    if (auto* b = x.get<bool>()) return *b; if (auto* i = x.get<i64>()) return *i; if (auto* d = x.get<double>()) return *d; if (auto* s = x.str()) return *s;
    if (auto* l = x.list()) { JsonArray a; for (const auto& y : *l) a.push_back(toJson(y)); return a; } if (auto* d = x.dict()) { JsonObject o; for (const auto& [k, y] : *d) o.emplace_back(k, toJson(y)); return o; } return nullptr;
}
Value fromJson(const Json& j) {
    return std::visit([](const auto& x) -> Value {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) return {None{}}; else if constexpr (std::is_same_v<T, u64>) return {static_cast<double>(x)};
        else if constexpr (std::is_same_v<T, JsonArray>) { List l; for (const auto& y : x) l.push_back(fromJson(y)); return list(std::move(l)); }
        else if constexpr (std::is_same_v<T, JsonObject>) { Dict d; for (const auto& [k, y] : x) d.emplace_back(k, fromJson(y)); return dict(std::move(d)); } else return {x};
    }, j.v);
}
std::string print(const Value& x) { if (x.undefined()) return ""; if (x.get<None>()) return "none"; if (auto* s = x.str()) return *s; return dump(toJson(x), true); }

struct Tok { enum K { End, Name, Str, Int, Real, Op } k; std::string s; };
struct Scope { std::map<std::string, Value, std::less<>> vars; Scope* up; const Value* find(std::string_view n) const { for (auto* s = this; s; s = s->up) if (const auto i = s->vars.find(n); i != s->vars.end()) return &i->second; return nullptr; } };
using Expr = std::function<Value(Scope&)>; using Stmt = std::function<void(Scope&, std::string&)>; using Block = std::vector<Stmt>;
void exec(const Block& b, Scope& s, std::string& o) { for (const auto& x : b) x(s, o); }

Value attribute(const Value& x, std::string_view k) { ensure(!x.undefined(), "template: field “{}” of a missing value", k); if (auto* d = x.dict()) if (auto* v = find(*d, k)) return *v; return {}; }
Value index(const Value& x, const Value& i) {
    if (auto* s = i.str()) return attribute(x, *s); const auto* n = i.get<i64>(); if (!n) return {}; ensure(!x.undefined(), "template: element of a missing value");
    if (auto* l = x.list()) { const i64 z = static_cast<i64>(l->size()), k = *n < 0 ? *n + z : *n; return k >= 0 && k < z ? (*l)[k] : Value{}; } return {};
}
std::string trim(std::string_view s, int side = 3) { constexpr auto ws = " \t\r\n\f\v"; if (side & 1) { const auto a = s.find_first_not_of(ws); s = a == s.npos ? "" : s.substr(a); } if (side & 2) { const auto b = s.find_last_not_of(ws); s = b == s.npos ? "" : s.substr(0, b + 1); } return std::string(s); }
const std::string& text(const Value& x, const char* what) { ensure(x.str() != nullptr, "template: {} needs a text", what); return *x.str(); }

Value method(const Value& x, const std::string& n, Args& a);
Value filter(const std::string& n, const Value& x, Args& a) {
    const auto arg = [&](usize i, std::string_view k) -> Value { if (i < a.first.size()) return a.first[i]; if (auto* v = find(a.second, k)) return *v; return {}; };
    if (n == "tojson") return {dump(toJson(x), true)};
    if (n == "default" || n == "d") { auto o = arg(0, "default_value"); if (o.undefined()) o = {std::string{}}; return x.undefined() || (truthy(arg(1, "boolean")) && !truthy(x)) ? o : x; }
    if (n == "trim") return {trim(print(x))}; if (n == "string") return {print(x)}; if (n == "safe") return x;
    if (n == "length" || n == "count") { if (auto* s = x.str()) return {static_cast<i64>(std::ranges::count_if(*s, [](char c) { return (c & 0xC0) != 0x80; }))}; if (auto* l = x.list()) return {static_cast<i64>(l->size())}; if (auto* d = x.dict()) return {static_cast<i64>(d->size())}; fail("gabarit : longueur"); }
    if (n == "list") { if (x.list()) return x; List l; if (auto* d = x.dict()) for (const auto& [k, _] : *d) l.push_back({k}); return list(std::move(l)); }
    if (n == "items") { List l; if (auto* d = x.dict()) for (const auto& [k, y] : *d) l.push_back(list({{k}, y})); return list(std::move(l)); }
    if (n == "first" || n == "last") { auto* l = x.list(); return !l || l->empty() ? Value{} : n == "first" ? l->front() : l->back(); }
    if (n == "join") { std::string o; const auto sep = print(arg(0, "d")); bool f = true; if (auto* l = x.list()) for (const auto& y : *l) { if (!f) o += sep; f = false; o += print(y); } return {o}; }
    if (n == "map") { List l; const auto at = arg(1, "attribute"); ensure(at.str() != nullptr, "template: map without an attribute"); if (auto* s = x.list()) for (const auto& y : *s) l.push_back(attribute(y, *at.str())); return list(std::move(l)); }
    if (n == "upper" || n == "lower") { auto s = print(x); for (auto& c : s) if (c >= (n == "upper" ? 'a' : 'A') && c <= (n == "upper" ? 'z' : 'Z')) c ^= 32; return {s}; }
    if (n == "replace") { const auto f = arg(0, "old"), t = arg(1, "new"); return method({print(x)}, n, a.first.size() == 2 ? a : *std::make_unique<Args>(List{f, t}, Dict{})); }
    if (n == "unique" || n == "sort") { const auto c = arg(n == "sort" ? 1 : 0, "case_sensitive"); ensure(x.list() && truthy(c), "template: {} only knows a list, and case_sensitive=true", n); List l = *x.list(); for (const auto& y : l) text(y, n.c_str()); if (n == "sort") { std::ranges::stable_sort(l, {}, [](const Value& y) { return *y.str(); }); return list(std::move(l)); } List o; for (const auto& y : l) if (std::ranges::none_of(o, [&](const auto& z) { return equal(y, z); })) o.push_back(y); return list(std::move(o)); }
    fail("template: unknown filter “{}”", n);
}
/// Methods of Python strings and dictionaries that templates call.
Value method(const Value& x, const std::string& n, Args& a) {
    if (auto* d = x.dict()) {
        if (auto* f = find(*d, n)) if (auto* g = f->get<std::shared_ptr<const Native>>()) return (**g)(a);
        if (n == "items") { Args none; return filter("items", x, none); } if (n == "get") { ensure(!a.first.empty(), "gabarit : get"); auto* v = find(*d, text(a.first[0], "get")); return v ? *v : a.first.size() > 1 ? a.first[1] : Value{None{}}; }
        if (n == "keys" || n == "values") { List l; for (const auto& [k, y] : *d) l.push_back(n == "keys" ? Value{k} : y); return list(std::move(l)); }
    }
    if (auto* s = x.str()) {
        const auto arg = [&](usize i) -> const std::string& { ensure(i < a.first.size(), "template: argument of {}", n); return text(a.first[i], n.c_str()); };
        if (n == "strip" || n == "lstrip" || n == "rstrip") { const int side = n == "strip" ? 3 : n == "lstrip" ? 1 : 2; if (a.first.empty()) return {trim(*s, side)}; std::string_view v = *s; const auto& c = arg(0); if (side & 1) { const auto b = v.find_first_not_of(c); v = b == v.npos ? "" : v.substr(b); } if (side & 2) { const auto e = v.find_last_not_of(c); v = e == v.npos ? "" : v.substr(0, e + 1); } return {std::string(v)}; }
        if (n == "startswith") return {s->starts_with(arg(0))}; if (n == "endswith") return {s->ends_with(arg(0))}; if (n == "upper" || n == "lower") { Args none; return filter(n, x, none); }
        if (n == "split") { List l; if (a.first.empty()) { usize i = 0; while ((i = s->find_first_not_of(" \t\r\n", i)) != s->npos) { const auto e = std::min(s->find_first_of(" \t\r\n", i), s->size()); l.push_back({s->substr(i, e - i)}); i = e; } } else { const auto& sep = arg(0); ensure(!sep.empty(), "gabarit : split"); usize i = 0; for (usize e; (e = s->find(sep, i)) != s->npos; i = e + sep.size()) l.push_back({s->substr(i, e - i)}); l.push_back({s->substr(i)}); } return list(std::move(l)); }
        if (n == "replace") { std::string o; const auto &f = arg(0), &t = arg(1); ensure(!f.empty(), "gabarit : replace"); usize i = 0; for (usize e; (e = s->find(f, i)) != s->npos; i = e + f.size()) { o.append(*s, i, e - i); o += t; } o.append(*s, i); return {o}; }
    }
    fail("template: unknown method “{}”", n);
}
Value arithmetic(const std::string& op, const Value& a, const Value& b) {
    if (op == "~") return {print(a) + print(b)};
    if (op == "+") { if (a.str() && b.str()) return {*a.str() + *b.str()}; if (a.list() && b.list()) { List l = *a.list(); l.insert(l.end(), b.list()->begin(), b.list()->end()); return list(std::move(l)); } }
    if (const auto *x = a.get<i64>(), *y = b.get<i64>(); x && y) { if (op == "+") return {*x + *y}; if (op == "-") return {*x - *y}; if (op == "*") return {*x * *y}; ensure(*y != 0, "template: division by zero"); const i64 r = ((*x % *y) + *y) % *y; if (op == "%") return {r}; if (op == "//") return {(*x - r) / *y}; return {static_cast<double>(*x) / static_cast<double>(*y)}; }
    const auto x = num(a), y = num(b); ensure(x && y && op != "//" && op != "%", "template: operation “{}” impossible between these values", op); return {op == "+" ? *x + *y : op == "-" ? *x - *y : op == "*" ? *x * *y : *x / *y};
}
bool contains(const Value& in, const Value& x) { if (auto* l = in.list()) return std::ranges::any_of(*l, [&](const auto& y) { return equal(x, y); }); if (auto* s = in.str()) return x.str() && s->contains(*x.str()); if (auto* d = in.dict()) return x.str() && find(*d, *x.str()); ensure(in.undefined(), "template: “in”"); return false; }

struct Parser {
    std::string_view s; usize i = 0; std::vector<Tok> t; usize p = 0; bool strip = false;

    [[noreturn]] void bad(std::string_view w) const { fail("gabarit : {} vers l'octet {}", w, i); }
    /// Reads the tokens up to the closing delimiter, which may carry a trimming dash.
    void lex(std::string_view close) {
        t.clear(); p = 0; int depth = 0;
        for (;;) {
            while (i < s.size() && std::string_view(" \t\r\n").contains(s[i])) ++i; if (i >= s.size()) bad("balise ouverte");
            if (depth == 0 && s.substr(i, 1 + close.size()) == "-" + std::string(close)) { strip = true; i += 1 + close.size(); break; } if (depth == 0 && s.substr(i, close.size()) == close) { strip = false; i += close.size(); break; }
            const char c = s[i]; const auto word = [](char x) { return x == '_' || (x >= 'a' && x <= 'z') || (x >= 'A' && x <= 'Z') || (x >= '0' && x <= '9'); };
            if (c == '\'' || c == '"') { std::string o; for (++i; i < s.size() && s[i] != c; ++i) if (s[i] == '\\' && i + 1 < s.size()) { const char e = s[++i]; o += e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e; } else o += s[i]; ++i; t.push_back({Tok::Str, o}); }
            else if (c >= '0' && c <= '9') { usize b = i; bool real = false; while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || (s[i] == '.' && i + 1 < s.size() && s[i + 1] >= '0' && s[i + 1] <= '9'))) real |= s[i++] == '.'; t.push_back({real ? Tok::Real : Tok::Int, std::string(s.substr(b, i - b))}); }
            else if (word(c)) { usize b = i; while (i < s.size() && word(s[i])) ++i; t.push_back({Tok::Name, std::string(s.substr(b, i - b))}); }
            else { const auto two = s.substr(i, 2); const usize n = two == "==" || two == "!=" || two == "<=" || two == ">=" || two == "//" ? 2 : 1; if (c == '{' || c == '[' || c == '(') ++depth; if (c == '}' || c == ']' || c == ')') --depth; if (!std::string_view("{}[]()<>=!+-*/%~|.,:").contains(c)) bad("unexpected character"); t.push_back({Tok::Op, std::string(s.substr(i, n))}); i += n; }
        }
        t.push_back({Tok::End, ""});
    }
    bool at(std::string_view w, usize k = 0) const { return p + k < t.size() && (t[p + k].k == Tok::Op || t[p + k].k == Tok::Name) && t[p + k].s == w; }
    bool eat(std::string_view w) { if (!at(w)) return false; ++p; return true; }
    void need(std::string_view w) { if (!eat(w)) bad(std::format("“{}” expected", w)); }
    std::string ident() { if (t[p].k != Tok::Name) bad("nom attendu"); return t[p++].s; }

    Expr expr() { auto a = disj(); if (!eat("if")) return a; auto c = disj(); Expr b = [](Scope&) { return Value{}; }; if (eat("else")) b = expr(); return [=](Scope& s) { return truthy(c(s)) ? a(s) : b(s); }; }
    Expr disj() { auto a = conj(); while (eat("or")) { auto b = conj(); a = [=](Scope& s) { auto x = a(s); return truthy(x) ? x : b(s); }; } return a; }
    Expr conj() { auto a = neg(); while (eat("and")) { auto b = neg(); a = [=](Scope& s) { auto x = a(s); return truthy(x) ? b(s) : x; }; } return a; }
    Expr neg() { if (eat("not")) { auto a = neg(); return [=](Scope& s) { return Value{!truthy(a(s))}; }; } return cmp(); }
    Expr cmp() {
        auto a = sum();
        for (;;) {
            if (eat("is")) { const bool no = eat("not"); const auto n = ident(); Expr as; if (n == "sameas") as = atom(); a = [=](Scope& s) { const auto x = a(s); bool r;
                    if (as) { const auto y = as(s); r = x.v.index() == y.v.index() && equal(x, y); } else
                    if (n == "defined") r = !x.undefined(); else if (n == "undefined") r = x.undefined(); else if (n == "none") r = x.get<None>() != nullptr; else if (n == "string") r = x.str() != nullptr; else if (n == "mapping") r = x.dict() != nullptr; else if (n == "iterable" || n == "sequence") r = x.list() || (n == "iterable" && (x.str() || x.dict()));
                    else if (n == "number") r = x.get<i64>() || x.get<double>(); else if (n == "boolean") r = x.get<bool>() != nullptr; else if (n == "true") r = x.get<bool>() && *x.get<bool>(); else if (n == "false") r = x.get<bool>() && !*x.get<bool>(); else fail("template: unknown test “{}”", n);
                    return Value{r != no}; }; continue; }
            if (at("in") || (at("not") && at("in", 1))) { const bool no = eat("not"); need("in"); auto b = sum(); a = [=](Scope& s) { const auto x = a(s); return Value{contains(b(s), x) != no}; }; continue; }
            std::string op; for (const auto* o : {"==", "!=", "<=", ">=", "<", ">"}) if (eat(o)) { op = o; break; } if (op.empty()) return a;
            auto b = sum(); a = [=](Scope& s) { const auto x = a(s), y = b(s); if (op == "==") return Value{equal(x, y)}; if (op == "!=") return Value{!equal(x, y)}; int c; if (x.str() && y.str()) c = x.str()->compare(*y.str()); else { const auto u = num(x), v = num(y); ensure(u && v, "gabarit : comparaison"); c = *u < *v ? -1 : *u > *v; } return Value{op == "<" ? c < 0 : op == ">" ? c > 0 : op == "<=" ? c <= 0 : c >= 0}; };
        }
    }
    Expr binary(Expr (Parser::*sub)(), std::initializer_list<const char*> ops) { auto a = (this->*sub)(); for (;;) { std::string op; for (const auto* o : ops) if (eat(o)) { op = o; break; } if (op.empty()) return a; auto b = (this->*sub)(); a = [=](Scope& s) { const auto x = a(s); return arithmetic(op, x, b(s)); }; } }
    Expr sum() { return binary(&Parser::product, {"+", "-", "~"}); }
    Expr product() { return binary(&Parser::unary, {"*", "//", "/", "%"}); }
    Expr unary() { if (eat("-")) { auto a = unary(); return [=](Scope& s) { return arithmetic("-", Value{i64{0}}, a(s)); }; } return postfix(); }
    using ArgList = std::vector<std::pair<std::string, Expr>>;
    ArgList args() { ArgList a; while (!eat(")")) { std::string k; if (t[p].k == Tok::Name && at("=", 1)) { k = ident(); need("="); } a.emplace_back(k, expr()); if (!at(")")) need(","); } return a; }
    static Args eval(const ArgList& a, Scope& s) { Args r; for (const auto& [k, e] : a) if (k.empty()) r.first.push_back(e(s)); else r.second.emplace_back(k, e(s)); return r; }
    Expr postfix() {
        auto a = atom();
        for (;;) {
            if (eat(".")) { const auto n = ident(); if (eat("(")) { auto g = args(); a = [=](Scope& s) { const auto x = a(s); auto r = eval(g, s); return method(x, n, r); }; } else a = [=](Scope& s) { return attribute(a(s), n); }; continue; }
            if (eat("[")) {
                Expr lo, hi; bool cut = false; if (!at(":")) lo = expr(); bool back = false; if (eat(":")) { cut = true; if (!at("]") && !at(":")) hi = expr(); if (eat(":")) { back = eat("-"); if (t[p].k != Tok::Int || t[p].s != "1" || (back && (lo || hi))) bad("step of a slice"); ++p; } } need("]");
                if (back) { a = [=](Scope& s) { const auto x = a(s); ensure(x.list() != nullptr, "template: slice"); return list(List(x.list()->rbegin(), x.list()->rend())); }; continue; }
                if (!cut) a = [=](Scope& s) { const auto x = a(s); return index(x, lo(s)); };
                else a = [=](Scope& s) { const auto x = a(s); const auto* w = x.str(); std::vector<usize> at; if (w) { for (usize k = 0; k < w->size(); ++k) if (((*w)[k] & 0xC0) != 0x80) at.push_back(k); at.push_back(w->size()); } else ensure(x.list() != nullptr, "gabarit : tranche"); const auto z = static_cast<i64>(w ? at.size() - 1 : x.list()->size()); const auto lim = [&](const Expr& e, i64 d) { if (!e) return d; const auto v = e(s); const auto* k = v.get<i64>(); ensure(k != nullptr, "gabarit : tranche"); return std::clamp<i64>(*k < 0 ? *k + z : *k, 0, z); }; const i64 b = lim(lo, 0), e = lim(hi, z); if (w) return b < e ? Value{w->substr(at[b], at[e] - at[b])} : Value{std::string{}}; return list(b < e ? List(x.list()->begin() + b, x.list()->begin() + e) : List{}); };
                continue;
            }
            if (eat("(")) { auto g = args(); a = [=](Scope& s) { const auto f = a(s); auto r = eval(g, s); auto* n = f.get<std::shared_ptr<const Native>>(); ensure(n != nullptr, "template: call of a value that is not a function"); return (**n)(r); }; continue; }
            if (eat("|")) { const auto n = ident(); ArgList g; if (eat("(")) g = args(); a = [=](Scope& s) { const auto x = a(s); auto r = eval(g, s); return filter(n, x, r); }; continue; }
            return a;
        }
    }
    Expr atom() {
        const auto k = t[p]; const auto constant = [](Value v) -> Expr { return [v = std::move(v)](Scope&) { return v; }; };
        if (k.k == Tok::Str) { ++p; std::string o = k.s; while (t[p].k == Tok::Str) o += t[p++].s; return constant({o}); }
        if (k.k == Tok::Int) { ++p; i64 v = 0; std::from_chars(k.s.data(), k.s.data() + k.s.size(), v); return constant({v}); } if (k.k == Tok::Real) { ++p; double v = 0; std::from_chars(k.s.data(), k.s.data() + k.s.size(), v); return constant({v}); }
        if (eat("(")) { auto a = expr(); if (!at(",")) { need(")"); return a; } std::vector<Expr> v{a}; while (eat(",")) if (!at(")")) v.push_back(expr()); need(")"); return [=](Scope& s) { List l; for (const auto& e : v) l.push_back(e(s)); return list(std::move(l)); }; }
        if (eat("[")) { std::vector<Expr> v; while (!eat("]")) { v.push_back(expr()); if (!at("]")) need(","); } return [=](Scope& s) { List l; for (const auto& e : v) l.push_back(e(s)); return list(std::move(l)); }; }
        if (eat("{")) { std::vector<std::pair<Expr, Expr>> v; while (!eat("}")) { auto n = expr(); need(":"); v.emplace_back(n, expr()); if (!at("}")) need(","); } return [=](Scope& s) { Dict d; for (const auto& [n, e] : v) { auto key = print(n(s)); put(d, std::move(key), e(s)); } return dict(std::move(d)); }; }
        const auto n = ident(); if (n == "true" || n == "True") return constant({true}); if (n == "false" || n == "False") return constant({false}); if (n == "none" || n == "None") return constant({None{}});
        return [=](Scope& s) { const auto* v = s.find(n); return v ? *v : Value{}; };
    }

    /// Statements up to one of the closing words; the word is left in the token list.
    Block block(std::initializer_list<std::string_view> until) {
        Block b;
        for (;;) {
            auto o = s.find('{', i); while (o != s.npos && (o + 1 >= s.size() || !std::string_view("{%#").contains(s[o + 1]))) o = s.find('{', o + 1);
            auto raw = s.substr(i, o == s.npos ? s.npos : o - i); const bool before = o != s.npos && o + 2 < s.size() && s[o + 2] == '-'; auto x = trim(raw, (strip ? 1 : 0) | (before ? 2 : 0)); strip = false;
            if (!x.empty()) b.push_back([x](Scope&, std::string& out) { out += x; });
            if (o == s.npos) { i = s.size(); if (until.size()) bad("unclosed block"); return b; }
            const char kind = s[o + 1]; i = o + (before ? 3 : 2);
            if (kind == '#') { const auto e = s.find("#}", i); if (e == s.npos) bad("commentaire ouvert"); strip = s[e - 1] == '-'; i = e + 2; continue; }
            if (kind == '{') { lex("}}"); auto e = expr(); end(); b.push_back([e](Scope& s, std::string& out) { out += print(e(s)); }); continue; }
            lex("%}"); for (const auto w : until) if (at(w)) return b;
            const auto w = ident();
            if (w == "if") b.push_back(branch());
            else if (w == "for") b.push_back(loop());
            else if (w == "macro") {
                const auto n = ident(); need("("); std::vector<std::pair<std::string, Expr>> ps; while (!eat(")")) { auto q = ident(); Expr d; if (eat("=")) d = expr(); ps.emplace_back(q, d); if (!at(")")) need(","); } end(); auto body = std::make_shared<Block>(block({"endmacro"})); ++p;
                b.push_back([=](Scope& s, std::string&) { Scope* outer = &s; s.vars[n] = {std::make_shared<const Native>([=](Args& a) { Scope in{{}, outer}; for (usize k = 0; k < ps.size(); ++k) { if (k < a.first.size()) in.vars[ps[k].first] = a.first[k]; else if (auto* v = find(a.second, ps[k].first)) in.vars[ps[k].first] = *v; else in.vars[ps[k].first] = ps[k].second ? ps[k].second(in) : Value{}; } std::string o; exec(*body, in, o); return Value{o}; })}; });
            } else if (w == "set") {
                const auto n = ident(); std::string field; if (eat(".")) field = ident(); need("="); auto e = expr(); end();
                if (field.empty()) b.push_back([=](Scope& s, std::string&) { s.vars[n] = e(s); });
                else b.push_back([=](Scope& s, std::string&) { auto v = e(s); const auto* x = s.find(n); const auto* ns = x ? x->get<std::shared_ptr<Space>>() : nullptr; ensure(ns != nullptr, "template: “{}” is not a namespace", n); put((*ns)->fields, field, std::move(v)); });
            } else if (w == "generation" || w == "endgeneration") end();
            else bad(std::format("unknown tag “{}”", w));
        }
    }
    void end() const { if (t[p].k != Tok::End) bad("end of tag expected"); }
    Stmt branch() {
        std::vector<std::pair<Expr, std::shared_ptr<Block>>> v; Block other; auto c = expr(); end();
        for (;;) { auto b = std::make_shared<Block>(block({"elif", "else", "endif"})); v.emplace_back(c, b); if (eat("elif")) { c = expr(); end(); continue; } if (eat("else")) { end(); other = block({"endif"}); } break; }
        ++p; return [v, other](Scope& s, std::string& o) { for (const auto& [c, b] : v) if (truthy(c(s))) return exec(*b, s, o); exec(other, s, o); };
    }
    Stmt loop() {
        std::vector<std::string> names{ident()}; while (eat(",")) names.push_back(ident()); need("in"); auto seq = disj(); Expr cond; if (eat("if")) cond = expr(); end(); auto body = std::make_shared<Block>(block({"else", "endfor"})); auto other = std::make_shared<Block>(); if (eat("else")) { end(); *other = block({"endfor"}); } ++p;
        return [=](Scope& s, std::string& o) {
            const auto x = seq(s); List all; if (auto* l = x.list()) all = *l; else if (auto* d = x.dict()) { for (const auto& [k, _] : *d) all.push_back({k}); } else ensure(x.undefined(), "template: loop over a value that is not a list");
            const auto bind = [&](Scope& in, const Value& y) { if (names.size() == 1) { in.vars[names[0]] = y; return; } auto* l = y.list(); ensure(l && l->size() == names.size(), "template: unpacking"); for (usize k = 0; k < names.size(); ++k) in.vars[names[k]] = (*l)[k]; };
            if (cond) std::erase_if(all, [&](const Value& y) { Scope in{{}, &s}; bind(in, y); return !truthy(cond(in)); });
            const auto z = static_cast<i64>(all.size());
            for (i64 k = 0; k < z; ++k) { Scope in{{}, &s}; bind(in, all[k]); in.vars["loop"] = dict({{"first", {k == 0}}, {"last", {k + 1 == z}}, {"index", {k + 1}}, {"index0", {k}}, {"revindex", {z - k}}, {"revindex0", {z - k - 1}}, {"length", {z}}, {"previtem", k > 0 ? all[k - 1] : Value{}}, {"nextitem", k + 1 < z ? all[k + 1] : Value{}}}); exec(*body, in, o); }
            if (z == 0) exec(*other, s, o);
        };
    }
};

} // namespace halo::jinja

export namespace halo {

/// A chat template, parsed once.
class Template {
public:
    explicit Template(std::string source) : source_(std::move(source)) { if (source_.ends_with('\n')) source_.pop_back(); if (source_.ends_with('\r')) source_.pop_back(); jinja::Parser p{source_}; body_ = p.block({}); }
    /// `vars`: an object whose members are the variables of the template. A member that is absent is undefined.
    std::string render(const Json& vars) const {
        using namespace jinja; Scope g{{}, nullptr}; for (const auto& [k, v] : *vars.object()) g.vars[k] = fromJson(v);
        g.vars["raise_exception"] = {std::make_shared<const Native>([](Args& a) -> Value { fail("gabarit : {}", a.first.empty() ? "" : print(a.first[0])); })};
        g.vars["namespace"] = {std::make_shared<const Native>([](Args& a) { return Value{std::make_shared<Space>(Space{a.second})}; })};
        std::string o; exec(body_, g, o); return o;
    }
private:
    std::string source_; jinja::Block body_;
};

} // namespace halo
