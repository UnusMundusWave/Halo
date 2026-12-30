// Author: UnusMundusWave
//
// Halo — server: local interface in two shapes, OpenAI (/v1/chat/completions) and Anthropic (/v1/messages), both with streaming, reasoning and tool calls; also /health, /props and /v1/models.
// One thread per connection; the generations themselves run one at a time on the engine thread.
module;
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <format>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#ifdef _WIN32
using halo_socket = SOCKET;
inline constexpr halo_socket halo_no_socket = INVALID_SOCKET;
inline void halo_close_socket(halo_socket s) { closesocket(s); }
inline void halo_shutdown_socket(halo_socket s) { shutdown(s, SD_BOTH); }
inline int halo_socket_error() { return WSAGetLastError(); }
inline constexpr int halo_send_flags = 0;
#else
using halo_socket = int;
inline constexpr halo_socket halo_no_socket = -1;
inline void halo_close_socket(halo_socket s) { ::close(s); }
inline void halo_shutdown_socket(halo_socket s) { ::shutdown(s, SHUT_RDWR); }
inline int halo_socket_error() { return errno; }
inline constexpr int halo_send_flags = MSG_NOSIGNAL;
#endif
export module halo.server;
export import halo.ask;
export import halo.host;
import halo.util;
import halo.json;
import halo.tokenizer;
import halo.chat;
import halo.model;
import halo.picture;
import halo.session;

namespace halo {
u64 now() { return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()); }
}

export namespace halo {

inline Json valueOf(std::string_view v, const std::string* kind) { if (kind ? *kind != "string" : v.starts_with("{") || v.starts_with("[")) { try { return v == "True" ? Json(true) : v == "False" ? Json(false) : parseJson(v); } catch (const Error&) {} } return std::string(v); }
inline Json kindsOf(const Json& offered, std::string_view name) { if (const auto* t = offered.array()) for (const auto& x : *t) if (const auto* n = x["function"]["name"].str(); n && *n == name) return x["function"]["parameters"]["properties"]; return {}; }
inline std::optional<std::pair<std::string, std::string>> atemCall(std::string_view s, const Json& offered) {
    const auto plain = [](std::string x) { for (const auto& [a, b] : {std::pair{"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&#39;", "'"}, {"&amp;", "&"}}) for (usize i = 0; (i = x.find(a, i)) != x.npos; ++i) x.replace(i, std::string_view(a).size(), b); return x; };
    const auto open = [&](std::string_view tag) -> std::optional<std::string> { const auto a = s.find(tag); if (a == s.npos) return {}; const auto from = a + tag.size(), b = s.find("\">", from); if (b == s.npos) return {}; auto n = plain(std::string(s.substr(from, b - from))); s.remove_prefix(b + 2); return n; };
    const auto name = open("<atem:invoke name=\""); if (!name || name->empty()) return {}; const Json kinds = kindsOf(offered, *name); Json o = JsonObject{};
    while (const auto key = open("<atem:parameter name=\"")) {
        constexpr std::string_view END = "</atem:parameter>"; usize e = s.find(END);
        for (; e != s.npos; e = s.find(END, e + 1)) { const auto next = s.find_first_not_of(" \t\r\n", e + END.size()); if (next == s.npos || s.substr(next).starts_with("<atem:parameter ") || s.substr(next).starts_with("</atem:invoke>")) break; }
        if (e == s.npos) e = std::min(s.find("</atem:invoke>"), s.size()); o.set(*key, valueOf(s.substr(0, e), kinds[*key]["type"].str())); s.remove_prefix(e);
    }
    return std::pair{*name, dump(o)};
}

/// A call written <function=name>, then <parameter=key> blocks: its name, and its arguments as JSON. The types of the tools `offered` say how to read a value.
inline std::optional<std::pair<std::string, std::string>> taggedCall(std::string_view s, const Json& offered) {
    const auto trim = [](std::string_view x) { const auto a = x.find_first_not_of(" \t\r\n"); return a == x.npos ? std::string() : std::string(x.substr(a, x.find_last_not_of(" \t\r\n") - a + 1)); };
    const auto open = [&](std::string_view tag) -> std::optional<std::string> { const auto a = s.find(tag); if (a == s.npos) return {}; const auto b = s.find('>', a); if (b == s.npos) return {}; auto n = trim(s.substr(a + tag.size(), b - a - tag.size())); s.remove_prefix(b + 1); return n; };
    const auto name = open("<function="); if (!name || name->empty()) return {}; const Json kinds = kindsOf(offered, *name); Json o = JsonObject{};
    while (const auto key = open("<parameter=")) {
        constexpr std::string_view END = "</parameter>"; usize e = s.find(END), next = 0; // a value may hold these very words: its end is followed by another parameter or by the end of the call
        for (; e != s.npos; e = s.find(END, e + 1)) { next = s.find_first_not_of(" \t\r\n", e + END.size()); if (next == s.npos || s.substr(next).starts_with("<parameter=") || s.substr(next).starts_with("</function>")) break; }
        if (e == s.npos) e = std::min(s.find("</function>"), s.size()); auto v = s.substr(0, e); s.remove_prefix(e); if (v.starts_with("\n")) v.remove_prefix(1); if (v.ends_with("\n")) v.remove_suffix(1);
        o.set(*key, valueOf(v, kinds[*key]["type"].str()));
    }
    return std::pair{*name, dump(o)};
}

/// Splits the tokens into reasoning, answer and tool calls, without ever cutting a UTF-8 character. `tools`: the request has some; otherwise a call the model makes up is only text.
class Split {
public:
    std::string text, reason; std::vector<std::pair<std::string, std::string>> calls; bool tools = true; Json offered; ///< offered: the tools of the request
    struct Piece { bool reasoning; std::string text; };
    std::optional<Piece> push(const auto& t, u32 i) {
        const auto& g = t.signs; if (heads_.push(i, t.piece(i), t.control[i], g)) {
            if (i == g.end) return close(true); if (i != g.header) return {}; think_ = heads_.inner(); if (tools && heads_.tool()) { tool_ = 4; return {}; } if (think_ || text.empty()) return {}; text += "\n\n"; return Piece{false, "\n\n"};
        }
        if (i == g.think || i == g.thinkEnd) { think_ = i == g.think; fresh_ = !think_; return {}; } if (i == g.call) { if (tools && g.callEnd != Signs::NONE) { auto p = close(false); tool_ = 3; return p; } if (tools) { tool_ = 1; calls.emplace_back(); } return {}; } if (i == g.callEnd) return close(true); if (i == g.arguments && tool_ == 1) { tool_ = 2; return {}; }
        if (t.control[i]) return {}; buf_ += t.piece(i); usize n = 0; bool ok, cut; while (n < buf_.size()) { const usize k = utf8Step(buf_, n, ok, cut); if (!ok) { n = cut ? n : buf_.size(); break; } n += k; } if (n == 0) return {};
        auto s = utf8Lossy(std::string_view(buf_).substr(0, n)); buf_.erase(0, n); if (tool_ >= 3) { raw_ += s; return {}; } if (tool_ > 0) { auto& c = calls.back(); (tool_ == 1 ? c.first : c.second) += s; return {}; } if (fresh_) { s.erase(0, s.find_first_not_of("\r\n")); if (s.empty()) return {}; fresh_ = false; }
        (think_ ? reason : text) += s; return Piece{think_, std::move(s)};
    }
    /// Nothing more will come: a call whose last mark is missing still counts if it was whole.
    std::optional<Piece> finish() { return close(false); }
    void begin(Tail t) { think_ = t == Tail::Open; heads_ = Heads(t); }
    std::string name(usize i) const { auto n = calls[i].first; n.erase(0, n.find_first_not_of(" \t\r\n")); n.erase(n.find_last_not_of(" \t\r\n") + 1); return n; }
    Json made() const { JsonArray a; for (usize i = 0; i < calls.size(); ++i) { a.push_back(JsonObject{{"index", static_cast<u64>(i)}, {"id", std::format("call_{}_{:x}", i, now())}, {"type", "function"}, {"function", JsonObject{{"name", name(i)}, {"arguments", calls[i].second}}}}); } return a; }
private:
    bool think_ = false, fresh_ = false; int tool_ = 0; std::string buf_, raw_; Heads heads_;
    /// End of a call between two marks. What is not a call is given back as text.
    std::optional<Piece> close(bool marked) {
        if (tool_ == 4) { tool_ = 0; const auto s = std::exchange(raw_, {}); if (auto c = marked || s.contains("</atem:invoke>") ? atemCall(s, offered) : std::nullopt) { calls.push_back(std::move(*c)); return {}; } if (!marked) return {}; text += s; return Piece{false, s}; }
        if (tool_ != 3) return {}; tool_ = 0; fresh_ = true; const auto s = std::exchange(raw_, {}); if (!marked && !s.contains("</function>")) return {};
        if (auto c = taggedCall(s, offered)) { calls.push_back(std::move(*c)); return {}; } text += s; return Piece{false, s};
    }
};

/// Tokens on their way from the engine thread to whoever waits for them. The engine never waits.
class Mailbox {
public:
    void token(u32 t) { { const std::scoped_lock l(m_); q_.push_back(t); } c_.notify_one(); }
    void finish(const Stats& s, std::string e) { { const std::scoped_lock l(m_); stats_ = s; error_ = std::move(e); } c_.notify_one(); }
    /// Next token; none once the generation is over. `idle` is called now and then while there is nothing.
    template <typename F> std::optional<u32> next(F&& idle) { std::unique_lock l(m_); while (!c_.wait_for(l, std::chrono::milliseconds(250), [&] { return !q_.empty() || stats_; })) { l.unlock(); idle(); l.lock(); } if (q_.empty()) return {}; const u32 t = q_.front(); q_.pop_front(); return t; }
    std::pair<Stats, std::string> result() { const std::scoped_lock l(m_); return {stats_.value_or(Stats{}), error_}; }
private:
    std::mutex m_; std::condition_variable c_; std::deque<u32> q_; std::optional<Stats> stats_; std::string error_;
};

/// What the server is doing and has done, for whoever drives it.
class Meter {
public:
    /// An answer on its way.
    struct Going { usize prompt = 0; std::atomic<usize> written = 0; std::chrono::steady_clock::time_point since; };
    void starts(std::shared_ptr<Going> g) { g->since = Clock::now(); const std::scoped_lock l(m_); going_.push_back(std::move(g)); }
    void ends(const std::shared_ptr<Going>& g, const Stats& s, bool ok) { const std::scoped_lock l(m_); std::erase(going_, g); ++requests_; if (!ok) { ++failures_; return; } last_ = s; read_ += s.prompt - s.reused; reused_ += s.reused; wrote_ += s.gen; }
    Json now() const {
        const std::scoped_lock l(m_); const auto n = [](usize v) { return static_cast<u64>(v); }; const auto rate = [](usize v, double t) { return t > 0 ? static_cast<double>(v) / t : 0.; }; Json last; JsonArray runs;
        for (const auto& g : going_) runs.push_back(JsonObject{{"prompt_tokens", n(g->prompt)}, {"generated_tokens", n(g->written)}, {"seconds", std::chrono::duration<double>(Clock::now() - g->since).count()}});
        if (last_) last = JsonObject{{"prompt_tokens", n(last_->prompt)}, {"cached_tokens", n(last_->reused)}, {"generated_tokens", n(last_->gen)}, {"prompt_seconds", last_->promptS}, {"generated_seconds", last_->genS}, {"prompt_per_second", rate(last_->prompt - last_->reused, last_->promptS)}, {"generated_per_second", rate(last_->gen, last_->genS)}};
        auto first = runs.empty() ? Json() : runs.front(); return JsonObject{{"request", std::move(first)}, {"requests", std::move(runs)}, {"last", std::move(last)}, {"total", JsonObject{{"requests", n(requests_)}, {"failures", n(failures_)}, {"prompt_tokens", n(read_)}, {"cached_tokens", n(reused_)}, {"generated_tokens", n(wrote_)}}}};
    }
private:
    using Clock = std::chrono::steady_clock;
    mutable std::mutex m_; std::vector<std::shared_ptr<Going>> going_; usize requests_ = 0, failures_ = 0, read_ = 0, reused_ = 0, wrote_ = 0; std::optional<Stats> last_;
};

/// The path of an address, without what follows the question mark.
inline std::string_view route(std::string_view address) { return address.substr(0, address.find('?')); }

class Server {
public:
    /// Listens on 127.0.0.1 only. Throws if the port is taken.
    Server(Host& h, const Tokenizer& t, const Chat& c, u16 port, Defaults d = {}) : host_(h), tok_(t), chat_(c), defaults_(std::move(d)) {
#ifdef _WIN32
        WSADATA w; ensure(WSAStartup(MAKEWORD(2, 2), &w) == 0, "WSAStartup");
        listen_ = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP); ensure(listen_ != halo_no_socket, "socket"); const BOOL only = TRUE; setsockopt(listen_, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&only), sizeof only);
#else
        listen_ = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP); ensure(listen_ != halo_no_socket, "socket"); const int only = 1; setsockopt(listen_, SOL_SOCKET, SO_REUSEADDR, &only, sizeof only);
#endif
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); if (bind(listen_, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0 || listen(listen_, 64) != 0) { const int e = halo_socket_error(); halo_close_socket(listen_); fail("port {}: error {}", port, e); }
#ifdef _WIN32
        int n = sizeof a;
#else
        socklen_t n = sizeof a;
#endif
        getsockname(listen_, reinterpret_cast<sockaddr*>(&a), &n); port_ = ntohs(a.sin_port); accept_ = std::jthread([this](std::stop_token s) { accept(s); });
    }
    ~Server() { accept_.request_stop();
#ifndef _WIN32
        halo_shutdown_socket(listen_);   // wakes accept() on POSIX; closing the descriptor alone does not
#endif
        halo_close_socket(listen_); accept_ = {}; { const std::scoped_lock l(m_); for (auto& c : live_) { *c.cancel = true; if (c.s != halo_no_socket) halo_shutdown_socket(c.s); } } live_.clear();
#ifdef _WIN32
        WSACleanup();
#endif
    }
    Server(const Server&) = delete; Server& operator=(const Server&) = delete;
    u16 port() const { return port_; }
    void wait() { accept_.join(); }

private:
    struct Live { halo_socket s; std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false); std::atomic<bool> over = false; std::jthread t; };
    struct Request { std::string method, path, body; std::vector<std::pair<std::string, std::string>> headers; bool keep = true; const std::string* header(std::string_view n) const { for (const auto& [k, v] : headers) if (std::ranges::equal(k, n, {}, [](char c) { return std::tolower(static_cast<u8>(c)); }, [](char c) { return std::tolower(static_cast<u8>(c)); })) return &v; return nullptr; } };
    Host& host_; const Tokenizer& tok_; const Chat& chat_; const Defaults defaults_; const std::shared_ptr<Meter> meter_ = std::make_shared<Meter>(); halo_socket listen_ = halo_no_socket; u16 port_ = 0; std::mutex m_; std::list<Live> live_; std::jthread accept_;
    static constexpr usize BODY = 64ull << 20;

    void accept(std::stop_token stop) {
        while (!stop.stop_requested()) {
            const halo_socket s = ::accept(listen_, nullptr, nullptr); if (s == halo_no_socket) { if (stop.stop_requested()) return; std::this_thread::sleep_for(std::chrono::milliseconds(20)); continue; }
#ifdef _WIN32
            const BOOL on = TRUE; setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof on);
#else
            const int on = 1; setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
#endif
            const std::scoped_lock l(m_); std::erase_if(live_, [](const Live& c) { return c.over.load(); }); auto& c = live_.emplace_back(s); c.t = std::jthread([this, &c] { try { talk(c); } catch (const std::exception& e) { std::println(stderr, "connexion : {}", e.what()); } { const std::scoped_lock g(m_); halo_close_socket(c.s); c.s = halo_no_socket; } c.over = true; });
        }
    }
    static bool send(halo_socket s, std::string_view b) { while (!b.empty()) { const int n = ::send(s, b.data(), static_cast<int>(std::min<usize>(b.size(), 1 << 20)), halo_send_flags); if (n <= 0) return false; b.remove_prefix(static_cast<usize>(n)); } return true; }
    /// The client has closed its side of the connection.
    static bool gone(halo_socket s) {
        char b;
#ifdef _WIN32
        fd_set r; FD_ZERO(&r); FD_SET(s, &r); const timeval t{}; return select(0, &r, nullptr, nullptr, &t) > 0 && recv(s, &b, 1, MSG_PEEK) <= 0;
#else
        const auto n = recv(s, &b, 1, MSG_PEEK | MSG_DONTWAIT); return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
#endif
    }
    /// False: the connection is over, or what came is not a request.
    static bool read(halo_socket s, std::string& in, Request& r) {
        const auto more = [&] { char b[16384]; const int n = recv(s, b, sizeof b, 0); if (n <= 0) return false; in.append(b, static_cast<usize>(n)); return true; }; usize e; while ((e = in.find("\r\n\r\n")) == in.npos) if (in.size() > 65536 || !more()) return false;
        std::string_view h = std::string_view(in).substr(0, e); const auto line = [&] { const auto n = h.find("\r\n"); const auto l = h.substr(0, n); h = n == h.npos ? "" : h.substr(n + 2); return l; }; const auto first = line(); const auto a = first.find(' '), b = first.rfind(' '); if (a == first.npos || b <= a) return false;
        r.method = first.substr(0, a); r.path = route(first.substr(a + 1, b - a - 1)); r.keep = first.substr(b + 1) == "HTTP/1.1"; while (!h.empty()) { const auto l = line(); const auto c = l.find(':'); if (c == l.npos) return false; auto v = l.substr(c + 1); while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1); while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.remove_suffix(1); r.headers.emplace_back(l.substr(0, c), v); }
        in.erase(0, e + 4); if (const auto* c = r.header("Connection")) { if (*c == "close") r.keep = false; } if (const auto* x = r.header("Expect"); x && x->starts_with("100")) send(s, "HTTP/1.1 100 Continue\r\n\r\n");
        if (const auto* c = r.header("Transfer-Encoding"); c && c->contains("chunked")) for (;;) { usize n; while ((n = in.find("\r\n")) == in.npos) if (!more()) return false; usize k = 0; if (std::from_chars(in.data(), in.data() + n, k, 16).ec != std::errc{} || k > BODY || r.body.size() + k > BODY) return false; in.erase(0, n + 2); while (in.size() < k + 2) if (!more()) return false; r.body.append(in, 0, k); in.erase(0, k + 2); if (k == 0) return true; }
        if (const auto* c = r.header("Content-Length")) { usize k = 0; if (std::from_chars(c->data(), c->data() + c->size(), k).ec != std::errc{} || k > BODY) return false; while (in.size() < k) if (!more()) return false; r.body = in.substr(0, k); in.erase(0, k); } return true;
    }
    static bool reply(halo_socket s, int code, const Json& j) { const auto b = dump(j); const char* n = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 403 ? "Forbidden" : code == 404 ? "Not Found" : code == 503 ? "Service Unavailable" : "Internal Server Error"; return send(s, std::format("HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", code, n, b.size(), b)); }
    static Json problem(const std::string& m) { return JsonObject{{"error", JsonObject{{"message", m}}}}; }
    /// A web page must not be able to drive the engine.
    static bool allowed(const Request& r) { const auto* o = r.header("Origin"); if (!o) return true; for (const std::string_view p : {"http://localhost", "http://127.0.0.1"}) if (o->starts_with(p) && (o->size() == p.size() || (*o)[p.size()] == ':')) return true; return false; }

    void talk(Live& c) {
        std::string in; for (Request r; read(c.s, in, r) && !*c.cancel; r = {}) {
            bool ok = true; if (!allowed(r)) ok = reply(c.s, 403, problem("origin refused"));
            else if (r.path == "/health") { const bool there = host_.engine() != nullptr; const auto w = host_.failure(); ok = reply(c.s, there ? 200 : 503, JsonObject{{"status", there ? "ok" : w.empty() ? "loading" : "error"}}); }
            else if (r.path == "/v1/models") { const auto* e = host_.engine(); ok = reply(c.s, 200, JsonObject{{"object", "list"}, {"data", JsonArray{JsonObject{{"id", defaults_.id}, {"object", "model"}, {"owned_by", "halo-mistral"}, {"context_length", static_cast<u64>(e ? e->context() : 0)}}}}}); }
            else if (r.path == "/props") ok = reply(c.s, 200, props());
            else if (r.path == "/v1/chat/completions") ok = complete(c, r);
            else if (r.path == "/v1/messages") ok = message(c, r);
            else if (r.path == "/v1/messages/count_tokens") ok = counted(c, r); else ok = reply(c.s, 404, problem("unknown path"));
            if (!ok || !r.keep) return;
        }
    }
    Json props() {
        const auto* e = host_.engine(); const auto w = host_.failure(); const usize n = host_.waiting(); auto j = meter_->now(); const auto& s = defaults_.sampling; const auto f = [](float v) { return std::round(static_cast<double>(v) * 1e6) / 1e6; };
        j.set("state", !w.empty() ? "error" : !e ? "loading" : n > 0 ? "busy" : "idle"); const usize seats = e ? e->seats() : 1; j.set("waiting", static_cast<u64>(n - std::min(n, seats))); j.set("seats", static_cast<u64>(seats)); j.set("model", defaults_.model); j.set("images", e && host_.engine()->album() != nullptr); j.set("context", static_cast<u64>(e ? e->context() : 0));
        j.set("defaults", JsonObject{{"temperature", f(s.temp)}, {"top_p", f(s.topP)}, {"top_k", static_cast<u64>(s.topK)}, {"min_p", f(s.minP)}, {"seed", defaults_.seed ? Json(*defaults_.seed) : Json()}, {"think", defaults_.think}}); return j;
    }

    /// A generation between its request and its last word. The two shapes only differ in how they tell it.
    struct Run { Ask ask; Job job; std::shared_ptr<Mailbox> box = std::make_shared<Mailbox>(); std::shared_ptr<Meter::Going> going = std::make_shared<Meter::Going>(); Split split; Stops stops; std::string text; usize asked = 0, told = 0; Stats stats; std::string error; bool stopped() const { return stops.hit().has_value(); } };
    static Json refusal(const char* kind, const std::string& m) { return JsonObject{{"type", "error"}, {"error", JsonObject{{"type", kind}, {"message", m}}}}; }

    /// The tokens of a request, images included.
    std::vector<u32> tokensOf(const Ask& a, Album* album) const {
        if (a.pictures.empty()) return tok_.encode(chat_.render(a.chat), true); return withPictures(tok_.encode(chat_.render(without(a.chat, tok_.text({&album->mark, 1}))), true), album->mark, a.pictures);
    }
    /// Reads the request. Returns why it cannot be served, with the code to answer; nothing if all is well.
    std::optional<std::pair<int, std::string>> prepare(Live& c, const Request& r, Run& run, Ask (*read)(const Json&, const Defaults&, Album*)) {
        auto* e = host_.engine(); if (!e) { const auto w = host_.failure(); return std::pair{w.empty() ? 503 : 500, w.empty() ? std::string("the model is loading") : w}; }
        auto& a = run.ask; auto& j = run.job; try { a = read(parseJson(r.body), defaults_, e->album()); j.prompt = tokensOf(a, e->album()); j.pictures = a.pictures; } catch (const Error& x) { return std::pair{400, std::string(x.what())}; }
        const auto tail = tailOf(j.prompt, tok_.signs); j.thought = a.thought(tok_.signs, tail); run.split.begin(j.thought.lead.empty() ? tail : Tail::None); run.asked = j.prompt.size(); const usize most = e->context() - std::min(e->context(), j.thought.lead.size() + 6); if (run.asked > most) return std::pair{400, std::format("prompt is too long: {} tokens > {} maximum", run.asked, most)};
        j.sampling = a.sampling; j.sampling.seed = a.seed.value_or(now()); j.max = a.max.value_or(1 << 20); j.eos = tok_.eos; j.cancelled = c.cancel; run.stops = Stops(a.stops); const auto* tools = a.chat["tools"].array(); run.split.tools = tools && !tools->empty(); run.split.offered = a.chat["tools"];
        if (const auto* said = a.chat["messages"].array(); e->seats() > 1 && tok_.signs.turn != Signs::NONE && said && !said->empty()) if (const auto* who = said->front()["role"].str(); run.split.tools || (who && *who == "system")) { const auto i = std::ranges::find(j.prompt.begin() + 1, j.prompt.end(), tok_.signs.turn); if (const auto k = static_cast<usize>(i - j.prompt.begin()); i != j.prompt.end() && k >= 256) j.start = k; } // what other agents may have in common with this one: instructions and tools
        run.going->prompt = run.asked; j.started = [m = meter_, g = run.going] { m->starts(g); }; j.done = [m = meter_, g = run.going, box = run.box](const Stats& s, const std::string& w) { m->ends(g, s, w.empty()); box->finish(s, w); };
        return {};
    }
    /// Runs it to its end; `piece` receives the text as it comes, reasoning or answer. Once the client is gone, stops the engine.
    template <typename F> void follow(Live& c, Run& run, F&& piece) {
        auto looked = std::chrono::steady_clock::now(); const auto there = [&] { if (const auto t = std::chrono::steady_clock::now(); t - looked >= std::chrono::milliseconds(250)) { looked = t; if (gone(c.s)) *c.cancel = true; } };
        const auto enough = std::make_shared<std::atomic<bool>>(false); run.job.token = [g = run.going, box = run.box, enough](u32 t) { ++g->written; box->token(t); return !*enough; }; host_.submit(std::move(run.job));
        const auto answer = [&](std::string s) { if (s.empty()) return; run.text += s; piece(false, std::move(s)); };
        while (const auto t = run.box->next(there)) {
            there(); if (run.stopped()) continue; ++run.told; auto p = run.split.push(tok_, *t); if (!p) continue; if (p->reasoning) { answer(run.stops.rest()); piece(true, std::move(p->text)); continue; }
            answer(run.stops.push(std::move(p->text))); if (run.stopped()) *enough = true;
        }
        if (auto p = run.split.finish(); p && !run.stopped()) answer(run.stops.push(std::move(p->text))); answer(run.stops.rest()); std::tie(run.stats, run.error) = run.box->result(); if (!run.stopped()) run.told = run.stats.gen; const auto& st = run.stats;
        if (run.error.empty()) std::println(stderr, "prompt {} (reused {}) in {:.2f} s; {} tokens at {:.1f} t/s; drafts accepted {}/{}", st.prompt, st.reused, st.promptS, st.gen, static_cast<double>(st.gen) / std::max(st.genS, 1e-9), st.accepted, st.drafted); else std::println(stderr, "error: {}", run.error);
    }
    static constexpr std::string_view LIVE = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";
    /// Sends one part of a streamed answer. Once the client is gone, stops the engine.
    static void part(Live& c, bool& ok, const std::string& s) { if (ok) ok = send(c.s, std::format("{:x}\r\n{}\r\n", s.size(), s)); if (!ok) *c.cancel = true; }

    /// POST /v1/chat/completions
    bool complete(Live& c, const Request& r) {
        Run run; if (const auto no = prepare(c, r, run, askOpenAi)) return reply(c.s, no->first, problem(no->second)); const auto& sl = run.split; const auto id = std::format("chatcmpl-{:x}", now());
        const auto usage = [&]() -> Json { const auto& st = run.stats; return JsonObject{{"prompt_tokens", static_cast<u64>(st.prompt)}, {"completion_tokens", static_cast<u64>(run.told)}, {"total_tokens", static_cast<u64>(st.prompt + run.told)}, {"prompt_tokens_details", JsonObject{{"cached_tokens", static_cast<u64>(st.reused)}}}}; };
        const auto why = [&] { return run.stopped() ? "stop" : !sl.calls.empty() ? "tool_calls" : run.stats.stop == "length" ? "length" : "stop"; };
        const auto message = [&](const char* object, const char* key, Json d, Json fin, std::optional<Json> u) { JsonObject v{{"id", id}, {"object", object}, {"created", now() / 1000}, {"model", defaults_.id}, {"choices", JsonArray{JsonObject{{"index", 0}, {key, std::move(d)}, {"finish_reason", std::move(fin)}}}}}; if (u) v.emplace_back("usage", std::move(*u)); return Json(std::move(v)); };
        if (!run.ask.live) {
            follow(c, run, [](bool, std::string) {}); if (!run.error.empty()) return reply(c.s, 500, problem(run.error)); JsonObject d{{"role", "assistant"}, {"content", run.text}};
            if (!sl.reason.empty()) d.emplace_back("reasoning_content", sl.reason); if (!sl.calls.empty()) d.emplace_back("tool_calls", sl.made()); return reply(c.s, 200, message("chat.completion", "message", std::move(d), why(), usage()));
        }
        bool ok = send(c.s, LIVE); const auto chunk = [&](Json d, Json fin, std::optional<Json> u) { part(c, ok, "data: " + dump(message("chat.completion.chunk", "delta", std::move(d), std::move(fin), std::move(u))) + "\n\n"); };
        chunk(JsonObject{{"role", "assistant"}}, nullptr, {}); follow(c, run, [&](bool reasoning, std::string s) { chunk(JsonObject{{reasoning ? "reasoning_content" : "content", std::move(s)}}, nullptr, {}); });
        if (run.error.empty()) { if (!sl.calls.empty()) chunk(JsonObject{{"tool_calls", sl.made()}}, nullptr, {}); chunk(JsonObject{}, why(), usage()); } else part(c, ok, "data: " + dump(problem(run.error)) + "\n\n");
        part(c, ok, "data: [DONE]\n\n"); if (ok) ok = send(c.s, "0\r\n\r\n"); return ok;
    }

    /// POST /v1/messages/count_tokens: how many tokens this request would read. Asked before deciding to shorten a conversation.
    bool counted(Live& c, const Request& r) {
        try { auto* e = host_.engine(); auto* album = e ? e->album() : nullptr; return reply(c.s, 200, JsonObject{{"input_tokens", static_cast<u64>(tokensOf(askAnthropic(parseJson(r.body), defaults_, album), album).size())}}); } catch (const Error& e) { return reply(c.s, 400, refusal("invalid_request_error", e.what())); }
    }
    /// POST /v1/messages
    bool message(Live& c, const Request& r) {
        const auto refuse = [&](int code, const std::string& m) { return reply(c.s, code, refusal(code == 400 ? "invalid_request_error" : "api_error", m)); };
        Run run; if (const auto no = prepare(c, r, run, askAnthropic)) return refuse(no->first, no->second); if (!run.ask.max) return refuse(400, "“max_tokens” is required"); const auto& sl = run.split;
        const auto why = [&] { return run.stopped() ? "stop_sequence" : !sl.calls.empty() ? "tool_use" : run.stats.stop == "length" ? "max_tokens" : "end_turn"; }; const auto which = [&] { return run.stopped() ? Json(*run.stops.hit()) : Json(); };
        const auto usage = [&] { const u64 all = run.asked, fresh = std::max<u64>(1, all - std::min<u64>(all, run.stats.reused)); return JsonObject{{"input_tokens", fresh}, {"cache_creation_input_tokens", 0}, {"cache_read_input_tokens", all - fresh}, {"output_tokens", static_cast<u64>(run.told)}}; };
        const auto whole = [id = std::format("msg_{:x}", now()), model = defaults_.id](JsonArray content, Json stop, Json seq, Json used) { return JsonObject{{"id", id}, {"type", "message"}, {"role", "assistant"}, {"model", model}, {"content", std::move(content)}, {"stop_reason", std::move(stop)}, {"stop_sequence", std::move(seq)}, {"usage", std::move(used)}}; };
        const auto call = [&](usize i, Json input) { return JsonObject{{"type", "tool_use"}, {"id", std::format("toolu_{}_{:x}", i, now())}, {"name", sl.name(i)}, {"input", std::move(input)}}; };
        const auto arguments = [&](usize i) -> Json { try { auto v = parseJson(sl.calls[i].second); if (v.object()) return v; } catch (const Error&) {} return JsonObject{}; };
        if (!run.ask.live) {
            follow(c, run, [](bool, std::string) {}); if (!run.error.empty()) return refuse(500, run.error); JsonArray content; if (run.ask.shown && !sl.reason.empty()) content.push_back(JsonObject{{"type", "thinking"}, {"thinking", sl.reason}, {"signature", ""}});
            if (!run.text.empty() || sl.calls.empty()) content.push_back(JsonObject{{"type", "text"}, {"text", run.text}}); for (usize i = 0; i < sl.calls.size(); ++i) content.push_back(call(i, arguments(i)));
            return reply(c.s, 200, whole(std::move(content), why(), which(), usage()));
        }
        bool ok = send(c.s, LIVE); const auto event = [&](const char* name, JsonObject d) { d.insert(d.begin(), {"type", name}); part(c, ok, std::format("event: {}\ndata: {}\n\n", name, dump(Json(std::move(d))))); };
        u64 at = 0; enum class Block { none, thinking, text } open = Block::none; // the block being written, and its number
        const auto delta = [&](const char* kind, const char* key, std::string s) { event("content_block_delta", {{"index", at}, {"delta", JsonObject{{"type", kind}, {key, std::move(s)}}}}); }; const auto begin = [&](Json block) { event("content_block_start", {{"index", at}, {"content_block", std::move(block)}}); }; const auto end = [&] { event("content_block_stop", {{"index", at++}}); };
        const auto turn = [&](Block b) { if (b == open) return; if (open == Block::thinking) delta("signature_delta", "signature", ""); if (open != Block::none) end(); open = b; if (b == Block::thinking) begin(JsonObject{{"type", "thinking"}, {"thinking", ""}}); else if (b == Block::text) begin(JsonObject{{"type", "text"}, {"text", ""}}); };
        event("message_start", {{"message", whole({}, nullptr, nullptr, JsonObject{{"input_tokens", static_cast<u64>(run.asked)}, {"output_tokens", 0}})}});
        follow(c, run, [&](bool reasoning, std::string s) { if (reasoning && !run.ask.shown) return; turn(reasoning ? Block::thinking : Block::text); if (reasoning) delta("thinking_delta", "thinking", std::move(s)); else delta("text_delta", "text", std::move(s)); });
        if (!run.error.empty()) { event("error", {{"error", JsonObject{{"type", "api_error"}, {"message", run.error}}}}); if (ok) ok = send(c.s, "0\r\n\r\n"); return ok; }
        if (run.text.empty() && sl.calls.empty()) turn(Block::text); turn(Block::none);
        for (usize i = 0; i < sl.calls.size(); ++i) { begin(call(i, JsonObject{})); delta("input_json_delta", "partial_json", dump(arguments(i))); end(); }
        event("message_delta", {{"delta", JsonObject{{"stop_reason", why()}, {"stop_sequence", which()}}}, {"usage", usage()}}); event("message_stop", {}); if (ok) ok = send(c.s, "0\r\n\r\n"); return ok;
    }
};

inline void serve(Host& h, const Tokenizer& t, const Chat& c, u16 port, Defaults d = {}) { Server s(h, t, c, port, std::move(d)); std::println(stderr, "http://127.0.0.1:{}/v1", s.port()); s.wait(); }

} // namespace halo
