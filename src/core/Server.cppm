// Author: UnusMundusWave
//
// Halo — server: local OpenAI-compatible interface: /health, /v1/models and /v1/chat/completions (streaming, reasoning, tool calls).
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
export import halo.host;
import halo.util;
import halo.json;
import halo.tokenizer;
import halo.chat;
import halo.engine;
import halo.session;

namespace halo {
u64 now() { return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()); }
}

export namespace halo {

/// Splits the tokens into reasoning, answer and tool calls, without ever cutting a UTF-8 character.
class Split {
public:
    std::string text, reason; std::vector<std::pair<std::string, std::string>> calls;
    struct Piece { bool reasoning; std::string text; };
    std::optional<Piece> push(const Tokenizer& t, u32 i) {
        switch (i) { case 34: think_ = true; return {}; case 35: think_ = false; return {}; case 9: tool_ = 1; calls.emplace_back(); return {}; case 32: if (tool_ == 1) { tool_ = 2; return {}; } break; default: break; }
        if (t.control[i]) return {}; buf_ += t.piece(i); usize n = 0; bool ok, cut; while (n < buf_.size()) { const usize k = utf8Step(buf_, n, ok, cut); if (!ok) { n = cut ? n : buf_.size(); break; } n += k; } if (n == 0) return {};
        auto s = utf8Lossy(std::string_view(buf_).substr(0, n)); buf_.erase(0, n); if (tool_ > 0) { auto& c = calls.back(); (tool_ == 1 ? c.first : c.second) += s; return {}; } (think_ ? reason : text) += s; return Piece{think_, std::move(s)};
    }
    Json tools() const { JsonArray a; for (usize i = 0; i < calls.size(); ++i) { auto n = calls[i].first; n.erase(0, n.find_first_not_of(" \t\r\n")); n.erase(n.find_last_not_of(" \t\r\n") + 1); a.push_back(JsonObject{{"index", static_cast<u64>(i)}, {"id", std::format("call_{}_{:x}", i, now())}, {"type", "function"}, {"function", JsonObject{{"name", n}, {"arguments", calls[i].second}}}}); } return a; }
private:
    bool think_ = false; int tool_ = 0; std::string buf_;
};

/// Tokens on their way from the engine thread to whoever waits for them. The engine never waits.
class Mailbox {
public:
    void token(u32 t) { { const std::scoped_lock l(m_); q_.push_back(t); } c_.notify_one(); }
    void finish(const Stats& s, std::string e) { { const std::scoped_lock l(m_); stats_ = s; error_ = std::move(e); } c_.notify_one(); }
    /// Next token; none once the generation is over.
    std::optional<u32> next() { std::unique_lock l(m_); c_.wait(l, [&] { return !q_.empty() || stats_; }); if (q_.empty()) return {}; const u32 t = q_.front(); q_.pop_front(); return t; }
    std::pair<Stats, std::string> result() { const std::scoped_lock l(m_); return {stats_.value_or(Stats{}), error_}; }
private:
    std::mutex m_; std::condition_variable c_; std::deque<u32> q_; std::optional<Stats> stats_; std::string error_;
};

class Server {
public:
    /// Listens on 127.0.0.1 only. Throws if the port is taken.
    Server(Host& h, const Tokenizer& t, const Chat& c, u16 port) : host_(h), tok_(t), chat_(c) {
#ifdef _WIN32
        WSADATA w; ensure(WSAStartup(MAKEWORD(2, 2), &w) == 0, "WSAStartup");
        listen_ = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP); ensure(listen_ != halo_no_socket, "socket"); const int only = 1; setsockopt(listen_, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&only), sizeof only);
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
    Host& host_; const Tokenizer& tok_; const Chat& chat_; halo_socket listen_ = halo_no_socket; u16 port_ = 0; std::mutex m_; std::list<Live> live_; std::jthread accept_;
    static constexpr usize BODY = 64ull << 20;

    void accept(std::stop_token stop) {
        while (!stop.stop_requested()) {
            const halo_socket s = ::accept(listen_, nullptr, nullptr); if (s == halo_no_socket) { if (stop.stop_requested()) return; std::this_thread::sleep_for(std::chrono::milliseconds(20)); continue; } const int on = 1; setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof on);
            const std::scoped_lock l(m_); std::erase_if(live_, [](const Live& c) { return c.over.load(); }); auto& c = live_.emplace_back(s); c.t = std::jthread([this, &c] { try { talk(c); } catch (const std::exception& e) { std::println(stderr, "connexion : {}", e.what()); } { const std::scoped_lock g(m_); halo_close_socket(c.s); c.s = halo_no_socket; } c.over = true; });
        }
    }
    static bool send(halo_socket s, std::string_view b) { while (!b.empty()) { const int n = ::send(s, b.data(), static_cast<int>(std::min<usize>(b.size(), 1 << 20)), halo_send_flags); if (n <= 0) return false; b.remove_prefix(static_cast<usize>(n)); } return true; }
    /// False: the connection is over, or what came is not a request.
    static bool read(halo_socket s, std::string& in, Request& r) {
        const auto more = [&] { char b[16384]; const int n = recv(s, b, sizeof b, 0); if (n <= 0) return false; in.append(b, static_cast<usize>(n)); return true; }; usize e; while ((e = in.find("\r\n\r\n")) == in.npos) if (in.size() > 65536 || !more()) return false;
        std::string_view h = std::string_view(in).substr(0, e); const auto line = [&] { const auto n = h.find("\r\n"); const auto l = h.substr(0, n); h = n == h.npos ? "" : h.substr(n + 2); return l; }; const auto first = line(); const auto a = first.find(' '), b = first.rfind(' '); if (a == first.npos || b <= a) return false;
        r.method = first.substr(0, a); r.path = first.substr(a + 1, b - a - 1); r.keep = first.substr(b + 1) == "HTTP/1.1"; while (!h.empty()) { const auto l = line(); const auto c = l.find(':'); if (c == l.npos) return false; auto v = l.substr(c + 1); while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1); while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.remove_suffix(1); r.headers.emplace_back(l.substr(0, c), v); }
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
            else if (r.path == "/v1/models") { const auto* e = host_.engine(); ok = reply(c.s, 200, JsonObject{{"object", "list"}, {"data", JsonArray{JsonObject{{"id", "mistral-5-nano"}, {"object", "model"}, {"owned_by", "halo-mistral"}, {"context_length", static_cast<u64>(e ? e->o.ctx : 0)}}}}}); }
            else if (r.path == "/v1/chat/completions") ok = complete(c, r); else ok = reply(c.s, 404, problem("unknown path"));
            if (!ok || !r.keep) return;
        }
    }
    bool complete(Live& c, const Request& r) {
        Json b; Job j; try { b = parseJson(r.body); ensure(b.object() != nullptr, "JSON object expected"); const auto* m = b["messages"].array(); ensure(m && !m->empty(), "“messages” must hold at least one message"); j.prompt = tok_.encode(chat_.render(b), true); } catch (const Error& e) { return reply(c.s, 400, problem(e.what())); }
        const auto* e = host_.engine(); if (!e) { const auto w = host_.failure(); return reply(c.s, 500, problem(w.empty() ? "the model is loading" : w)); } if (j.prompt.size() + 5 >= e->o.ctx) return reply(c.s, 400, problem(std::format("prompt of {} tokens, context of {}", j.prompt.size(), e->o.ctx)));
        const auto f = [&](const char* k, double d) { return static_cast<float>(b[k].number().value_or(d)); }; j.sampling = {f("temperature", 0.7), f("top_p", 0.95), f("min_p", 0), b["seed"].natural().value_or(now())}; const auto m = b["max_completion_tokens"].natural(); j.max = m ? *m : b["max_tokens"].natural().value_or(1 << 20); j.eos = tok_.eos; j.cancelled = c.cancel;
        const auto box = std::make_shared<Mailbox>(); j.token = [box](u32 t) { box->token(t); return true; }; j.done = [box](const Stats& s, const std::string& w) { box->finish(s, w); }; const auto id = std::format("chatcmpl-{:x}", now()); Split sl; const bool live = b["stream"].boolean() && *b["stream"].boolean();
        const auto usage = [](const Stats& st) -> Json { return JsonObject{{"prompt_tokens", static_cast<u64>(st.prompt)}, {"completion_tokens", static_cast<u64>(st.gen)}, {"total_tokens", static_cast<u64>(st.prompt + st.gen)}, {"prompt_tokens_details", JsonObject{{"cached_tokens", static_cast<u64>(st.reused)}}}}; }; const auto why = [&](const Stats& st) { return !sl.calls.empty() ? "tool_calls" : st.stop == "length" ? "length" : "stop"; };
        const auto log = [](const Stats& st, const std::string& w) { if (w.empty()) std::println(stderr, "prompt {} (reused {}) in {:.2f} s; {} tokens at {:.1f} t/s; drafts accepted {}/{}", st.prompt, st.reused, st.promptS, st.gen, static_cast<double>(st.gen) / std::max(st.genS, 1e-9), st.accepted, st.drafted); else std::println(stderr, "error: {}", w); };
        const auto message = [&](const char* object, const char* key, Json d, Json fin, std::optional<Json> u) { JsonObject v{{"id", id}, {"object", object}, {"created", now() / 1000}, {"model", "mistral-5-nano"}, {"choices", JsonArray{JsonObject{{"index", 0}, {key, std::move(d)}, {"finish_reason", std::move(fin)}}}}}; if (u) v.emplace_back("usage", std::move(*u)); return Json(std::move(v)); };
        if (!live) {
            host_.submit(std::move(j)); while (const auto t = box->next()) sl.push(tok_, *t); const auto [st, w] = box->result(); log(st, w); if (!w.empty()) return reply(c.s, 500, problem(w));
            JsonObject d{{"role", "assistant"}, {"content", sl.text}}; if (!sl.reason.empty()) d.emplace_back("reasoning_content", sl.reason); if (!sl.calls.empty()) d.emplace_back("tool_calls", sl.tools()); return reply(c.s, 200, message("chat.completion", "message", std::move(d), why(st), usage(st)));
        }
        bool ok = send(c.s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n"); const auto out = [&](const std::string& s) { if (ok) ok = send(c.s, std::format("{:x}\r\n{}\r\n", s.size(), s)); if (!ok) *c.cancel = true; };
        const auto chunk = [&](Json d, Json fin, std::optional<Json> u) { out("data: " + dump(message("chat.completion.chunk", "delta", std::move(d), std::move(fin), std::move(u))) + "\n\n"); }; chunk(JsonObject{{"role", "assistant"}}, nullptr, {}); host_.submit(std::move(j));
        while (const auto t = box->next()) if (auto p = sl.push(tok_, *t)) chunk(JsonObject{{p->reasoning ? "reasoning_content" : "content", std::move(p->text)}}, nullptr, {});
        const auto [st, w] = box->result(); log(st, w); if (w.empty()) { if (!sl.calls.empty()) chunk(JsonObject{{"tool_calls", sl.tools()}}, nullptr, {}); chunk(JsonObject{}, why(st), usage(st)); } else out("data: " + dump(problem(w)) + "\n\n"); out("data: [DONE]\n\n"); if (ok) ok = send(c.s, "0\r\n\r\n"); return ok;
    }
};

inline void serve(Host& h, const Tokenizer& t, const Chat& c, u16 port) { Server s(h, t, c, port); std::println(stderr, "http://127.0.0.1:{}/v1", s.port()); s.wait(); }

} // namespace halo
