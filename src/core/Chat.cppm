// Author: UnusMundusWave
//
// Halo — chat: a request of the OpenAI interface turned into the prompt of the model.
module;
#include <ctime>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <variant>
export module halo.chat;
import halo.util;
import halo.gguf;
import halo.json;
import halo.jinja;
import halo.tokenizer;

export namespace halo {

/// Clients send the arguments of a past call as JSON text; some templates only read them as an object.
inline Json withObjects(Json messages) {
    if (auto* a = std::get_if<JsonArray>(&messages.v)) for (auto& m : *a) if (auto* o = std::get_if<JsonObject>(&m.v)) for (auto& [k, x] : *o) {
        auto* calls = k == "tool_calls" ? std::get_if<JsonArray>(&x.v) : nullptr; if (!calls) continue;
        for (auto& c : *calls) { auto f = c["function"]; const auto* s = f["arguments"].str(); if (!s) continue; f.set("arguments", s->find_first_not_of(" \t\r\n") == s->npos ? Json(JsonObject{}) : parseJson(*s)); c.set("function", std::move(f)); }
    }
    return messages;
}

class Chat {
public:
    /// A model without a template only continues a text.
    Chat(const Gguf& g, const Tokenizer& t) : bos_(t.text({{t.bos}})), eos_(t.text({{t.eos}})) { if (g.get("tokenizer.chat_template")) { const auto s = g.text("tokenizer.chat_template"); max_ = s.contains("'max'") || s.contains("\"max\""); medium_ = s.contains("'medium'"); dated_ = s.contains("current_date"); objects_ = s.contains("arguments is mapping") || s.contains("arguments|items") || s.contains("args is not mapping"); template_.emplace(s); } }
    bool answers() const { return template_.has_value(); }
    std::string render(const Json& b) const {
        if (!template_) { std::string s; if (const auto* a = b["messages"].array()) for (const auto& m : *a) if (const auto* x = m["content"].str()) { if (!s.empty()) s += '\n'; s += *x; } return s; }
        JsonObject v{{"messages", objects_ ? withObjects(b["messages"]) : b["messages"]}, {"tools", b["tools"]}, {"bos_token", bos_}, {"eos_token", eos_}, {"add_generation_prompt", true}}; const auto *effort = b["reasoning_effort"].str(), *asked = b["effort"].str(); if (dated_) v.emplace_back("current_date", today()); if (medium_ && asked && *asked == "medium") v.emplace_back("reasoning_effort", *asked); else if (effort) v.emplace_back("reasoning_effort", !max_ && *effort == "max" ? std::string("xhigh") : *effort); else if (max_) v.emplace_back("reasoning_effort", b["reasoning_effort"]);
        if (const auto* think = b["enable_thinking"].boolean()) v.emplace_back("enable_thinking", *think); return template_->render(v);
    }
private:
    std::optional<Template> template_; std::string bos_, eos_; bool max_ = false, medium_ = false, dated_ = false, objects_ = false;
    static std::string today() {
        const auto t = std::time(nullptr); std::tm d{};
#ifdef _WIN32
        localtime_s(&d, &t);
#else
        localtime_r(&t, &d);
#endif
        return std::format("{:04}-{:02}-{:02}", d.tm_year + 1900, d.tm_mon + 1, d.tm_mday);
    }
};

} // namespace halo
