// Author: UnusMundusWave
//
// Halo — ask: what a request wants, whichever shape it comes in, OpenAI or Anthropic: the conversation, how much to think, how to choose the words, where to stop.
module;
#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module halo.ask;
import halo.util;
import halo.json;
import halo.session;
import halo.tokenizer;

export namespace halo {

/// What the server does when a request does not say.
struct Defaults { Sampling sampling{0.7f, 0.95f, 0, 0}; std::optional<u64> seed; bool think = true; std::string model, id = "mistral-5-nano"; }; // `model`: the file; `id`: how the answers name it

/// A request, read. `chat` is what the template of the model receives.
struct Ask {
    Json chat; Sampling sampling; std::optional<u64> seed; std::optional<usize> max; std::vector<std::string> stops; bool live = false;
    bool think = true; bool shown = true; ///< shown: the client receives the reasoning
    std::optional<usize> budget;          ///< tokens of reasoning, at most
    /// `tail`: what the template already said of the reasoning at the end of the prompt.
    Thought thought(const Signs& s, Tail tail) const {
        Thought t{{}, s.think, s.thinkEnd}; if (s.think == Signs::NONE) return t; t.begun = tail == Tail::Open;
        if (!think) { if (tail == Tail::None) t.lead = {s.think, s.thinkEnd}; t.budget = 0; } /* should it start again, it is closed at once */ else if (budget) t.budget = *budget; return t;
    }
};

/// The levels that clients know, as those the template knows. Nothing: no reasoning at all.
inline std::optional<std::string> effortOf(std::string_view s) {
    if (s == "none" || s == "off") return {}; if (s == "minimal" || s == "low") return "low"; if (s == "medium" || s == "high") return "high"; if (s == "xhigh" || s == "max") return "max";
    fail("effort “{}”: none, minimal, low, medium, high, xhigh or max expected", s);
}

/// Stops the answer at the first of the given texts. What may be the beginning of one of them waits for the next piece.
class Stops {
public:
    explicit Stops(std::vector<std::string> v = {}) : list_(std::move(v)) { std::erase(list_, ""); }
    /// The part of the answer that can be sent.
    std::string push(std::string s) {
        if (list_.empty()) return s; if (hit_) return {}; held_ += s; usize at = held_.npos; for (const auto& x : list_) if (const auto p = held_.find(x); p < at) { at = p; hit_ = x; }
        if (hit_) { held_.resize(at); return std::exchange(held_, {}); }
        usize keep = 0; for (const auto& x : list_) for (usize n = std::min(x.size() - 1, held_.size()); n > keep; --n) if (held_.ends_with(std::string_view(x).substr(0, n))) keep = n;
        auto out = held_.substr(0, held_.size() - keep); held_.erase(0, out.size()); return out;
    }
    /// What was still waiting, once nothing more can come.
    std::string rest() { return std::exchange(held_, {}); }
    const std::optional<std::string>& hit() const { return hit_; }
private:
    std::vector<std::string> list_; std::string held_; std::optional<std::string> hit_;
};

/// The text of an Anthropic field: a plain string, or its blocks.
inline std::string anthropicText(const Json& v) {
    if (const auto* s = v.str()) return *s; std::string t; const auto* a = v.array(); if (!a) return t;
    for (const auto& x : *a) { const auto* k = x["type"].str(); const auto* s = x["text"].str(); const std::string p = s ? *s : k && *k == "image" ? "[an image, which this engine does not read]" : ""; if (!p.empty()) { if (!t.empty()) t += "\n"; t += p; } }
    return t;
}
/// The messages and tools of an Anthropic request, written the way the template reads them. The reasoning sent back by the client goes with them: the template decides what the model reads of it again.
inline JsonObject fromAnthropic(const Json& b) {
    JsonArray out; const auto word = [](const Json& v) { return v.str() ? *v.str() : std::string(); };
    if (auto t = anthropicText(b["system"]); !t.empty()) out.push_back(JsonObject{{"role", "system"}, {"content", std::move(t)}});
    if (const auto* in = b["messages"].array()) for (const auto& m : *in) {
        const bool mine = word(m["role"]) == "assistant"; std::string text, reason; JsonArray calls; bool results = false;
        const auto add = [&](const std::string& s) { if (s.empty()) return; if (!text.empty()) text += "\n"; text += s; };
        if (const auto* s = m["content"].str()) text = *s;
        else if (const auto* a = m["content"].array()) for (const auto& x : *a) {
            const auto kind = word(x["type"]);
            if (kind == "text" || kind == "image") add(anthropicText(JsonArray{x}));
            else if (kind == "thinking") reason += word(x["thinking"]);
            else if (kind == "tool_use") calls.push_back(JsonObject{{"id", word(x["id"])}, {"type", "function"}, {"function", JsonObject{{"name", word(x["name"])}, {"arguments", dump(x["input"])}}}});
            else if (kind == "tool_result") { results = true; out.push_back(JsonObject{{"role", "tool"}, {"tool_call_id", word(x["tool_use_id"])}, {"content", anthropicText(x["content"])}}); }
        }
        if (results && text.empty()) continue; // the results have been said, there is nothing else
        JsonObject v{{"role", mine ? "assistant" : "user"}, {"content", std::move(text)}}; if (mine && !reason.empty()) v.emplace_back("reasoning_content", std::move(reason)); if (!calls.empty()) v.emplace_back("tool_calls", std::move(calls)); out.push_back(std::move(v));
    }
    JsonObject j{{"messages", std::move(out)}}; const auto* t = b["tools"].array(); if (!t || word(b["tool_choice"]["type"]) == "none") return j;
    JsonArray tools; for (const auto& x : *t) tools.push_back(JsonObject{{"type", "function"}, {"function", JsonObject{{"name", x["name"]}, {"description", x["description"]}, {"parameters", x["input_schema"]}}}});
    j.emplace_back("tools", std::move(tools)); return j;
}

/// What both shapes say with the same words.
inline Ask askCommon(const Json& b, const Defaults& d, const char* stops) {
    ensure(b.object() != nullptr, "JSON object expected"); const auto* m = b["messages"].array(); ensure(m && !m->empty(), "“messages” must hold at least one message");
    const auto number = [&](const char* k, float x, double low, double high) { const auto v = b[k].number(); if (!v) return x; ensure(std::isfinite(*v) && *v >= low && *v <= high, "“{}”: a number from {} to {} expected", k, low, high); return static_cast<float>(*v); };
    Ask a; const auto& s = d.sampling; a.sampling = {number("temperature", s.temp, 0, 100), number("top_p", s.topP, 0, 1), number("min_p", s.minP, 0, 1), 0, s.topK, number("repeat_penalty", s.repeat, 0.01, 100), number("presence_penalty", s.presence, -100, 100), number("frequency_penalty", s.frequency, -100, 100)};
    if (const auto k = b["top_k"].number()) a.sampling.topK = *k > 0 ? static_cast<usize>(std::min(*k, 1e9)) : 0;
    const auto seed = b["seed"].natural(); a.seed = seed ? seed : d.seed; const auto* live = b["stream"].boolean(); a.live = live && *live; a.think = d.think;
    if (const auto* one = b[stops].str()) a.stops = {*one}; else if (const auto* list = b[stops].array()) for (const auto& x : *list) { ensure(x.str() != nullptr, "“{}”: texts expected", stops); a.stops.push_back(*x.str()); }
    return a;
}
inline Ask askOpenAi(const Json& b, const Defaults& d) {
    Ask a = askCommon(b, d, "stop"); const auto m = b["max_completion_tokens"].natural(); a.max = m ? m : b["max_tokens"].natural();
    std::optional<std::string> level; const auto* e = b["reasoning_effort"].str(); if (e) { level = effortOf(*e); a.think = level.has_value(); }
    if (const auto n = b["reasoning_budget"].number()) { if (*n == 0) a.think = false; else { if (!e) a.think = true; if (*n > 0) a.budget = static_cast<usize>(std::min(*n, 1e9)); } } // below zero: no limit
    a.chat = JsonObject{{"messages", b["messages"]}, {"tools", b["tools"]}, {"reasoning_effort", !a.think ? Json("low") : level ? Json(*level) : Json()}, {"enable_thinking", a.think}}; return a;
}
inline Ask askAnthropic(const Json& b, const Defaults& d) {
    Ask a = askCommon(b, d, "stop_sequences"); a.max = b["max_tokens"].natural();
    std::optional<std::string> level; bool none = false; if (const auto* e = b["output_config"]["effort"].str()) { level = effortOf(*e); none = !level; }
    a.shown = false; if (const auto* t = b["thinking"]["type"].str()) { ensure(*t == "enabled" || *t == "disabled" || *t == "adaptive", "“thinking”: enabled, adaptive or disabled expected"); a.think = a.shown = *t != "disabled"; } if (none) a.think = false;
    if (const auto n = b["thinking"]["budget_tokens"].natural(); n && a.think) { if (*n == 0) a.think = false; else a.budget = *n; }
    auto j = fromAnthropic(b); j.emplace_back("reasoning_effort", !a.think ? Json("low") : level ? Json(*level) : Json()); j.emplace_back("enable_thinking", a.think); a.chat = std::move(j); return a;
}

} // namespace halo
