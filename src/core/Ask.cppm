// Author: UnusMundusWave
//
// Halo — ask: what a request wants, whichever shape it comes in, OpenAI or Anthropic: the conversation, how much to think, how to choose the words, where to stop.
module;
#include <algorithm>
#include <cmath>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
export module halo.ask;
import halo.util;
import halo.json;
import halo.picture;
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
    std::vector<std::shared_ptr<Picture>> pictures; ///< the images, in the order in which `chat` names them
    /// `tail`: what the template already said of the reasoning at the end of the prompt.
    Thought thought(const Signs& s, Tail tail) const {
        Thought t{{}, s.think, s.thinkEnd}; if (tail == Tail::Head && !think) { const auto* tools = chat["tools"].array(); if (!tools || tools->empty()) for (const u32 i : s.straight) if (i != Signs::NONE) t.lead.push_back(i); return t; } /* straight to the user; with tools, it must be able to call one */ if (s.think == Signs::NONE) return t; t.begun = tail == Tail::Open;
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

/// The image of a data address (data:image/png;base64,...). Nothing is ever fetched from the network.
inline std::shared_ptr<Picture> pictureAt(std::string_view url, Album& a) {
    const auto comma = url.find(','); ensure(url.starts_with("data:") && comma != url.npos && url.substr(0, comma).ends_with(";base64"), "an image is given in the request itself: “data:image/png;base64,...” or “data:image/jpeg;base64,...” expected"); return a.open(fromBase64(url.substr(comma + 1)));
}
/// The messages of an OpenAI request, their images taken out: the template only has to know where they are.
inline Json takePictures(Json messages, Album* album, std::vector<std::shared_ptr<Picture>>& to) {
    if (auto* a = std::get_if<JsonArray>(&messages.v)) for (auto& m : *a) if (auto* o = std::get_if<JsonObject>(&m.v)) for (auto& [k, x] : *o) if (auto* parts = k == "content" ? std::get_if<JsonArray>(&x.v) : nullptr) for (auto& y : *parts) {
        const auto& u = y["image_url"]; const auto* kind = y["type"].str(); if (!u.object() && !u.str() && !(kind && (*kind == "image_url" || *kind == "image" || *kind == "input_image"))) continue;
        ensure(album != nullptr, "this server does not read images: it was started without --mmproj"); const auto* url = u.str() ? u.str() : u["url"].str(); ensure(url != nullptr, "“image_url”: an object with a “url” expected"); to.push_back(pictureAt(*url, *album)); y = JsonObject{{"type", "image"}};
    }
    return messages;
}
/// The text of an Anthropic field: a plain string, or its blocks.
inline std::string anthropicText(const Json& v) {
    if (const auto* s = v.str()) return *s; std::string t; const auto* a = v.array(); if (!a) return t;
    for (const auto& x : *a) { const auto* k = x["type"].str(); const auto* s = x["text"].str(); const std::string p = s ? *s : k && *k == "image" ? "[an image, which this engine does not read]" : ""; if (!p.empty()) { if (!t.empty()) t += "\n"; t += p; } }
    return t;
}
/// The same with its images, when there are some that can be read: the parts, in their order. An image that cannot be read leaves a note in its place: the conversation has to go on.
inline Json anthropicParts(const Json& v, Album* album, std::vector<std::shared_ptr<Picture>>& to) {
    const auto* a = v.array(); JsonArray parts; std::string t; bool any = false; if (!a || !album) return anthropicText(v); const auto say = [&](const std::string& s) { if (s.empty()) return; if (!t.empty()) t += "\n"; t += s; }; const auto flush = [&] { if (!t.empty()) parts.push_back(JsonObject{{"type", "text"}, {"text", std::exchange(t, {})}}); };
    for (const auto& x : *a) {
        const auto* k = x["type"].str(); if (!k || *k != "image") { say(anthropicText(JsonArray{x})); continue; }
        try { const auto& s = x["source"]; const auto *data = s["data"].str(), *url = s["url"].str(); ensure(data || url, "no data"); auto p = data ? album->open(fromBase64(*data)) : pictureAt(*url, *album); flush(); to.push_back(std::move(p)); parts.push_back(JsonObject{{"type", "image"}}); any = true; } catch (const Error& e) { say(std::format("[an image that cannot be read here: {}]", e.what())); }
    }
    if (!any) return t; flush(); return parts;
}
/// The messages and tools of an Anthropic request, written the way the template reads them. The reasoning sent back by the client goes with them: the template decides what the model reads of it again.
inline JsonObject fromAnthropic(const Json& b, Album* album, std::vector<std::shared_ptr<Picture>>& to) {
    JsonArray out; const auto word = [](const Json& v) { return v.str() ? *v.str() : std::string(); };
    if (auto t = anthropicText(b["system"]); !t.empty()) out.push_back(JsonObject{{"role", "system"}, {"content", std::move(t)}});
    if (const auto* in = b["messages"].array()) for (const auto& m : *in) {
        const bool mine = word(m["role"]) == "assistant"; std::string text, reason; JsonArray calls, seen; bool results = false;
        if (const auto* s = m["content"].str()) text = *s;
        else if (const auto* a = m["content"].array()) for (const auto& x : *a) {
            const auto kind = word(x["type"]);
            if (kind == "text" || kind == "image") seen.push_back(x);
            else if (kind == "thinking") reason += word(x["thinking"]);
            else if (kind == "tool_use") calls.push_back(JsonObject{{"id", word(x["id"])}, {"type", "function"}, {"function", JsonObject{{"name", word(x["name"])}, {"arguments", dump(x["input"])}}}});
            else if (kind == "tool_result") { results = true; out.push_back(JsonObject{{"role", "tool"}, {"tool_call_id", word(x["tool_use_id"])}, {"content", anthropicParts(x["content"], album, to)}}); }
        }
        Json said = std::move(text); if (!seen.empty()) said = anthropicParts(seen, album, to); const auto* words = said.str();
        if (results && words && words->empty()) continue; // the results have been said, there is nothing else
        JsonObject v{{"role", mine ? "assistant" : "user"}, {"content", std::move(said)}}; if (mine && !reason.empty()) v.emplace_back("reasoning_content", std::move(reason)); if (!calls.empty()) v.emplace_back("tool_calls", std::move(calls)); out.push_back(std::move(v));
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
/// `album`: that of the model, or null when it does not see.
inline Ask askOpenAi(const Json& b, const Defaults& d, Album* album = nullptr) {
    Ask a = askCommon(b, d, "stop"); const auto m = b["max_completion_tokens"].natural(); a.max = m ? m : b["max_tokens"].natural();
    std::optional<std::string> level; const auto* e = b["reasoning_effort"].str(); if (e) { level = effortOf(*e); a.think = level.has_value(); }
    if (const auto n = b["reasoning_budget"].number()) { if (*n == 0) a.think = false; else { if (!e) a.think = true; if (*n > 0) a.budget = static_cast<usize>(std::min(*n, 1e9)); } } // below zero: no limit
    a.chat = JsonObject{{"messages", takePictures(b["messages"], album, a.pictures)}, {"tools", b["tools"]}, {"reasoning_effort", !a.think ? Json("low") : level ? Json(*level) : Json()}, {"effort", e && a.think ? Json(*e) : Json()}, {"enable_thinking", a.think}}; return a;
}
inline Ask askAnthropic(const Json& b, const Defaults& d, Album* album = nullptr) {
    Ask a = askCommon(b, d, "stop_sequences"); a.max = b["max_tokens"].natural();
    std::optional<std::string> level; bool none = false; const auto* e = b["output_config"]["effort"].str(); if (e) { level = effortOf(*e); none = !level; }
    a.shown = false; if (const auto* t = b["thinking"]["type"].str()) { ensure(*t == "enabled" || *t == "disabled" || *t == "adaptive", "“thinking”: enabled, adaptive or disabled expected"); a.think = a.shown = *t != "disabled"; } if (none) a.think = false;
    if (const auto n = b["thinking"]["budget_tokens"].natural(); n && a.think) { if (*n == 0) a.think = false; else a.budget = *n; }
    auto j = fromAnthropic(b, album, a.pictures); j.emplace_back("reasoning_effort", !a.think ? Json("low") : level ? Json(*level) : Json()); j.emplace_back("effort", e && a.think ? Json(*e) : Json()); j.emplace_back("enable_thinking", a.think); a.chat = std::move(j); return a;
}

/// The same request, where a text no longer holds `mark` by itself: only an image may.
inline Json without(Json j, const std::string& mark) {
    if (auto* s = std::get_if<std::string>(&j.v)) { for (usize i = 0; (i = s->find(mark, i)) != s->npos;) s->replace(i, mark.size(), "(image)"); }
    else if (auto* a = std::get_if<JsonArray>(&j.v)) for (auto& x : *a) x = without(std::move(x), mark); else if (auto* o = std::get_if<JsonObject>(&j.v)) for (auto& [k, x] : *o) x = without(std::move(x), mark); return j;
}
/// The prompt, where each `mark` left by the template becomes the tokens of its image.
inline std::vector<u32> withPictures(const std::vector<u32>& prompt, u32 mark, const std::vector<std::shared_ptr<Picture>>& pictures) {
    std::vector<u32> o; usize n = 0; for (const u32 t : prompt) if (t != mark) o.push_back(t); else { ensure(n < pictures.size(), "more places than images"); const auto& v = pictures[n++]->tokens; o.insert(o.end(), v.begin(), v.end()); } ensure(n == pictures.size(), "{} images, {} places in the text", pictures.size(), n); return o;
}

} // namespace halo
