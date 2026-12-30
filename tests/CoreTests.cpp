// Author: UnusMundusWave
//
// Scenarios of what needs neither the model nor a GPU.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <source_location>
#include <stdexcept>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <webfront/testing/bdd/Core.hpp>
#include "Window.hpp"
import halo.util;
import halo.blocks;
import halo.json;
import halo.jinja;
import halo.tokenizer;
import halo.quant;
import halo.nano;
import halo.chat;
import halo.session;
import halo.host;
import halo.ask;
import halo.picture;
import halo.sight;
import halo.server;
import halo.source;
import halo.sense;
import halo.galaxy;
import halo.districts;
import halo.demo;
import halo.roads;
import halo.lab;
import halo.pca;
import halo.feed;

using namespace webfront::bdd;
using namespace halo;

namespace {
/// A check that says what it expected, in the report of a failure.
void expect(bool ok, const std::string& what, std::source_location at = std::source_location::current()) { const auto context = info(what); check(ok, at); }
template <typename F> bool throws(F&& f) { try { f(); return false; } catch (const std::exception&) { return true; } }
/// Waits for something another thread does; false after five seconds.
template <typename F> bool soon(F&& f) { for (int i = 0; i < 500; ++i) { if (f()) return true; std::this_thread::sleep_for(std::chrono::milliseconds(10)); } return false; }

const Scenario json{"JSON", [] {
    given("the same bytes, read as blocks of each format", [&] {
        struct Known { Ty type; std::array<usize, 2> ones; double sum, size; }; // `ones`: where the scales of a block are, set to 1. The two totals come from the Python package of ggml
        const std::array<Known, 10> all{{{Ty::Q8_0, {0, 0}, -1682, 32696}, {Ty::Q5_1, {0, 2}, 33881, 8528}, {Ty::Q4_K, {0, 2}, 393891, 103889}, {Ty::Q5_K, {0, 2}, 842727, 218855}, {Ty::Q6_K, {208, 208}, 77600, 512638}, {Ty::Iq4, {0, 0}, -12538, 28632}, {Ty::Iq4Xs, {0, 0}, 28570, 514918}, {Ty::Iq3Xxs, {0, 0}, 7658, 54573}, {Ty::Iq3S, {0, 0}, 9455, 52634}, {Ty::Iq2S, {0, 0}, 4824.75, 22454.375}}};
        for (const auto& k : all) then(std::format("{} gives the numbers of the reference", name(k.type)), [&] {
            const usize per = info(k.type).per, bytes = info(k.type).bytes; std::vector<u8> b(512 / per * bytes); for (usize i = 0; i < b.size(); ++i) b[i] = static_cast<u8>(i * 151 + (i >> 3) * 29 + 17);
            for (usize i = 0; i < b.size(); i += bytes) for (const usize d : k.ones) { b[i + d] = 0; b[i + d + 1] = 0x3C; }
            std::vector<float> v(512); decode(k.type, b.data(), 512, v.data()); double sum = 0, size = 0; for (usize i = 0; i < 512; ++i) { sum += v[i] * static_cast<double>(i % 7 + 1); size += std::abs(v[i]); }
            expect(std::abs(sum - k.sum) < 1e-2 && std::abs(size - k.size) < 1e-2, std::format("{} and {}", sum, size));
        });
        then("two bits per weight give four levels", [&] { std::vector<u8> b(18, 0xE4); b[0] = 0; b[1] = 0x3C; std::vector<float> v(64); decode(Ty::Q2_0, b.data(), 64, v.data()); bool ok = true; for (usize i = 0; i < 64; ++i) ok &= v[i] == static_cast<float>(i % 4) - 1; expect(ok, "-1, 0, 1, 2, and again"); });
    });
    given("a text with nested values, escapes and a surrogate pair", [&] {
        const std::string text = R"({"b":[1,-2,2.5,true,null],"a":{"é":"x\n\"\ud83d\ude00"}})";
        then("the values, their order and the text itself come back", [&] { const auto j = parseJson(text); expect(j["b"].array()->size() == 5, "length of the array"); expect(*j["a"]["é"].str() == "x\n\"\xf0\x9f\x98\x80", "escapes"); expect((*j.object())[0].first == "b", "order of the keys"); expect(dump(parseJson(dump(j))) == dump(j), "round trip"); });
        then("a malformed text is refused", [&] { for (const char* bad : {"{", "[1,]", "{\"a\":}", "\"\\u12\"", "01", "nul", "[1] 2"}) expect(throws([&] { parseJson(bad); }), bad); });
    });
}};

constexpr u32 THINK = 34, THINK_END = 35; constexpr Signs SIGNS{THINK, THINK_END, 9, 32};

const Scenario utf8{"UTF-8 pieces", [] {
    given("an emoji cut into four tokens", [&] {
        Pieces p; const std::string s = "\xf0\x9f\x98\x80"; std::string out; int count = 0; for (const char c : s) if (const auto x = p.push(100, std::string_view(&c, 1), false)) { out += x->text; ++count; }
        then("it is sent once, whole", [&] { expect(out == s, "the character"); expect(count == 1, "one piece"); });
    });
    given("a reasoning between its two control tokens", [&] {
        Pieces p(SIGNS); p.push(34, "[THINK]", true); const auto a = p.push(100, "hm", false); p.push(35, "[/THINK]", true); const auto b = p.push(101, "yes", false);
        then("the first piece is reasoning, the second is the answer", [&] { expect(a && a->kind == 1 && a->text == "hm", "reasoning"); expect(b && b->kind == 0 && b->text == "yes", "answer"); });
    });
    given("empty lines between the reasoning and the answer", [&] {
        struct Few { Signs signs = SIGNS; std::vector<bool> control = std::vector<bool>(120); std::vector<std::string> said = std::vector<std::string>(120); const std::string& piece(u32 i) const { return said[i]; } } t; t.said[100] = "hm\n"; t.said[101] = "\n\n"; t.said[102] = "\nyes"; Split s; s.begin(Tail::Open); for (const u32 i : {100u, THINK_END, 101u, 102u, 101u, 102u}) s.push(t, i);
        then("the answer starts at its first word, and keeps its own empty lines", [&] { expect(s.reason == "hm\n", "reasoning"); expect(s.text == "yes\n\n\nyes", "answer"); });
    });
}};

const Scenario address{"The address of a request", [] {
    given("addresses with and without options", [] {
        then("only the path counts", [] { expect(route("/v1/messages?beta=true") == "/v1/messages" && route("/v1/messages") == "/v1/messages" && route("/?a=b?c") == "/", "what follows the question mark is left out"); });
    });
}};

const Scenario tagged{"Tool calls written with tags", [] {
    const Json offered = parseJson(R"([{"type":"function","function":{"name":"Edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"},"line":{"type":"integer"},"all":{"type":"boolean"},"tags":{"type":"array"}}}}}])");
    given("a call with one value of each kind", [&] {
        const auto c = taggedCall("\n<function=Edit>\n<parameter=path>\na.txt\n</parameter>\n<parameter=text>\n12\n\n</parameter>\n<parameter=line>\n7\n</parameter>\n<parameter=all>\ntrue\n</parameter>\n<parameter=tags>\n[\"x\"]\n</parameter>\n</function>\n", offered);
        then("texts stay texts, the others take the type of the tool", [&] { expect(c && c->first == "Edit", "name"); expect(c && c->second == dump(parseJson(R"({"path":"a.txt","text":"12\n","line":7,"all":true,"tags":["x"]})")), "arguments"); });
    });
    given("a value that holds the marks of the calls", [&] {
        const auto c = taggedCall("<function=Edit>\n<parameter=text>\nend with </parameter> here\n</parameter>\n</function>", offered);
        then("it is kept whole", [&] { expect(c && *parseJson(c->second)["text"].str() == "end with </parameter> here", "value"); });
    });
    given("an answer, then two calls, each between its marks", [&] {
        struct Few { Signs signs{THINK, THINK_END, 36, Signs::NONE, 37}; std::vector<bool> control = std::vector<bool>(120); std::vector<std::string> said = std::vector<std::string>(120); const std::string& piece(u32 i) const { return said[i]; } } t;
        t.said[100] = "I look."; t.said[101] = "\n<function=Edit>\n<parameter=line>\n"; t.said[102] = "3\n</parameter>\n</function>\n"; t.said[103] = "\n"; Split s; s.offered = offered; for (const u32 i : {100u, 36u, 101u, 102u, 37u, 103u, 36u, 101u, 102u}) s.push(t, i); s.finish();
        then("the text and the calls are told apart, and the last call counts without its mark", [&] { expect(s.text == "I look.", "text"); expect(s.calls.size() == 2 && s.name(1) == "Edit" && s.calls[1].second == s.calls[0].second && *parseJson(s.calls[0].second)["line"].natural() == 3, "calls"); });
        Split cut; cut.offered = offered; for (const u32 i : {36u, 101u}) cut.push(t, i); cut.finish(); then("a call cut in its middle is not a call", [&] { expect(cut.calls.empty() && cut.text.empty(), "nothing"); });
    });
    given("a past call whose arguments came as text", [&] {
        const auto m = withObjects(parseJson(R"([{"role":"assistant","tool_calls":[{"function":{"name":"Edit","arguments":"{\"line\":3}"}},{"function":{"name":"Edit","arguments":""}}]}])"));
        then("the template receives an object", [&] { const auto& calls = (*m.array())[0]["tool_calls"]; expect(*(*calls.array())[0]["function"]["arguments"]["line"].natural() == 3 && (*calls.array())[1]["function"]["arguments"].object(), "objects"); });
    });
}};

const Scenario headed{"Messages that say to whom they go", [] {
    const Json offered = parseJson(R"([{"type":"function","function":{"name":"Edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"},"text":{"type":"string"}}}}}])"); constexpr u32 START = 40, HEADER = 41, END = 42;
    struct Few { Signs signs; std::vector<bool> control = std::vector<bool>(120); std::vector<std::string> said = std::vector<std::string>(120); const std::string& piece(u32 i) const { return said[i]; } } t; t.signs.turn = START; t.signs.header = HEADER; t.signs.end = END; for (const u32 i : {START, HEADER, END}) t.control[i] = true;
    t.said[100] = "assistant"; t.said[101] = " to=self"; t.said[102] = " to=user"; t.said[103] = " to=Edit"; t.said[104] = "I think."; t.said[105] = "Here it is."; t.said[106] = "<atem:function_calls>\n<atem:invoke name=\"Edit\">\n<atem:parameter name=\"path\">a & b.txt</atem:parameter>\n<atem:parameter name=\"line\">3</atem:parameter>\n"; t.said[107] = "<atem:parameter name=\"text\"> 12\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"; t.said[108] = " to=commentary"; t.said[109] = "I look first.";
    given("a prompt that ends at the name of the one who answers", [&] { then("the model still has to say to whom", [&] { expect(tailOf(std::vector<u32>{START, 100, HEADER, 105, END, START, 100}, t.signs) == Tail::Head && tailOf(std::vector<u32>{START, 100, 102, HEADER}, t.signs) == Tail::None, "the end of the prompt"); }); });
    given("reasoning, a word to the user, a call, then an answer", [&] {
        Split s; s.offered = offered; s.begin(Tail::Head); for (const u32 i : {101u, HEADER, 104u, END, START, 100u, 108u, HEADER, 109u, END, START, 100u, 103u, HEADER, 106u, 107u, END, START, 100u, 102u, HEADER, 105u}) s.push(t, i); s.finish();
        then("each goes to its place, and no head is shown", [&] { expect(s.reason == "I think.", "reasoning"); expect(s.text == "I look first.\n\nHere it is.", "answer"); expect(s.calls.size() == 1 && s.name(0) == "Edit", "one call"); });
        then("the values keep their spaces and the types of the tool", [&] { expect(s.calls.size() == 1 && s.calls[0].second == dump(parseJson(R"({"path":"a & b.txt","line":3,"text":" 12\n"})")), "arguments"); });
    });
    given("a call cut in its middle", [&] { Split s; s.offered = offered; s.begin(Tail::Head); for (const u32 i : {103u, HEADER, 106u}) s.push(t, i); s.finish(); then("it is not a call", [&] { expect(s.calls.empty() && s.text.empty(), "nothing"); }); });
}};

const Scenario written{"Templates of the later models", [] {
    const auto say = [](const std::string& s, const Json& v) { return Template(s).render(v); };
    given("the words that Muse Glimmer uses", [&] {
        then("texts are replaced, lists sorted once each, and blocks of generation kept", [&] {
            expect(say("{{ 'a<|b<|c' | replace('<|', '< |') }}", {{JsonObject{}}}) == "a< |b< |c", "replace"); expect(say("{{ ['b', 'a', 'B', 'a'] | unique(case_sensitive=true) | sort(case_sensitive=true) | join(',') }}", {{JsonObject{}}}) == "B,a,b", "unique, then sort");
            expect(say("{% if x is sameas false %}yes{% endif %}{% if y is sameas false %}no{% endif %}", Json(JsonObject{{"x", false}, {"y", u64{0}}})) == "yes", "sameas"); expect(say("{% generation %}ok{% endgeneration %}{{ 'abcd'[:-1] }}{{ 'abcd'[1:] }}", {{JsonObject{}}}) == "okabcbcd", "generation, and parts of a text");
        });
    });
}};

const Scenario requests{"Requests to the API", [] {
    const std::string hello = R"("messages":[{"role":"user","content":"Hello"}])"; const auto openai = [&](const std::string& more, const Defaults& d = {}) { return askOpenAi(parseJson("{" + hello + more + "}"), d); }; const auto anthropic = [&](const std::string& more, const Defaults& d = {}) { return askAnthropic(parseJson("{" + hello + more + "}"), d); };
    given("requests that say how much to think", [&] {
        then("no reasoning: an empty one is read before the answer", [&] {
            for (const auto& a : {openai(R"(,"reasoning_effort":"none")"), openai(R"(,"reasoning_effort":"off")"), openai(R"(,"reasoning_budget":0)"), anthropic(R"(,"thinking":{"type":"disabled"})"), anthropic(R"(,"thinking":{"type":"disabled"},"output_config":{"effort":"max"})")}) { expect(!a.think && a.thought(SIGNS, Tail::None).lead == std::vector<u32>{THINK, THINK_END}, "an empty reasoning"); Said c({}, a.thought(SIGNS, Tail::None)); c.add(100); expect(!c.forced(), "a free answer"); c.add(THINK); expect(c.forced() == THINK_END, "closed at once if it starts again"); expect(*a.chat["reasoning_effort"].str() == "low", "a level the template knows"); }
        });
        then("a level becomes the closest one of the template", [&] {
            for (const auto& [from, to] : {std::pair{"minimal", "low"}, {"low", "low"}, {"medium", "high"}, {"high", "high"}, {"xhigh", "max"}, {"max", "max"}}) { const auto a = openai(std::format(R"(,"reasoning_effort":"{}")", from)), b = anthropic(std::format(R"(,"output_config":{{"effort":"{}"}})", from)); expect(*a.chat["reasoning_effort"].str() == to && *b.chat["reasoning_effort"].str() == to && a.thought(SIGNS, Tail::None).lead.empty(), from); }
            expect(throws([&] { openai(R"(,"reasoning_effort":"huge")"); }), "an unknown level is refused");
        });
        then("a budget is kept, and the reasoning is shown only to whom asks for it", [&] { const auto a = anthropic(R"(,"thinking":{"type":"enabled","budget_tokens":2000})"); expect(a.thought(SIGNS, Tail::None).budget == 2000 && a.shown && a.think, "Anthropic"); expect(openai(R"(,"reasoning_budget":300)").thought(SIGNS, Tail::None).budget == 300, "OpenAI"); expect(!openai(R"(,"reasoning_budget":-1)").budget, "no limit"); expect(!anthropic("").shown && anthropic(R"(,"thinking":{"type":"adaptive"})").shown, "shown"); });
        then("the server decides for those that do not say", [&] { Defaults d; d.think = false; expect(openai("").think && !openai("", d).think && !anthropic("", d).think, "silent"); expect(openai(R"(,"reasoning_effort":"high")", d).think && openai(R"(,"reasoning_budget":50)", d).think && anthropic(R"(,"thinking":{"type":"enabled"})", d).think, "a request that says it wins"); });
    });
    given("requests that say how to choose the words", [&] {
        then("each value is read, and the others come from the server", [&] {
            Defaults d; d.sampling = {0.3f, 0.8f, 0.05f, 0, 40}; d.seed = 7; const auto a = openai(R"(,"top_k":5,"repeat_penalty":1.1,"presence_penalty":0.5,"frequency_penalty":0.25,"seed":9,"stop":"END","max_tokens":12)", d), b = anthropic(R"(,"temperature":1,"stop_sequences":["a","b"],"max_tokens":3)", d);
            expect(a.sampling.topK == 5 && a.sampling.repeat == 1.1f && a.sampling.presence == 0.5f && a.sampling.frequency == 0.25f && a.seed == 9u && a.stops == std::vector<std::string>{"END"} && a.max == 12u, "OpenAI"); expect(a.sampling.temp == 0.3f && a.sampling.topP == 0.8f && a.sampling.minP == 0.05f, "defaults");
            expect(b.sampling.temp == 1 && b.sampling.topK == 40 && b.seed == 7u && b.stops.size() == 2 && b.max == 3u, "Anthropic"); expect(openai(R"(,"top_k":-1)", d).sampling.topK == 0, "no limit");
        });
        then("a value out of reason is refused, and so is a request without a message", [&] { expect(throws([&] { openai(R"(,"top_p":2)"); }) && throws([&] { openai(R"(,"repeat_penalty":0)"); }) && throws([&] { openai(R"(,"stop":[1])"); }), "values"); expect(throws([] { askOpenAi(parseJson("{}"), {}); }) && throws([] { askAnthropic(parseJson(R"({"messages":[]})"), {}); }), "messages"); });
    });
    given("an Anthropic conversation with a tool", [&] {
        std::vector<std::shared_ptr<Picture>> none; const auto j = Json(fromAnthropic(parseJson(R"({"system":[{"type":"text","text":"Be brief.","cache_control":{"type":"ephemeral"}}],"tools":[{"name":"weather","description":"d","input_schema":{"type":"object"}}],
            "messages":[{"role":"user","content":"Paris?"},{"role":"assistant","content":[{"type":"thinking","thinking":"hm","signature":""},{"type":"text","text":"I look."},{"type":"tool_use","id":"t1","name":"weather","input":{"city":"Paris"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"12 C"}]},{"type":"text","text":"So?"}]}]})"), nullptr, none));
        then("the template receives the same one, with the old reasoning on its own", [&] {
            const auto& m = *j["messages"].array(); expect(m.size() == 5, "five messages"); expect(*m[0]["role"].str() == "system" && *m[0]["content"].str() == "Be brief.", "system"); expect(*m[2]["content"].str() == "I look." && *(*m[2]["tool_calls"].array())[0]["function"]["arguments"].str() == R"({"city":"Paris"})", "the call"); expect(*m[2]["reasoning_content"].str() == "hm" && !m[0]["reasoning_content"].str(), "the reasoning");
            expect(*m[3]["role"].str() == "tool" && *m[3]["tool_call_id"].str() == "t1" && *m[3]["content"].str() == "12 C", "its result"); expect(*m[4]["role"].str() == "user" && *m[4]["content"].str() == "So?", "the question"); expect(*(*j["tools"].array())[0]["function"]["name"].str() == "weather", "the tool");
        });
    });
}};

/// Four pixels by two, some of them transparent; and a photo, red then blue, taken with the camera on its side.
const std::string DRAWING = "iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAYAAAB/qH1jAAAAIElEQVR42gXBoQEAIBAAITR+t7qrk58gkijYizfnKsIHvbcJuauve3YAAAAASUVORK5CYII=", PHOTO = "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAA0JCgsKCA0LCgsODg0PEyAVExISEyccHhcgLikxMC4pLSwzOko+MzZGNywtQFdBRkxOUlNSMj5aYVpQYEpRUk//2wBDAQ4ODhMREyYVFSZPNS01T09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT0//wgARCAAIABADAREAAhEBAxEB/8QAFAABAAAAAAAAAAAAAAAAAAAABP/EABUBAQEAAAAAAAAAAAAAAAAAAAYE/9oADAMBAAIQAxAAAAEMaIK4v//EABQQAQAAAAAAAAAAAAAAAAAAABD/2gAIAQEAAQUCP//EABQRAQAAAAAAAAAAAAAAAAAAABD/2gAIAQMBAT8BP//EABQRAQAAAAAAAAAAAAAAAAAAABD/2gAIAQIBAT8BP//EABQQAQAAAAAAAAAAAAAAAAAAABD/2gAIAQEABj8CP//EABQQAQAAAAAAAAAAAAAAAAAAABD/2gAIAQEAAT8hP//aAAwDAQACAAMAAAAQb//EABQRAQAAAAAAAAAAAAAAAAAAABD/2gAIAQMBAT8QP//EABQRAQAAAAAAAAAAAAAAAAAAABD/2gAIAQIBAT8QP//EABQQAQAAAAAAAAAAAAAAAAAAABD/2gAIAQEAAT8QP//Z";
const Scenario images{"Images in a request", [] {
#ifdef _WIN32
    given("a drawing with transparent parts, and a photo held on its side", [&] {
        const auto d = decodeImage(fromBase64(DRAWING)), p = decodeImage(fromBase64(PHOTO)); const auto at = [](const Image& a, usize x, usize y) { const u8* c = &a.rgb[(y * a.wide + x) * 3]; return std::array<int, 3>{c[0], c[1], c[2]}; };
        then("the drawing lies on white", [&] { expect(d.wide == 4 && d.high == 2 && at(d, 0, 0) == std::array{255, 0, 0} && at(d, 3, 0) == std::array{255, 255, 255} && at(d, 0, 1) == std::array{127, 127, 127} && at(d, 1, 1) == std::array{10, 20, 30} && at(d, 3, 1) == std::array{255, 255, 255}, "pixels"); });
        then("the photo stands upright", [&] { expect(p.wide == 8 && p.high == 16 && at(p, 4, 2)[0] > 200 && at(p, 4, 2)[2] < 60 && at(p, 4, 13)[2] > 200 && at(p, 4, 13)[0] < 60, "red above blue"); });
        then("anything else is refused", [&] { expect(throws([] { decodeImage(fromBase64("R0lGODlhAQABAAAAACw=")); }) && throws([] { auto b = fromBase64(PHOTO); b.resize(40); decodeImage(b); }) && throws([] { fromBase64("not base64!"); }), "a GIF, a cut file, a text"); });
    });
    given("a model that sees", [&] {
        Album album({7, [](usize w, usize h) { const auto [a, b] = qwenSize(w, h, 1024); return std::pair{b / 32, a / 32}; }}), rows({7, [](usize, usize) { return std::pair<usize, usize>{2, 3}; }, 8, 9}); const auto drawing = album.open(fromBase64(DRAWING)), photo = album.open(fromBase64(PHOTO)); const auto data = [](const char* kind, const std::string& b) { return std::format("data:image/{};base64,{}", kind, b); };
        then("the same file gives the same tokens, another one shares none", [&] { expect(album.open(fromBase64(DRAWING))->tokens == drawing->tokens && drawing->tokens.front() != photo->tokens.front() && isPicture(drawing->tokens.front()) && drawing->tokens.size() == drawing->rows * drawing->cols && album.shape(photo->tokens.back()) == std::pair{photo->rows, photo->cols}, "tokens"); });
        then("a model that wants a token after each row gets it", [&] { const auto v = rows.open(fromBase64(DRAWING))->tokens; expect(v.size() == 8 && v[3] == 8 && v[7] == 9 && isPicture(v[2]) && isPicture(v[4]) && v[4] == v[2] + 1, "two rows of three"); });
        then("both formats put the images where they were", [&] {
            const auto a = askOpenAi(parseJson(std::format(R"({{"messages":[{{"role":"user","content":[{{"type":"text","text":"What is it?"}},{{"type":"image_url","image_url":{{"url":"{}"}}}},{{"type":"image_url","image_url":{{"url":"{}"}}}}]}}]}})", data("png", DRAWING), data("jpeg", PHOTO))), {}, &album);
            const auto& c = *(*a.chat["messages"].array())[0]["content"].array(); expect(a.pictures.size() == 2 && a.pictures[0] == drawing && a.pictures[1] == photo && c.size() == 3 && *c[0]["text"].str() == "What is it?" && *c[1]["type"].str() == "image" && !c[1]["image_url"].object(), "OpenAI");
            const auto b = askAnthropic(parseJson(std::format(R"({{"messages":[{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t","content":[{{"type":"text","text":"the file"}},{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{}"}}}}]}}]}}]}})", DRAWING)), {}, &album);
            const auto& m = *b.chat["messages"].array(); expect(m.size() == 1 && *m[0]["role"].str() == "tool" && b.pictures.size() == 1 && m[0]["content"].array()->size() == 2 && *(*m[0]["content"].array())[1]["type"].str() == "image", "Anthropic, in the result of a tool");
        });
        then("each mark becomes its image, and a text cannot make one up", [&] {
            const auto v = withPictures({1, 7, 2, 7, 3}, 7, {drawing, photo}); expect(v.size() == 3 + drawing->tokens.size() + photo->tokens.size() && v[1] == drawing->tokens[0] && v[2 + drawing->tokens.size()] == photo->tokens[0], "in order"); expect(throws([&] { withPictures({1, 7, 7}, 7, {drawing}); }) && throws([&] { withPictures({1}, 7, {drawing}); }), "as many marks as images");
            const auto j = without(parseJson(R"({"messages":[{"content":"a <mark> b","n":[{"text":"<mark><mark>"}]}]})"), "<mark>"); expect(!dump(j).contains("<mark>") && *(*j["messages"].array())[0]["content"].str() == "a (image) b", "the text of a user");
        });
        then("an address on the network and a file that is not an image are refused", [&] { for (const auto& u : {std::string("https://example.com/a.png"), data("png", "AAAA")}) expect(throws([&] { askOpenAi(parseJson(std::format(R"({{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{}"}}}}]}}]}})", u)), {}, &album); }), u); });
    });
#endif
    given("a model that only reads text", [&] {
        const std::string m = R"("messages":[{"role":"user","content":[{"type":"text","text":"Look"},)";
        then("the OpenAI format refuses the image, the Anthropic one tells the model", [&] {
            expect(throws([&] { askOpenAi(parseJson("{" + m + R"({"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]})"), {}); }), "refused"); const auto a = askAnthropic(parseJson("{" + m + R"({"type":"image","source":{"type":"base64","data":"AAAA"}}]}]})"), {});
            expect(a.pictures.empty() && *(*a.chat["messages"].array())[0]["content"].str() == "Look\n[an image, which this engine does not read]", "a note");
        });
    });
    given("sizes of images", [&] {
        then("the sides are multiples of 32 and the shape is kept", [&] { expect(qwenSize(960, 1280, 2048) == std::pair<usize, usize>{960, 1280} && qwenSize(1920, 1080, 2048) == std::pair<usize, usize>{1920, 1088} && qwenSize(4000, 3000, 2048) == std::pair<usize, usize>{1664, 1248} && qwenSize(100, 50, 2048) == std::pair<usize, usize>{384, 192} && throws([] { qwenSize(3000, 10, 2048); }), "sizes"); });
        then("an even image stays even", [&] { Image a{50, 70, std::vector<u8>(50 * 70 * 3, 200)}; for (const auto& [w, h] : {std::pair<usize, usize>{96, 128}, {32, 32}}) { for (const bool lanczos : {false, true}) { const auto b = resized(a, w, h, lanczos); expect(b.wide == w && b.high == h && std::ranges::all_of(b.rgb, [](u8 x) { return x == 200; }), "the same grey"); } } });
        then("Muse Glimmer reads whole squares of 28 pixels, in the shape nearest to that of the image", [&] { expect(museSize(560, 420, 4096) == std::pair<usize, usize>{560, 420} && museSize(1000, 700, 4096) == std::pair<usize, usize>{1008, 700} && museSize(10, 10, 4096) == std::pair<usize, usize>{28, 28}, "sizes"); for (const auto& [w, h] : {std::pair<usize, usize>{4000, 3000}, {1, 9000}, {9000, 1}, {12000, 700}}) { const auto [a, b] = museSize(w, h, 4096); expect(a % 28 == 0 && b % 28 == 0 && a > 0 && b > 0 && a / 28 * (b / 28) <= 4096, "within the limit"); } });
    });
}};

struct Rooms final : Model {
    struct Room { std::vector<u32> cache = std::vector<u32>(512); u64 state = 1, layer = 1; usize pos = 0, row = 0; std::vector<u32> owed, log; std::array<u64, 5> hold{}; std::array<std::array<u64, 2>, SNAPS> kept{}; };
    Plan p; std::vector<Room> rooms; usize at = 0, read = 0; bool sound = true, careful = true; std::array<float, 64 * 4> y{}; std::array<u64, 5> hid{};
    explicit Rooms(usize n) : rooms(n) { p.words = 64; p.blocks = 1; }
    static u64 mix(u64 s, u32 t) { return (s ^ t) * 0x100000001B3ull + 7; }
    u64 told() const { u64 s = 1; for (usize i = 0; i < pos; ++i) s = mix(s, rooms[at].cache[i]); return s; }
    const Plan& plan() const override { return p; } usize context() const override { return 512; } usize batch() const override { return 32; } usize seats() const override { return rooms.size(); }
    void seat(usize k) override { rooms[at].pos = pos; if (careful) rooms[at].hold = hid; at = k; pos = rooms[k].pos; if (careful) hid = rooms[k].hold; }
    void reset() override { auto& r = rooms[at]; pos = r.row = 0; r.owed.clear(); r.state = r.layer = hid[0] = 1; }
    void snapshot(usize k, std::optional<usize> back) override { auto& r = rooms[at]; if (back) { pos = *back; r.state = hid[0] = r.kept[k][0]; r.layer = r.kept[k][1]; r.row = 0; r.owed.clear(); } else { sound &= r.row == 0; r.kept[k] = {r.state, r.layer}; } }
    void adopt(usize from, usize k, usize n) override { std::copy_n(rooms[from].cache.begin(), n, rooms[at].cache.begin()); rooms[at].kept[k] = rooms[from].kept[k]; }
    std::span<const float> step(std::span<const u32> t, usize, Profile*) override { settle(); auto& r = rooms[at]; for (const u32 x : t) { learn(x, hid[0]); take(x); hid[0] = r.state; } sound &= told() == r.state; return again(); }
    std::span<const float> again() override { say(0); return logitsOf(0); } std::span<const float> logitsOf(usize i) const override { return std::span<const float>(y).subspan(i * 64, 64); }
    static u32 word(u64 s) { return 1 + static_cast<u32>((s >> 7) % 63); }
    void say(usize i) { std::fill_n(y.begin() + static_cast<std::ptrdiff_t>(i * 64), 64, 0.f); y[i * 64 + word(rooms[at].state)] = 9; }
    void take(u32 t) { auto& r = rooms[at]; r.cache[pos++] = t; r.state = mix(r.state, t); ++read; }
    void learn(u32 t, u64 before) { auto& r = rooms[at]; r.layer = mix(r.layer ^ before, t); }
    void settle() { auto& r = rooms[at]; for (usize i = 0; i < r.owed.size(); ++i) learn(r.owed[i], hid[r.row + i]); hid[0] = hid[r.row + r.owed.size()]; r.row = 0; r.owed.clear(); }
    usize drafts() const override { return 3; }
    std::vector<u32> spec(u32 next, usize nd, Profile*) override {
        settle(); learn(next, hid[0]); auto& r = rooms[at]; std::vector<u32> d; u64 s = mix(r.state, next); for (usize i = 0; i < nd; ++i) { const u32 w = word(s); d.push_back((r.layer >> (9 * i + 5)) % 4 != 0 ? w : w % 63 + 1); s = mix(s, d[i]); }
        for (usize i = 0; i <= nd; ++i) { take(i > 0 ? d[i - 1] : next); hid[i + 1] = r.state; say(i); } r.log.insert(r.log.end(), d.begin(), d.end()); return d;
    }
    void accept(std::span<const u32> d, usize a) override { auto& r = rooms[at]; pos -= d.size() - a; r.state = hid[a + 1]; r.row = 1; r.owed.assign(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(a)); r.log.push_back(100 + static_cast<u32>(a)); sound &= told() == r.state; }
    void look(const ProbeLevels&) override {} bool frame(Frame&) override { return false; } std::string device() const override { return "none"; } std::vector<float> wordVector(u32) const override { return {}; }
};
std::vector<u32> words(u32 seed, usize n) { std::mt19937 r(seed); std::vector<u32> v(n); for (u32& x : v) x = 1 + r() % 63; return v; }
std::vector<u32> joined(std::vector<u32> a, const std::vector<u32>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
/// What a model that keeps a single conversation, and has read nothing else, answers.
std::vector<u32> alone(const std::vector<u32>& prompt, usize n) { Rooms m(1); Session s(m, 0); std::vector<u32> o; s.run(prompt, n, {}, 0, nullptr, [&](u32 t) { o.push_back(t); return true; }); return o; }

const Scenario rooms{"Several conversations side by side", [] {
    struct Agent { std::vector<u32> text, said; Stats last; };
    const auto turn = [](Session& s, Agent& a, const std::vector<u32>& more, usize n, usize start = 0) { a.text = joined(a.text, more); const auto good = alone(a.text, n); a.said.clear(); auto t = s.begin(a.text, n, {}, 0, nullptr, [&](u32 w) { a.said.push_back(w); return true; }, {}, start); while (s.go(*t)) {} a.last = t->stats; a.text = joined(a.text, a.said); return a.said == good; };
    given("three agents that speak one after the other", [&] {
        Rooms m(3); Session s(m, 0); std::array<Agent, 3> a; bool same = true, kept = true; for (u32 k = 0; k < 4; ++k) for (u32 i = 0; i < 3; ++i) { const usize before = a[i].text.size(); same &= turn(s, a[i], words(10 * k + i, k ? 9 : 70), 6); if (k) kept &= a[i].last.reused == before - 1; }
        then("each one is answered as if it were alone", [&] { expect(same && m.sound, "the same words"); }); then("nothing but its new words is read", [&] { expect(kept, "all the rest is reused, but the last word written, which was not read yet"); });
    });
    given("one agent more than there are places", [&] {
        Rooms m(2); Session s(m, 0); Agent big, small, other; bool same = turn(s, big, words(1, 300), 4); same &= turn(s, small, words(2, 40), 4); same &= turn(s, other, words(3, 40), 4); same &= turn(s, big, words(4, 5), 4);
        then("the shortest conversation leaves its place, not the longest", [&] { expect(same && m.sound, "the same words"); expect(big.last.reused == 303, std::format("{} reused", big.last.reused)); });
    });
    given("agents that begin with the same instructions", [&] {
        Rooms m(3); Session s(m, 0); const auto common = words(5, 120); std::array<Agent, 3> a; bool same = true; for (u32 i = 0; i < 3; ++i) same &= turn(s, a[i], joined(common, words(20 + i, 50)), 5, 120); const auto first = a[0].last, second = a[1].last, third = a[2].last; same &= turn(s, a[0], words(30, 7), 5, 120);
        then("they are read once, and each agent goes on by itself", [&] { expect(same && m.sound, "the same words"); expect(first.reused == 0 && second.reused == 120 && third.reused == 120, std::format("{}, {}, {}", first.reused, second.reused, third.reused)); expect(a[0].last.reused == 174, std::format("{} reused by the first", a[0].last.reused)); });
    });
    given("a reasoning that the next turn leaves out", [&] {
        Rooms m(2); Session s(m, 0); Thought th; th.open = 60; th.close = 61; th.begun = true; const auto asked = joined(words(6, 100), {60}); std::vector<u32> said; s.run(asked, 8, {}, 0, nullptr, [&](u32 t) { said.push_back(t); return true; }, th); const auto next = joined(joined(words(6, 100), {61, 5, 6}), words(7, 20)); std::vector<u32> o; const auto st = s.run(next, 8, {}, 0, nullptr, [&](u32 t) { o.push_back(t); return true; });
        then("the prompt is reused up to it", [&] { expect(st.reused == 100, std::format("{} reused", st.reused)); expect(o == alone(next, 8) && m.sound, "the same words"); });
    });
    given("answers under way at the same time", [&] {
        Rooms m(3); Session s(m, 0); std::array<std::vector<u32>, 3> prompts{words(8, 90), words(9, 33), words(10, 150)}, said; std::vector<std::unique_ptr<Session::Turn>> t; for (usize i = 0; i < 3; ++i) t.push_back(s.begin(prompts[i], 12, {}, 0, nullptr, [&said, i](u32 w) { said[i].push_back(w); return true; }));
        const bool full = throws([&] { s.begin(words(11, 5), 3, {}, 0, nullptr, [](u32) { return true; }); }); for (bool on = true; on;) { on = false; for (auto& x : t) on |= s.go(*x); }
        then("they do not disturb each other", [&] { bool same = m.sound; for (usize i = 0; i < 3; ++i) same &= said[i] == alone(prompts[i], 12); expect(same, "the same words"); }); then("there is no room for a fourth one", [&] { expect(full, "refused"); });
    });
    given("answers that write drafts, and lose their turn right after some were accepted", [&] {
        using Told = std::vector<std::pair<std::vector<u32>, std::vector<u32>>>; const std::vector<std::vector<u32>> prompts{words(8, 90), words(9, 33), words(10, 150)};
        const auto play = [](const std::vector<std::vector<u32>>& asked, bool careful) { Rooms m(asked.size()); m.careful = careful; Session s(m, 2); Told o(asked.size()); std::vector<std::unique_ptr<Session::Turn>> t; for (usize i = 0; i < asked.size(); ++i) t.push_back(s.begin(asked[i], 40, {}, 0, nullptr, [&o, i](u32 w) { o[i].first.push_back(w); return true; })); for (bool on = true; on;) { on = false; for (auto& x : t) on |= s.go(*x); } for (usize i = 0; i < asked.size(); ++i) o[i].second = m.rooms[t[i]->seat].log; if (!m.sound) o.clear(); return o; };
        Told good; for (const auto& x : prompts) for (const auto& y : play({x}, true)) good.push_back(y); const auto now = play(prompts, true), careless = play(prompts, false);
        then("their words, their drafts and those accepted are what each one gives alone", [&] { bool some = good.size() == 3; for (const auto& x : good) some &= x.first.size() == 40 && std::ranges::any_of(x.second, [](u32 k) { return k > 100; }); expect(some, "drafts were accepted"); expect(now == good, "the same"); });
        then("a place that does not keep what its drafts need is seen in the drafts, never in the words", [&] { bool same = good.size() == 3 && careless.size() == 3, other = same; for (usize i = 0; same && i < 3; ++i) { same &= careless[i].first == good[i].first; other &= careless[i].second != good[i].second; } expect(same, "the same words"); expect(other, "other drafts"); });
    });
    given("three agents of the same kind that start together on a server", [&] {
        Rooms* m = nullptr; Host host([&m] { auto r = std::make_unique<Rooms>(3); m = r.get(); return r; }, 0); host.ready(); const auto common = words(5, 120); std::array<std::vector<u32>, 3> told; std::atomic<usize> over = 0, reused = 0; host.soon([&](Model&) { while (host.waiting() < 3) std::this_thread::yield(); });
        for (u32 i = 0; i < 3; ++i) { Job j; j.prompt = joined(common, words(50 + i, 40)); j.start = 120; j.max = 10; j.token = [&told, i](u32 t) { told[i].push_back(t); return true; }; j.done = [&](const Stats& st, const std::string&) { reused += st.reused; ++over; }; host.submit(std::move(j)); }
        const bool ended = soon([&] { return over == 3; }); then("their instructions are read once", [&] { bool same = ended && m->sound; for (u32 i = 0; i < 3; ++i) same &= told[i] == alone(joined(common, words(50 + i, 40)), 10); expect(same, "the same words"); expect(reused == 240, std::format("{} reused", reused.load())); });
    });
    given("a server with two places and four requests", [&] {
        Host host([] { return std::make_unique<Rooms>(2); }, 0); host.ready(); std::array<std::vector<u32>, 4> told; std::atomic<usize> over = 0; for (u32 i = 0; i < 4; ++i) { Job j; j.prompt = words(40 + i, 60); j.max = 20; j.sampling.temp = 0; j.token = [&told, i](u32 t) { told[i].push_back(t); return true; }; j.done = [&](const Stats&, const std::string& e) { if (e.empty()) ++over; }; host.submit(std::move(j)); }
        const bool ended = soon([&] { return over == 4; }); then("all of them are answered", [&] { bool same = ended; for (u32 i = 0; i < 4; ++i) same &= told[i] == alone(words(40 + i, 60), 20); expect(same, "the same words"); expect(host.waiting() == 0, "nothing left"); });
    });
}};

struct Crowd {
    struct One : Order::Line { usize who = 0, words = 1; double since = 0; };
    usize places; double lot; Order order{100, places}; std::vector<One> live{}; double now = 0, worst = 0; usize last = 0; bool single = true;
    static bool distant(const One& x) { return x.waits && x.owes > 100; }
    void come(usize who, usize read, usize words) { One x; x.owes = read; x.who = who; x.words = words; x.since = now; live.push_back(x); }
    bool step() {
        const auto x = order.pick(live, now); worst = std::max(worst, now - x->since); last = x->who; x->begun = true; bool over = false; if (x->owes > 0) { const usize n = std::min<usize>(x->owes, 100); x->owes -= n; now += lot * static_cast<double>(n) / 100; } else { x->waits = false; now += .05; over = --x->words == 0; } x->since = now; if (over) live.erase(x);
        const One* head = nullptr; for (const auto& y : live) if (distant(y)) { single &= !(head && head->begun && y.begun); if (!head || (y.begun && !head->begun)) head = &y; } for (auto& y : live) if (distant(y) && &y != head) y.since = now; return over;
    }
    double longest() const { double w = worst; for (const auto& x : live) w = std::max(w, now - x.since); return w; }
    double bound() const { const double n = static_cast<double>(places); return 2 * n * (n - 1) * (lot + .05) + (2 * n - 1) * (Order::SLICE + std::max(lot, .05)); }
};

const Scenario crowds{"Whose turn it is", [] {
    given("an answer under way, and a prompt of ten batches", [&] {
        Crowd c{4, 1.7}; c.come(0, 5, 1000); c.step(); c.step(); c.come(1, 1000, 3); std::vector<usize> by; for (int i = 0; i < 40; ++i) { c.step(); by.push_back(c.last); }
        then("a batch is read, then some words are written", [&] { bool apart = std::ranges::count(by, usize{1}) >= 5; for (usize i = 1; i < by.size(); ++i) apart &= by[i] == 0 || by[i - 1] == 0; expect(apart, "never two batches in a row"); });
        then("a short request goes first, up to its first word", [&] { c.come(2, 60, 2); c.step(); const usize one = c.last; c.step(); expect(one == 2 && c.last == 2, "at once"); c.step(); expect(c.last != 2, "then the others"); });
    });
    given("two long prompts that come together", [&] {
        Crowd c{3, 1.7}; c.come(0, 500, 2); c.come(1, 500, 2); std::vector<usize> by; while (!c.live.empty()) { c.step(); by.push_back(c.last); }
        then("the first one has its first word before the other begins", [&] { expect(std::ranges::find(by, usize{1}) - by.begin() >= 6 && c.single, "five batches and a word"); });
    });
    given("seven clients whose short requests never stop", [&] {
        then("an answer goes on, and so does the reading of a long prompt", [&] {
            for (const bool reads : {false, true}) for (const usize words : {1, 2, 3}) for (const double lot : {.02, 1.7}) {
                Crowd c{8, lot}; c.come(0, reads ? 9000 : 5, reads ? 1 : 300); for (usize i = 1; i < 8; ++i) c.come(i, 6, words); bool over = false; for (int i = 0; i < 20000 && !over; ++i) if (c.step()) { over = c.last == 0; if (!over) c.come(c.last, 6, words); }
                expect(over && c.longest() <= c.bound(), std::format("answers of {} words, batches of {} s: {:.1f} s without a step", words, lot, c.longest()));
            }
        });
    });
    given("ten thousand crowds drawn at random", [&] {
        then("nobody waits for ever, and long prompts are read one at a time", [&] {
            struct Client { u32 kind = 0; double back = 0; bool in = false; }; double most = 0; bool single = true; for (u32 seed = 0; seed < 10000; ++seed) {
                std::mt19937 r(seed); const usize places = 2 + r() % 4; const std::array<double, 3> lots{.02, .3, 1.7}; Crowd c{places, lots[r() % 3]}; std::array<Client, 5> all; for (auto& x : all) x.kind = r() % 4;
                for (int i = 0; i < 200; ++i) {
                    for (usize k = 0; k < places; ++k) if (auto& x = all[k]; !x.in && (x.back <= c.now || c.live.empty())) { const u32 a = r(), b = r(); x.in = true; c.come(k, x.kind == 0 ? 1 + a % 100 : x.kind == 1 ? 101 + a % 2000 : x.kind == 2 ? 100u : 1 + a % 500, x.kind == 0 ? 1 + b % 3 : x.kind == 1 ? 1 + b % 50 : x.kind == 2 ? 1u : 1 + b % 200); }
                    if (c.step()) { auto& x = all[c.last]; x.in = false; x.back = c.now + (x.kind == 2 ? 0. : .3 * (r() % 3)); }
                }
                single &= c.single; most = std::max(most, c.longest() / c.bound());
            }
            expect(most <= 1, std::format("{:.2f} times the longest wait allowed", most)); expect(single, "one at a time");
        });
    });
}};

const Scenario sharedTurns{"Conversations that take turns", [] {
    given("steps in any order", [&] {
        struct Agent { std::vector<u32> text, said; usize max = 0, owed = 0; u64 seen = ~u64{0}; std::unique_ptr<Session::Turn> turn; }; bool same = true, foretold = true;
        for (u32 seed = 0; seed < 200; ++seed) {
            std::mt19937 r(seed); Rooms m(4); Session s(m, 2); const auto common = words(seed + 1000, 100); std::array<Agent, 4> all; usize left = 12;
            while (left > 0 || std::ranges::any_of(all, [](const Agent& a) { return a.turn != nullptr; })) {
                auto& a = all[r() % 4]; if (!a.turn && left == 0) continue;
                if (!a.turn) { --left; if (a.text.empty() || a.text.size() > 380) a.text = common; const u32 more = r(); a.text = joined(a.text, words(more, 1 + more % 60)); a.said.clear(); a.max = 1 + r() % 12; a.seen = ~u64{0}; a.turn = s.begin(a.text, a.max, {}, 0, nullptr, [&a](u32 w) { a.said.push_back(w); return true; }, {}, 100); }
                else { const bool fresh = !a.turn->begun; const usize owed = s.owes(*a.turn); const bool on = s.go(*a.turn); if (fresh) foretold &= owed == a.text.size() - a.turn->stats.reused; if (!on) { same &= a.said == alone(a.text, a.max); a.text = joined(a.text, a.said); a.turn.reset(); } }
                for (auto& x : all) if (x.turn && !x.turn->begun) { const usize owed = s.owes(*x.turn); foretold &= x.seen != s.moves() || owed == x.owed; x.owed = owed; x.seen = s.moves(); }
            }
            same &= m.sound;
        }
        then("each one is answered as if it were alone", [&] { expect(same, "the same words"); }); then("what it has to read is known before it begins", [&] { expect(foretold, "as many tokens as it then read, and no change unsaid"); });
    });
    given("three agents of the same kind that come while an answer is written", [&] {
        struct One : Order::Line { usize who = 0; std::unique_ptr<Session::Turn> turn; }; const auto common = words(5, 120); std::array<std::vector<u32>, 4> prompts{words(8, 40)}, said; for (u32 i = 1; i < 4; ++i) prompts[i] = joined(common, words(50 + i, 40));
        Rooms m(4); Session s(m, 2); Order order(m.batch(), m.seats()); std::vector<One> live; std::array<usize, 4> reused{}; std::vector<usize> by; double now = 0;
        const auto come = [&](usize i, usize n) { One x; x.who = i; x.turn = s.begin(prompts[i], n, {}, 0, nullptr, [&said, i](u32 w) { said[i].push_back(w); return true; }, {}, i > 0 ? 120 : 0); live.push_back(std::move(x)); };
        const auto step = [&] { for (auto& x : live) { x.begun = x.turn->begun; x.waits = x.turn->stats.gen == 0; x.owes = s.owes(*x.turn); } const auto x = order.pick(live, now); by.push_back(x->who); now += x->waits ? .3 : .05; if (!s.go(*x->turn)) { reused[x->who] = x->turn->stats.reused; live.erase(x); } };
        come(0, 60); while (said[0].size() < 3) step(); for (usize i = 1; i < 4; ++i) come(i, 10); by.clear(); while (!live.empty()) step(); const auto first = static_cast<usize>(std::ranges::find(by, usize{1}) - by.begin());
        then("their instructions are read once, though the answer goes on meanwhile", [&] { expect(reused == std::array<usize, 4>{0, 0, 120, 120}, std::format("{}, {}, {} reused", reused[1], reused[2], reused[3])); expect(first + 1 < by.size() && by[first + 1] == 0, "words between the first two batches"); });
        then("each one is answered as if it were alone", [&] { bool same = m.sound; for (usize i = 0; i < 4; ++i) same &= said[i] == alone(prompts[i], i > 0 ? 10 : 60); expect(same, "the same words"); });
    });
    given("short requests that come while a server writes an answer: one breaks, one is given up", [&] {
        std::array<std::vector<u32>, 5> prompts{words(8, 60), words(9, 15), words(10, 30), words(11, 25), words(10, 30)}, told; std::array<std::string, 5> how; std::array<usize, 5> after{}; std::atomic<usize> over = 0; std::shared_ptr<std::atomic<bool>> off; std::function<void(Model&)> spy; std::function<void(usize, usize)> ask;
        Host host([] { return std::make_unique<Rooms>(4); }, 0); host.ready(); spy = [&](Model& e) { if (e.pos == 20) *off = true; else host.soon(spy); };
        ask = [&](usize i, usize n) {
            Job j; j.prompt = prompts[i]; j.max = n; if (i == 2) { j.start = 20; off = j.cancelled; j.started = [&] { host.soon(spy); }; } j.done = [&, i](const Stats& st, const std::string& e) { how[i] = e.empty() ? std::string(st.stop) : e; ++over; };
            j.token = [&, i](u32 t) { if (told[i].empty()) after[i] = told[0].size(); told[i].push_back(t); if (i == 1) throw std::runtime_error("broken"); if (i == 0 && told[0].size() == 5) for (usize k = 1; k < 4; ++k) ask(k, 4); return true; }; host.submit(std::move(j));
        };
        ask(0, 200); const bool ended = soon([&] { return over == 4; }); if (ended) ask(4, 10); const bool again = ended && soon([&] { return over == 5; });
        then("they do not wait for its end", [&] { expect(ended && after[1] == 5 && after[3] == 5, std::format("first words after {} and {} of the answer", after[1], after[3])); });
        then("each one ends as it should, and the answer is the same", [&] { expect(ended && how[1] == "broken" && how[2] == "abort" && told[2].empty(), how[1] + ", " + how[2]); expect(ended && told[0] == alone(prompts[0], 200) && told[3] == alone(prompts[3], 4), "the same words"); });
        then("their places are clean for the next one", [&] { expect(again && told[4] == alone(prompts[4], 10) && host.waiting() == 0, "the same words"); });
    });
}};

struct BatchedRooms final : Model {
    struct Room { std::vector<u32> cache = std::vector<u32>(512); u64 state = 1; usize pos = 0; std::array<u64, SNAPS> kept{}; };
    Plan p; std::vector<Room> rooms; usize at = 0, read = 0, batchCalls = 0, maxBatch = 0; bool sound = true; std::vector<std::array<float, 64>> ys;
    explicit BatchedRooms(usize n) : rooms(n), ys(std::max<usize>(n, 1)) { p.words = 64; p.blocks = 1; }
    static u64 mix(u64 s, u32 t) { return (s ^ t) * 0x100000001B3ull + 7; }
    u64 told(usize k) const { u64 s = 1; for (usize i = 0; i < rooms[k].pos; ++i) s = mix(s, rooms[k].cache[i]); return s; }
    void fill(std::array<float, 64>& out, u64 s) const { out.fill(0); out[1 + (s >> 7) % 63] = 9; }
    const Plan& plan() const override { return p; } usize context() const override { return 512; } usize batch() const override { return 32; }
    usize seats() const override { return rooms.size(); }
    usize batchSeats() const override { return rooms.size(); }
    void seat(usize k) override { rooms[at].pos = pos; at = k; pos = rooms[k].pos; }
    void reset() override { pos = 0; rooms[at].pos = 0; rooms[at].state = 1; }
    void snapshot(usize k, std::optional<usize> back) override { auto& r = rooms[at]; if (back) { pos = *back; r.pos = *back; r.state = r.kept[k]; } else r.kept[k] = r.state; }
    void adopt(usize from, usize k, usize n) override { std::copy_n(rooms[from].cache.begin(), n, rooms[at].cache.begin()); rooms[at].kept[k] = rooms[from].kept[k]; }
    std::span<const float> step(std::span<const u32> t, usize, Profile*) override {
        auto& r = rooms[at]; for (const u32 x : t) { r.cache[pos++] = x; r.state = mix(r.state, x); } r.pos = pos;
        read += t.size(); sound &= told(at) == r.state; return again();
    }
    void stepSeats(std::span<const usize> s, std::span<const u32> t, Profile*) override {
        ensure(!s.empty() && s.size() == t.size() && s.size() <= batchSeats(), "bad batch");
        rooms[at].pos = pos; ++batchCalls; maxBatch = std::max(maxBatch, s.size());
        for (usize i = 0; i < s.size(); ++i) {
            for (usize j = 0; j < i; ++j) ensure(s[j] != s[i], "duplicate seat");
            auto& r = rooms[s[i]]; r.cache[r.pos++] = t[i]; r.state = mix(r.state, t[i]); ++read; sound &= told(s[i]) == r.state; fill(ys[i], r.state);
        }
        at = s.back(); pos = rooms[at].pos;
    }
    std::span<const float> again() override { fill(ys[0], rooms[at].state); return ys[0]; }
    std::span<const float> logitsOf(usize i) const override { return ys[i]; }
    void look(const ProbeLevels&) override {} bool frame(Frame&) override { return false; } std::string device() const override { return "none"; } std::vector<float> wordVector(u32) const override { return {}; }
    u64 steerId_ = 0; void steer(usize, std::span<const float>, float) override { ++steerId_; } void straight() override { ++steerId_; } u64 steering() const override { return steerId_; }
};
std::pair<std::vector<u32>, Stats> aloneWith(const std::vector<u32>& prompt, usize n, const Sampling& sp, u32 eos, const Thought& th = {}) {
    Rooms m(1); Session s(m, 0); std::vector<u32> o; const auto st = s.run(prompt, n, sp, eos, nullptr, [&](u32 t) { o.push_back(t); return true; }, th); return {o, st};
}

const Scenario batchedRooms{"Batched conversations side by side", [] {
    given("four heterogeneous turns stepped through Session::goBatch", [&] {
        BatchedRooms m(4); Session s(m, 0);
        const std::array<std::vector<u32>, 4> prompts{words(101, 20), words(102, 35), words(103, 18), words(104, 28)};
        std::array<Sampling, 4> samps{};
        samps[1] = {.temp = 0.8f, .topP = 0.9f, .seed = 42, .repeat = 1.1f, .presence = 0.3f, .frequency = 0.1f};
        Thought th2; th2.open = 60; th2.close = 61; th2.budget = 2; th2.begun = true;
        const auto ref0 = aloneWith(prompts[0], 10, samps[0], 0).first;
        usize eosAt = 1; while (eosAt < ref0.size() && std::find(ref0.begin(), ref0.begin() + static_cast<std::ptrdiff_t>(eosAt), ref0[eosAt]) != ref0.begin() + static_cast<std::ptrdiff_t>(eosAt)) ++eosAt;
        const u32 eos0 = eosAt < ref0.size() ? ref0[eosAt] : 0;
        const auto ref1 = aloneWith(prompts[1], 10, samps[1], 0).first;
        const auto ref2 = aloneWith(prompts[2], 8, samps[2], 0, th2).first;
        const auto ref3 = aloneWith(prompts[3], 14, samps[3], 0).first;
        std::array<std::vector<u32>, 4> said;
        std::vector<std::unique_ptr<Session::Turn>> turns;
        turns.push_back(s.begin(prompts[0], 10, samps[0], eos0, nullptr, [&](u32 w) { said[0].push_back(w); return true; }));
        turns.push_back(s.begin(prompts[1], 10, samps[1], 0, nullptr, [&](u32 w) { said[1].push_back(w); return true; }));
        turns.push_back(s.begin(prompts[2], 8, samps[2], 0, nullptr, [&](u32 w) { said[2].push_back(w); return said[2].size() < 5; }, th2));
        turns.push_back(s.begin(prompts[3], 14, samps[3], 0, nullptr, [&](u32 w) { said[3].push_back(w); return true; }));
        for (auto& t : turns) while (!t->writing) s.go(*t);
        std::vector<Session::Turn*> live; for (auto& t : turns) live.push_back(t.get());
        usize callsWhenOne = 0; bool sawOne = false;
        while (!live.empty()) {
            if (live.size() == 1 && !sawOne) { callsWhenOne = m.batchCalls; sawOne = true; }
            const auto alive = s.goBatch(live);
            std::vector<Session::Turn*> next;
            for (usize i = 0; i < live.size(); ++i) if (alive[i]) next.push_back(live[i]);
            live = std::move(next);
        }
        then("each turn matches its solo reference, stops properly, and single survivor uses solo step", [&] {
            expect(m.sound && m.batchCalls > 0 && m.maxBatch == 4, "batched and sound");
            expect(sawOne && m.batchCalls == callsWhenOne, "single survivor does not call stepSeats");
            expect(eosAt < ref0.size() && turns[0]->stats.stop == "stop" && said[0] == std::vector<u32>(ref0.begin(), ref0.begin() + static_cast<std::ptrdiff_t>(eosAt)), "eos stop");
            expect(turns[1]->stats.stop == "length" && said[1] == ref1, "sampling and penalties");
            expect(turns[2]->stats.stop == "abort" && said[2] == std::vector<u32>(ref2.begin(), ref2.begin() + 5), "thought budget and abort");
            expect(turns[3]->stats.stop == "length" && said[3] == ref3, "survivor matches solo without double emit");
        });
    });
    given("four simultaneous requests on Host with BatchedRooms(4)", [&] {
        BatchedRooms* m = nullptr; Host host([&m] { auto r = std::make_unique<BatchedRooms>(4); m = r.get(); return r; }, 0); host.ready();
        std::array<std::vector<u32>, 4> told; std::atomic<usize> over = 0;
        host.soon([&](Model&) { while (host.waiting() < 4) std::this_thread::yield(); });
        for (u32 i = 0; i < 4; ++i) { Job j; j.prompt = words(200 + i, 20 + i * 3); j.max = 18; j.token = [&told, i](u32 t) { told[i].push_back(t); return true; }; j.done = [&](const Stats&, const std::string& e) { if (e.empty()) ++over; }; host.submit(std::move(j)); }
        const bool ended = soon([&] { return over == 4; });
        then("all four share steps of width four and match alone()", [&] {
            bool same = ended && m->sound; for (u32 i = 0; i < 4; ++i) same &= told[i] == alone(words(200 + i, 20 + i * 3), 18);
            expect(same, "same words"); expect(m->batchCalls > 0 && m->maxBatch == 4, std::format("calls={}, max={}", m->batchCalls, m->maxBatch));
        });
    });
    given("four simultaneous requests sharing a prefix of 120 tokens", [&] {
        BatchedRooms* m = nullptr; Host host([&m] { auto r = std::make_unique<BatchedRooms>(4); m = r.get(); return r; }, 0); host.ready();
        const auto common = words(5, 120); std::array<std::vector<u32>, 4> told; std::atomic<usize> over = 0, reused = 0;
        host.soon([&](Model&) { while (host.waiting() < 4) std::this_thread::yield(); });
        for (u32 i = 0; i < 4; ++i) { Job j; j.prompt = joined(common, words(300 + i, 20)); j.start = 120; j.max = 10; j.token = [&told, i](u32 t) { told[i].push_back(t); return true; }; j.done = [&](const Stats& st, const std::string& e) { if (e.empty()) { reused += st.reused; ++over; } }; host.submit(std::move(j)); }
        const bool ended = soon([&] { return over == 4; });
        then("the prefix is reused three times and decoding is batched", [&] {
            bool same = ended && m->sound; for (u32 i = 0; i < 4; ++i) same &= told[i] == alone(joined(common, words(300 + i, 20)), 10);
            expect(same, "same words"); expect(reused == 360, std::format("{} reused", reused.load())); expect(m->batchCalls > 0, "batched");
        });
    });
    given("Host with BatchedRooms(2) and four requests", [&] {
        BatchedRooms* m = nullptr; Host host([&m] { auto r = std::make_unique<BatchedRooms>(2); m = r.get(); return r; }, 0); host.ready();
        std::array<std::vector<u32>, 4> told; std::atomic<usize> over = 0;
        for (u32 i = 0; i < 4; ++i) { Job j; j.prompt = words(400 + i, 60); j.max = 20; j.token = [&told, i](u32 t) { told[i].push_back(t); return true; }; j.done = [&](const Stats&, const std::string& e) { if (e.empty()) ++over; }; host.submit(std::move(j)); }
        const bool ended = soon([&] { return over == 4; });
        then("all four finish queued with batches of at most two", [&] {
            bool same = ended && m->sound; for (u32 i = 0; i < 4; ++i) same &= told[i] == alone(words(400 + i, 60), 20);
            expect(same, "same words"); expect(m->maxBatch <= 2 && host.waiting() == 0, "bounded and drained");
        });
    });
    given("probes or steering active on Host", [&] {
        BatchedRooms* mp = nullptr; Host probeHost([&mp] { auto r = std::make_unique<BatchedRooms>(4); mp = r.get(); return r; }, 0); probeHost.ready();
        probeHost.look(levelsOf("timings")); std::array<std::vector<u32>, 2> toldP; std::atomic<usize> overP = 0;
        probeHost.soon([&](Model&) { while (probeHost.waiting() < 2) std::this_thread::yield(); });
        for (u32 i = 0; i < 2; ++i) { Job j; j.prompt = words(500 + i, 40); j.max = 12; j.token = [&toldP, i](u32 t) { toldP[i].push_back(t); return true; }; j.done = [&](const Stats&, const std::string& e) { if (e.empty()) ++overP; }; probeHost.submit(std::move(j)); }
        const bool endP = soon([&] { return overP == 2; });
        BatchedRooms* ms = nullptr; Host steerHost([&ms] { auto r = std::make_unique<BatchedRooms>(4); ms = r.get(); return r; }, 0); steerHost.ready();
        steerHost.steer(0, {1.f}); std::array<std::vector<u32>, 2> toldS; std::atomic<usize> overS = 0;
        for (u32 i = 0; i < 2; ++i) { Job j; j.prompt = words(510 + i, 40); j.max = 12; j.fromPage = true; j.token = [&toldS, i](u32 t) { toldS[i].push_back(t); return true; }; j.done = [&](const Stats&, const std::string& e) { if (e.empty()) ++overS; }; steerHost.submit(std::move(j)); }
        const bool endS = soon([&] { return overS == 2; });
        then("both fall back to solo decoding", [&] {
            bool same = endP && endS && mp->sound && ms->sound;
            for (u32 i = 0; i < 2; ++i) { same &= toldP[i] == alone(words(500 + i, 40), 12); same &= toldS[i] == alone(words(510 + i, 40), 12); }
            expect(same, "same words"); expect(mp->batchCalls == 0, "probes disable batching"); expect(ms->batchCalls == 0, "steering disables batching");
        });
    });
}};

struct DraftingRooms final : Model {
    struct Room { std::vector<u32> cache = std::vector<u32>(512); u64 state = 1; usize pos = 0; std::vector<u64> after; std::array<u64, SNAPS> kept{}; }; struct Row { usize room, from, n; };
    Plan p; std::vector<Room> rooms; usize at = 0, shared = 0, widest = 0, asked = 0, plain = 0; bool sound = true; std::vector<std::array<float, 64>> ys{25}; std::vector<Row> rows;
    explicit DraftingRooms(usize n) : rooms(n) { p.words = 64; p.blocks = 1; }
    static u64 mix(u64 s, u32 t) { return (s ^ t) * 0x100000001B3ull + 7; } static u32 word(u64 s) { return 1 + static_cast<u32>((s >> 7) % 63); }
    void check(const Room& r) { u64 s = 1; for (usize i = 0; i < r.pos; ++i) s = mix(s, r.cache[i]); sound &= s == r.state; }
    void take(Room& r, u32 t, usize row) { r.cache.at(r.pos++) = t; r.state = mix(r.state, t); r.after.push_back(r.state); ys.at(row).fill(0); ys[row][word(r.state)] = 9; ys[row][1 + word(r.state) % 63] = 8.5f; }
    std::vector<u32> draft(const Room& r, u32 next, usize most) const { std::vector<u32> d; u64 s = mix(r.state, next); for (usize i = 0; i < most && (s >> 40) % 8 != 0; ++i) { const u32 w = word(s); d.push_back((s >> 20) % 4 != 0 ? w : w % 63 + 1); s = mix(s, d.back()); } return d; }
    std::vector<u32> read(usize room, u32 next, usize most, usize row) { auto& r = rooms[room]; auto d = draft(r, next, most); r.after.clear(); take(r, next, row); for (usize i = 0; i < d.size(); ++i) take(r, d[i], row + 1 + i); return d; }
    void keep(Room& r, usize a) { r.pos -= r.after.size() - 1 - a; r.state = r.after.at(a); check(r); }
    const Plan& plan() const override { return p; } usize context() const override { return 512; } usize batch() const override { return 32; } usize seats() const override { return rooms.size(); } usize batchSeats() const override { return rooms.size(); } usize drafts() const override { return 4; } bool paced() const override { return true; } bool sharedDrafts() const override { return true; }
    void seat(usize k) override { rooms[at].pos = pos; at = k; pos = rooms[k].pos; } void reset() override { pos = rooms[at].pos = 0; rooms[at].state = 1; }
    void snapshot(usize k, std::optional<usize> back) override { auto& r = rooms[at]; if (back) { pos = r.pos = *back; r.state = r.kept[k]; } else r.kept[k] = r.state; }
    void adopt(usize from, usize k, usize n) override { std::copy_n(rooms[from].cache.begin(), n, rooms[at].cache.begin()); rooms[at].kept[k] = rooms[from].kept[k]; }
    std::span<const float> step(std::span<const u32> t, usize, Profile*) override { auto& r = rooms[at]; r.pos = pos; for (const u32 x : t) take(r, x, 0); r.after.clear(); pos = r.pos; check(r); return ys[0]; }
    std::vector<u32> spec(u32 next, usize nd, Profile*) override { rooms[at].pos = pos; return read(at, next, nd, 0); } void accept(std::span<const u32>, usize a) override { keep(rooms[at], a); pos = rooms[at].pos; }
    std::vector<std::vector<u32>> specSeats(std::span<const usize> s, std::span<const u32> next, std::span<const usize> most, Profile*) override {
        rooms[at].pos = pos; ++shared; widest = std::max(widest, s.size()); rows.clear(); std::vector<std::vector<u32>> d; usize from = 0; for (usize j = 0; j < s.size(); ++j) { for (const auto& x : rows) ensure(x.room != s[j], "duplicate seat"); asked = std::max(asked, most[j]); plain += most[j] == 0; d.push_back(read(s[j], next[j], most[j], from)); rows.push_back({s[j], from, d[j].size() + 1}); from += d[j].size() + 1; } return d;
    }
    void acceptSeats(std::span<const usize> kept) override { ensure(kept.size() == rows.size(), "as many answers as conversations"); for (usize j = 0; j < kept.size(); ++j) keep(rooms[rows[j].room], kept[j]); rows.clear(); pos = rooms[at].pos; }
    std::span<const float> again() override { ys[0].fill(0); ys[0][word(rooms[at].state)] = 9; ys[0][1 + word(rooms[at].state) % 63] = 8.5f; return ys[0]; } std::span<const float> logitsOf(usize i) const override { return ys[i]; }
    void look(const ProbeLevels&) override {} bool frame(Frame&) override { return false; } std::string device() const override { return "none"; } std::vector<float> wordVector(u32) const override { return {}; }
};
const Scenario draftedRooms{"Batched conversations that write drafts", [] {
    struct Asked { std::vector<u32> prompt; usize max; Sampling sampling; u32 eos; Thought thought; };
    const auto draws = [](u32 seed) { std::mt19937 r(seed); Asked a{words(seed, 5 + r() % 60), 1 + r() % 40, {}, static_cast<u32>(r() % 2 ? 1 + r() % 63 : 0), {}}; if (r() % 2) a.sampling = {.temp = 0.8f, .topP = 0.9f, .seed = seed}; if (r() % 4 == 0) { a.sampling.repeat = 1.1f; a.sampling.presence = 0.3f; } if (r() % 4 == 0) { a.thought.open = 60; a.thought.close = 61; a.thought.budget = 3; a.thought.begun = true; } return a; };
    const auto solo = [](const Asked& a) { DraftingRooms m(1); Session s(m, 0); std::vector<u32> o; const auto st = s.run(a.prompt, a.max, a.sampling, a.eos, nullptr, [&](u32 t) { o.push_back(t); return true; }, a.thought); return std::pair{o, std::string(st.stop)}; };
    given("answers that join and leave shared steps in any order", [&] {
        bool same = true, sound = true; usize accepted = 0, drafted = 0, shared = 0, lone = 0, count = 0;
        for (u32 seed = 0; seed < 150; ++seed) {
            struct One { Asked asked; std::vector<u32> said; std::unique_ptr<Session::Turn> turn; }; std::mt19937 r(seed); DraftingRooms m(4); Session s(m, 4); std::vector<std::unique_ptr<One>> live; u32 left = 8;
            while (left > 0 || !live.empty()) {
                if (left > 0 && live.size() < 4 && r() % 3 == 0) { auto x = std::make_unique<One>(); x->asked = draws(seed * 100 + left--); const auto& a = x->asked; x->turn = s.begin(a.prompt, a.max, a.sampling, a.eos, nullptr, [o = x.get()](u32 t) { o->said.push_back(t); return true; }, a.thought); x->turn->plain = r() % 5 == 0; live.push_back(std::move(x)); }
                std::vector<Session::Turn*> group; for (const auto& x : live) if (x->turn->writing) group.push_back(x->turn.get()); std::ranges::shuffle(group, r); if (group.size() > 1 && r() % 4 == 0) group.resize(1 + r() % group.size());
                if (!group.empty() && r() % 4 != 0) { const auto on = s.goBatch(group); for (usize i = 0; i < group.size(); ++i) same &= on[i] == !group[i]->over; } else if (!live.empty()) { s.go(*live[r() % live.size()]->turn); ++lone; }
                std::erase_if(live, [&](const auto& x) { if (!x->turn->over) return false; const auto good = solo(x->asked); same &= x->said == good.first && x->turn->stats.stop == good.second && x->turn->stats.gen == x->said.size(); accepted += x->turn->stats.accepted; drafted += x->turn->stats.drafted; ++count; return true; });
            }
            sound &= m.sound; shared += m.shared;
        }
        then("each one is what it would be alone, word by word and without drafts", [&] { expect(same && sound && count == 1200, std::format("{} answers", count)); });
        then("drafts were kept and refused, alone and together", [&] { expect(accepted > 500 && drafted > accepted + 100 && shared > 1000 && lone > 1000, std::format("{} of {} drafts, {} shared steps, {} others", accepted, drafted, shared, lone)); });
    });
    given("four requests on a server, one of them without drafts", [&] {
        DraftingRooms* m = nullptr; Host host([&m] { auto r = std::make_unique<DraftingRooms>(4); m = r.get(); return r; }, 3); host.ready(); std::array<std::vector<u32>, 4> told; std::atomic<usize> over = 0, kept = 0, bare = 0; host.soon([&](Model&) { while (host.waiting() < 4) std::this_thread::yield(); });
        for (u32 i = 0; i < 4; ++i) { Job j; j.prompt = words(700 + i, 20 + i); j.max = 60; j.plain = i == 2; j.token = [&told, i](u32 t) { told[i].push_back(t); return true; }; j.done = [&, i](const Stats& st, const std::string& e) { if (i == 2) bare = st.drafted; else kept += st.accepted; if (e.empty()) ++over; }; host.submit(std::move(j)); }
        const bool ended = soon([&] { return over == 4; });
        then("they share steps, and the words are the same", [&] { bool same = ended && m->sound; for (u32 i = 0; i < 4; ++i) same &= told[i] == solo({words(700 + i, 20 + i), 60, {}, ~0u, {}}).first; expect(same, "the same words"); expect(m->widest == 4 && m->asked == 3 && m->plain > 0 && kept > 0 && bare == 0, std::format("{} together, {} drafts asked, {} kept, {} without", m->widest, m->asked, kept.load(), bare.load())); });
    });
    given("two answers that reach the end of the context", [&] {
        DraftingRooms m(2); Session s(m, 4); std::array<std::vector<u32>, 2> said; std::vector<std::unique_ptr<Session::Turn>> t; for (usize i = 0; i < 2; ++i) { t.push_back(s.begin(words(800 + static_cast<u32>(i), 480 - 20 * i), 400, {}, ~0u, nullptr, [&said, i](u32 w) { said[i].push_back(w); return true; })); while (!t[i]->writing) s.go(*t[i]); }
        std::vector<Session::Turn*> live{t[0].get(), t[1].get()}; while (!live.empty()) { const auto on = s.goBatch(live); std::vector<Session::Turn*> next; for (usize i = 0; i < live.size(); ++i) if (on[i]) next.push_back(live[i]); live = std::move(next); }
        then("they stop there, without a word too many", [&] { expect(m.sound && t[0]->stats.stop == "length" && t[1]->stats.stop == "length" && m.rooms[t[0]->seat].pos <= 512 && m.rooms[t[1]->seat].pos <= 512, "length"); const auto good = solo({words(800, 480), 400, {}, ~0u, {}}).first; expect(said[0].size() >= 26 && said[0].size() <= good.size() && std::equal(said[0].begin(), said[0].end(), good.begin()), std::format("{} words, {} alone", said[0].size(), good.size())); });
    });
}};

const Scenario stops{"Texts that stop the answer", [] {
    const auto told = [](std::vector<std::string> list, std::vector<std::string> pieces) { Stops s(std::move(list)); std::string out; for (auto& p : pieces) { out += s.push(std::move(p)); out += '|'; } out += s.rest(); return std::pair{out, s.hit()}; };
    given("a stop text cut between several pieces", [&] {
        then("nothing of it is sent, nor anything after it", [&] { const auto [out, hit] = told({"</end>"}, {"yes </", "en", "d> no", "more"}); expect(out == "yes ||||", out); expect(hit == "</end>", "which one"); });
        then("the first one in the text wins", [&] { const auto [out, hit] = told({"two", "one"}, {"a one two"}); expect(out == "a |" && hit == "one", out); });
    });
    given("a text that only begins like it", [&] { then("everything is sent in the end", [&] { const auto [out, hit] = told({"</end>"}, {"a </e", "h", " </"}); expect(out == "a |</eh| |</", out); expect(!hit, "no stop"); }); });
    given("no stop text", [&] { then("each piece goes through untouched", [&] { expect(told({""}, {"a", "b"}).first == "a|b|", "untouched"); }); });
}};

const Scenario choice{"Choice of the next token", [] {
    given("five tokens with their scores", [&] {
        const std::vector<float> l{1, 5, 4.9f, 4.8f, 0}; const auto seen = [&](const Sampling& s) { std::set<u32> all; Rng r(3); for (int i = 0; i < 400; ++i) all.insert(sample(l, s, r)); return all; };
        then("a seed gives the same draws each time, and its neighbour others", [&] { const auto draws = [&](u64 seed) { std::vector<u32> v; Rng r(seed); for (int i = 0; i < 40; ++i) v.push_back(sample(l, {1}, r)); return v; }; std::set<std::vector<u32>> all; for (u64 s = 0; s < 16; ++s) { all.insert(draws(s)); expect(draws(s) == draws(s), "the same"); } expect(all.size() == 16, std::to_string(all.size()) + " sequences for 16 seeds"); });
        then("top_k keeps the best ones only", [&] { expect(seen({1, 1, 0, 1, 1}) == std::set<u32>{1}, "one"); expect(seen({1, 1, 0, 1, 2}) == std::set<u32>{1, 2}, "two"); expect(seen({1, 1, 0, 1, 0}).size() >= 4, "no limit"); });
        then("the penalties weigh on what was said, and on nothing else", [&] {
            const auto after = [&](const Sampling& s, std::vector<u32> said) { Said c(s, {}); for (const u32 t : said) c.add(t); auto w = l; c.weigh(w); return w; }; const auto a = after({.repeat = 2}, {1, 1}), b = after({.presence = 1, .frequency = 0.5f}, {1, 1, 2});
            expect(a[1] == 2.5f && a[2] == 4.9f, "repeat counts a token once"); expect(b[1] == 3 && std::abs(b[2] - 3.4f) < 1e-5f && b[3] == 4.8f, "presence and frequency"); std::vector<u32> far{1}; far.insert(far.end(), 64, 4); expect(after({.repeat = 2}, far)[1] == 5, "repeat forgets after 64 tokens");
        });
    });
    given("a budget of three tokens of reasoning", [&] {
        Said c({}, {{}, THINK, THINK_END, 3});
        then("the end of the reasoning is imposed at the third one, and never outside of it", [&] { c.add(100); expect(!c.forced(), "not thinking yet"); c.add(THINK); for (int i = 0; i < 2; ++i) c.add(100); expect(!c.forced(), "two"); c.add(100); expect(c.forced() == THINK_END, "three"); c.add(THINK_END); for (int i = 0; i < 9; ++i) c.add(100); expect(!c.forced(), "the answer is free"); c.add(THINK); expect(c.forced() == THINK_END, "the budget is for the whole answer"); });
    });
}};

const Scenario probes{"Levels of the probes", [] {
    given("the text the page sends", [&] {
        then("each name switches its level on", [&] { const auto v = levelsOf("routes,timings,units=8,latent=20"); expect(v.routes && v.timings && !v.norms && !v.lens, "switches"); expect(v.units == 8 && v.latent == 20 && v.gdp == -1, "blocks"); });
        then("an empty text switches everything off", [&] { expect(!levelsOf("").any(), "nothing is watched"); });
        then("an unknown name or number is refused", [&] { expect(throws([] { levelsOf("weights"); }), "name"); expect(throws([] { levelsOf("latent=x"); }), "number"); expect(throws([] { levelsOf("latent=99999"); }), "too long"); });
    });
}};

const Scenario pca{"Projection of the states", [] {
    given("states spread along three known directions, one much more than the others", [&] {
        Pca p(64, 200); std::vector<float> x(64); u32 r = 1; const auto next = [&] { r = r * 1664525u + 1013904223u; return static_cast<float>(r >> 8) / (1 << 23) - 1; };
        for (int i = 0; i < 200; ++i) { std::ranges::fill(x, 3.f); x[5] += 10 * next(); x[20] += 4 * next(); x[40] += 2 * next(); x[63] += .1f * next(); p.add(x); }
        p.refine(20);
        then("the axes find them, from the widest to the narrowest", [&] { expect(std::abs(p.axis(0)[5]) > .99f, "first axis"); expect(std::abs(p.axis(1)[20]) > .99f, "second axis"); expect(std::abs(p.axis(2)[40]) > .99f, "third axis"); const auto s = p.shares(); expect(s[0] > s[1] && s[1] > s[2] && s[3] > .99f, "shares of the spread"); });
        then("the points are centred", [&] { const auto v = p.points(); double m = 0; for (usize i = 0; i < p.size(); ++i) m += v[i * 3]; expect(std::abs(m / static_cast<double>(p.size())) < 1e-3, "mean on the first axis"); });
        when("the basis is frozen and other states come", [&] {
            const std::vector<float> before(p.axis(0).begin(), p.axis(0).end()); p.freeze(true); for (int i = 0; i < 100; ++i) { std::ranges::fill(x, 0.f); x[33] = 50 * next(); p.add(x); } p.refine(5);
            then("the axes do not move, and the share they show falls", [&] { expect(std::ranges::equal(before, p.axis(0)), "same axis"); expect(p.shares()[3] < .5f, "the figure tells that the basis is no longer the best"); });
        });
    });
    given("a single state", [&] { Pca p(16, 4); p.add(std::vector<float>(16, 1.f)); p.refine(); then("nothing breaks", [&] { expect(p.points().size() == 3 && std::isfinite(p.points()[0]), "one finite point"); }); });
}};

const Scenario recording{"Recording of the routes", [] {
    given("a recording of two layers and one token", [&] {
        const auto path = (std::filesystem::temp_directory_path() / "halo-routes-test.jsonl").string(); { RouteRecording r(path, 2); const std::array<u32, 3> x{7, 300, 12}; const std::array<float, 3> w{.2f, .5f, .3f}; r.lookup(.25, 41, 1, x, w); }
        std::ifstream f(path, std::ios::binary); std::string head, line, rest; std::getline(f, head); std::getline(f, line); std::getline(f, rest); f.close(); std::filesystem::remove(path);
        then("the first line describes the model in the localmind.routes format", [&] { const auto j = parseJson(head); expect(*j["format"].str() == "localmind.routes" && j["version"].natural() == 1u, "format"); expect(j["model"]["layers"].natural() == 2u && j["usage"].array()->size() == 1024, "model"); expect(j["cache"]["slots"].natural() == 0u, "no cache"); });
        then("the token gives its position, its layer and its experts from the best to the worst, nothing else", [&] { const auto j = parseJson(line); expect(dump(j) == R"({"e":"lookup","t":0.25,"p":41,"l":1,"x":[300,12,7],"h":[]})", line); expect(rest.empty(), "one line per token and layer"); });
    });
}};

const Scenario meaning{"Study of meaning", [] {
    given("states where the analogies hold at one block and are noise at the other", [&] {
        u64 r = 88172645463325252ull; const auto noise = [&] { std::vector<float> v(Sense::D); for (auto& x : v) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; x = static_cast<float>(r >> 40) / (1 << 23) - 1; } return v; };
        const usize n = Sense::words().size(); std::vector<std::vector<float>> h; for (usize w = 0; w < n; ++w) h.push_back(noise()); std::vector<bool> known(n); std::vector<usize> made; for (usize a = 0; a < Sense::AXES; ++a) { const auto u = noise(); for (usize k = 0; k < 20; ++k) for (usize i = 0; i < Sense::D; ++i) h[Sense::ofAxis(a)[k]][i] += (k < 10 ? -1.f : 1.f) * u[i]; }
        for (usize q = 0; q < Sense::COUNT; ++q) { const auto& x = Sense::of(q); for (usize k = 0; k < 3; ++k) known[x[k]] = true; if (known[x[3]]) continue; known[x[3]] = true; made.push_back(q); for (usize i = 0; i < Sense::D; ++i) h[x[3]][i] = h[x[0]][i] - h[x[1]][i] + h[x[2]][i]; }
        Sense s(3, 1, {1, 2, 3}, std::vector<float>(Sense::D, 1.f)); std::vector<std::vector<float>> style; for (usize k = 0; k < Sense::STYLES; ++k) style.push_back(noise()); for (usize i = 0; i < Sense::count(); ++i) { std::vector<float> path, flows(3 * Sense::D); for (usize b = 0; b < 3; ++b) { const auto e = noise(); const auto& x = b == 1 && i < n ? h[i] : e; path.insert(path.end(), e.begin(), e.end()); path.insert(path.end(), x.begin(), x.end()); } if (i >= n) { const usize p = i - n; const auto e = noise(); for (usize k = 0; k < Sense::D; ++k) flows[k] = (p % 8 < 4 ? 1.f : -1.f) * style[p / 8][k] + e[k]; } s.take(i, path, flows); } s.conclude();
        then("they are found where they are, and nowhere else", [&] { bool all = true; for (const usize q : made) all &= s.rank(q, 1) == 1; expect(all && made.size() > 40, "exact analogies come first"); expect(s.bestAnalogies() == 1 && s.hits(0) < 10 && s.hits(2) < 10, "noise gives almost nothing"); });
        then("the axes are reliable only where they mean something", [&] { for (usize a = 0; a < Sense::AXES; ++a) { usize kept = 0; for (const auto w : Sense::ofAxis(a)) kept += std::ranges::none_of(made, [&](usize q) { return Sense::of(q)[3] == w; }); /* the others were replaced by the result of an analogy */ expect(s.trust(a, 1) >= static_cast<float>(kept) / 20 - .001f && s.trust(a, 0) < .85f, std::format("words judged by an axis built without them: {} of 20 on the axis, {} and {}", kept, s.trust(a, 1), s.trust(a, 0))); } expect(s.bestCompass() == 1, "best block"); const auto low = s.needle(1, h[Sense::ofAxis(0)[0]].data()), high = s.needle(1, h[Sense::ofAxis(0)[10]].data()); expect(low[0] < 0 && high[0] > 0, "sides of the needle"); });
        then("the galaxy draws the four words of an analogy at their true distances, and finds the expected one among all", [&] {
            Galaxy g(1, {"alpha", "omega"}); u64 r = 9; for (usize i = 0; i < g.count(); ++i) { std::vector<float> x(Galaxy::D); for (auto& v : x) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; v = static_cast<float>(r >> 40) / (1 << 23) - 1; } g.take(i, x); } g.conclude();
            const usize q = made[0]; const auto& x = Sense::of(q); const auto v = g.shot(Galaxy::Flight, q, &s); const auto& o = v.data; const float k = v.view.scale; bool ok = o[2] == 5; const auto far = [&](usize a, usize b) { double d = 0; for (usize i = 1; i < 4; ++i) { const double e = (o[3 + a * 5 + i] - o[3 + b * 5 + i]) * k; d += e * e; } return std::sqrt(d); };
            const auto real = [&](auto&& f) { double d = 0; for (usize i = 0; i < Sense::D; ++i) { const double e = f(i); d += e * e; } return std::sqrt(d); }; const auto w = static_cast<usize>(o[3 + 4 * 5]); const auto &a = h[x[0]], &b = h[x[1]], &c = h[x[2]], &d = h[w];
            ok &= std::abs(far(0, 1) - real([&](usize i) { return a[i] - b[i]; })) < .05; ok &= std::abs(far(2, 4) - real([&](usize i) { return c[i] - d[i]; })) < .05; ok &= std::abs(far(3, 4) - real([&](usize i) { return a[i] - b[i] + c[i] - d[i]; })) < .05; expect(ok, "distances"); expect(o[1] == 1 && g.rank(s, q) == 1, "rank of the expected word"); expect(o.size() == 3 + 25 + 16 + g.count() * 4, "one point per word");
            expect(g.shot(Galaxy::Overview, 0, nullptr).data[2] == 0 && g.shot(Galaxy::Shape, 1, nullptr).data[0] > 0, "the other views"); bool refused = false; try { g.shot(Galaxy::Shape, 99, nullptr); } catch (const std::exception&) { refused = true; } expect(refused, "no such view"); auto order = g.order(); std::ranges::sort(order); expect(order.size() == g.count() && order.back() == g.count() - 1 && std::ranges::adjacent_find(order) == order.end(), "each word is read once");
        });
        then("a strength of one adds four tenths of the size of the state", [&] { const std::array<float, 4> one{1, 0, 0, 0}, none{}; const auto v = s.steering(one), z = s.steering(none); double a = 0, along = 0, size = 0; for (usize i = 0; i < v.size(); ++i) a += static_cast<double>(v[i]) * v[i]; for (usize i = 0; i < Sense::D; ++i) { along += static_cast<double>(v[i]) * style[0][i]; size += static_cast<double>(style[0][i]) * style[0][i]; } expect(along / std::sqrt(a * size) > .8, "direction of the style"); expect(std::sqrt(a) > .35 * std::sqrt(size) && std::sqrt(a) < .7 * std::sqrt(size), "size"); expect(std::ranges::all_of(z, [](float x) { return x == 0; }), "nothing at zero"); });
    });
    given("a four-stream model of width 2560", [&] {
        constexpr usize D = 2560, S = 4; u64 r = 42424242ull; const auto noise = [&] { std::vector<float> v(D); for (auto& x : v) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; x = static_cast<float>(r >> 40) / (1 << 23) - 1; } return v; };
        Sense s(3, 1, {0.25f, 0.25f, 0.25f, 0.25f}, std::vector<float>(D, 1.f));
        for (usize i = 0; i < Sense::count(); ++i) { std::vector<float> path(7 * D); for (usize k = 0; k < 7; ++k) { const auto v = noise(); std::ranges::copy(v, path.begin() + static_cast<std::ptrdiff_t>(k * D)); } std::vector<float> flows(S * D); for (usize k = 0; k < S; ++k) { const auto v = noise(); std::ranges::copy(v, flows.begin() + static_cast<std::ptrdiff_t>(k * D)); } s.take(i, path, flows); }
        s.conclude(); Galaxy g(1, {"alpha", "omega"}, false, D); for (usize i = 0; i < g.count(); ++i) g.take(i, noise()); g.conclude();
        then("study, steering and galaxy accept the shape", [&] { expect(s.width() == D && s.streams() == S && s.steering(std::array<float, 4>{1, 0, 0, 0}).size() == S * D, "sense width and streams"); expect(g.width() == D && g.shot(Galaxy::Flight, 0, &s).data.size() == 3 + 25 + 16 + g.count() * 4, "galaxy width"); });
    });
}};

const Scenario districts{"The kinds of text and the experts", [] {
    given("two layers where some experts serve one kind of text only", [&] {
        const auto made = [](bool honest) { Districts d(2); for (usize i = 0; i < Districts::texts(); ++i) { const usize kind = i < Districts::COUNT ? i : honest ? i - Districts::COUNT : (i + 1) % Districts::COUNT; std::vector<u32> e; std::vector<float> w; for (usize l = 0; l < 2; ++l) for (usize t = 0; t < 9; ++t) for (usize k = 0; k < 10; ++k) { e.push_back(static_cast<u32>(k < 5 ? kind * 20 + (t * 5 + k) % 20 : 200 + (t * 7 + k + i) % 40)); w.push_back(.1f); } d.take(i, 9, e, w); } d.conclude(); return d; }; const auto d = made(true), no = made(false);
        then("each of these experts goes to its kind, and the second texts confirm it", [&] { const auto& s = d.shares(); const usize n = 2 * Districts::EXPERTS; expect(s.size() == Districts::COUNT * n, "one share per kind and expert"); bool ok = true; for (usize e = 0; e < n; ++e) { double t = 0; for (usize q = 0; q < Districts::COUNT; ++q) t += s[q * n + e]; ok &= std::abs(t - 1) < 1e-4; } expect(ok, "the shares add up to one"); expect(s[2 * n + 45] > .5f && s[2 * n + Districts::EXPERTS + 45] > .5f, "expert 45 belongs to the third kind, in both layers"); expect(s[2 * n + 400] < .2f, "an expert never used belongs to nobody"); expect(d.named() == Districts::COUNT && d.holds() > .9f, "all recognised"); });
        then("second texts that disagree are said so", [&] { expect(no.named() == 0 && no.holds() < .2f, "nothing is recognised"); });
        then("incomplete routes are refused", [&] { expect(throws([] { Districts x(2); x.take(0, 9, std::vector<u32>(10), std::vector<float>(10)); }), "too short"); });
    });
}};

const Scenario roads{"Two texts that leave the same place", [] {
    // 12 and 9 words, 3 writes, 32 numbers: chance alone, then two groups that part at the last write
    const auto made = [](float apart, u32 seed = 7) { std::mt19937 r(seed); std::normal_distribution<float> n; std::vector<float> s; for (usize i = 0; i < 21; ++i) for (usize w = 0; w < 3; ++w) { std::vector<float> x(32); double l = 0; for (usize k = 0; k < 32; ++k) { x[k] = n(r) + (w == 2 && k == 5 ? (i < 12 ? apart : -apart) : 0.f); l += x[k] * x[k]; } for (const float v : x) s.push_back(v / static_cast<float>(std::sqrt(l))); } return s; };
    given("two groups of words that part at the last write only", [&] {
        const auto states = made(6); const auto p = part(states, 32, 3, 12, 9);
        then("only the last write leaves chance", [&] { expect(p.gap[2] > p.high[2] && p.right[2] == 1.f, "all on their own side"); expect(p.gap[0] < p.high[0] * 1.2f && p.right[0] < .8f, "nothing before"); });
        then("the first road is above zero, the second one below", [&] { bool ok = true; for (usize i = 0; i < 21; ++i) ok &= (p.along[2 * 21 + i] > 0) == (i < 12); expect(ok, "sides"); });
        then("the place of a word is computed without it, nor its twin", [&] { // by hand, for the first word of the first road and the last write; its twin is word 12
            std::vector<double> ma(32), mb(32); for (usize i = 1; i < 21; ++i) if (i != 12) for (usize k = 0; k < 32; ++k) (i < 12 ? ma : mb)[k] += states[(i * 3 + 2) * 32 + k] / (i < 12 ? 11. : 8.); double d = 0, s = 0; for (usize k = 0; k < 32; ++k) { const double v = ma[k] - mb[k]; d += v * v; s += (states[2 * 32 + k] - (ma[k] + mb[k]) / 2) * v; } expect(std::abs(s / std::sqrt(d) - p.along[2 * 21]) < 1e-4, std::format("{:.5f} by hand, {:.5f}", s / std::sqrt(d), p.along[2 * 21]));
        });
    });
    given("words drawn from one group", [&] {
        usize out = 0; bool band = true; for (u32 seed = 0; seed < 100; ++seed) { const auto p = part(made(0, seed), 32, 3, 12, 9, 200); for (usize w = 0; w < 3; ++w) { out += p.gap[w] > p.high[w]; band &= p.low[w] < p.mid[w] && p.mid[w] < p.high[w]; } }
        then("the gap leaves the band about once in twenty, as it should", [&] { expect(out >= 5 && out <= 27, std::to_string(out) + " writes out of 300"); expect(band, "the band of chance"); });
        then("two roads that meet again are drawn at the same place", [&] {
            const auto one = made(0); constexpr usize S = 32 * 3; std::vector<float> both(one.begin(), one.begin() + 10 * S); both.insert(both.end(), one.begin(), one.begin() + 10 * S); std::mt19937 r(5); std::normal_distribution<float> small(0, 0.01f); for (float& x : both) x += small(r);
            const auto p = part(both, 32, 3, 10, 10); for (usize w = 0; w < 3; ++w) { float first = 0, second = 0; for (usize i = 0; i < 10; ++i) { first += p.along[w * 20 + i] / 10; second += p.along[w * 20 + 10 + i] / 10; } expect(std::abs(first - second) < 0.05f, "the same place"); expect(p.gap[w] < p.low[w], "closer than chance"); expect(p.right[w] > 0.2f && p.right[w] < 0.8f, "no side"); }
        });
        then("too few words are refused", [&] { expect(throws([&] { part(made(0), 32, 3, 2, 19); }), "two words"); });
    });
}};

const Scenario lab{"The language of an answer", [] {
    given("short sentences in six languages", [&] {
        const std::pair<const char*, int> said[] = {{"Le code est 4172.", 0}, {"Der Code lautet 8365.", 1}, {"El código es 5914.", 2}, {"Il codice è 2703.", 3}, {"O código é 7604.", 4}, {"The code is 6237.", 5}, {"4172", -1}, {"", -1}};
        then("each one is told, and a bare number is not", [&] { for (const auto& [s, k] : said) expect(tongueOf(s) == k, s); });
    });
}};

/// Keeps what the page would receive.
struct Page {
    std::mutex m; std::vector<app::Steps> steps; std::vector<app::Text> texts; std::vector<std::string> events; std::vector<app::Cloud> clouds; std::vector<app::Paths> walks; std::vector<app::Thoughts> thoughts; std::vector<std::chrono::steady_clock::time_point> times; usize late = 0, ended = 0; std::string said;
    app::Pages pages() { const auto mark = [this] { times.push_back(std::chrono::steady_clock::now()); }; return {.status = [=, this](const std::string& s) { const std::scoped_lock l(m); mark(); said = s; }, .event = [=, this](const std::string& e) { const std::scoped_lock l(m); mark(); events.push_back(e); if (e.contains("\"kind\":\"start\"")) late = std::max(late, texts.size()); if (e.contains("\"kind\":\"done\"")) ended = texts.size(); }, .text = [=, this](const app::Text& t) { const std::scoped_lock l(m); mark(); texts.push_back(t); }, .steps = [=, this](const app::Steps& s) { const std::scoped_lock l(m); mark(); steps.push_back(s); }, .cloud = [=, this](const app::Cloud& c) { const std::scoped_lock l(m); mark(); clouds.push_back(c); }, .paths = [=, this](const app::Paths& p) { const std::scoped_lock l(m); mark(); walks.push_back(p); }, .thoughts = [=, this](const app::Thoughts& t) { const std::scoped_lock l(m); mark(); thoughts.push_back(t); }}; }
    bool studied(const std::string& kind = "study") { const std::scoped_lock l(m); return std::ranges::any_of(events, [&](const std::string& e) { return e.contains("\"" + kind + "\"") && e.contains("\"over\":true"); }); }
    /// The end of the answer may come before its last measurements: wait until nothing more is sent.
    bool quiet() { const std::scoped_lock l(m); return !times.empty() && std::chrono::steady_clock::now() - times.back() > std::chrono::milliseconds(250); }
    bool over() { const std::scoped_lock l(m); return std::ranges::any_of(events, [](const std::string& e) { return e.contains("\"kind\":\"done\""); }); }
};

const Scenario feed{"From the engine to the page", [] {
    given("a simulated engine and a page that asks for every level", [&] {
        Page page; Feed* to = nullptr; Demo demo(.2, [&](const Job& j, u64 n) { if (to) to->begins(j, n); }); Feed f(demo, [&](u32 i) { return std::pair{demo.word(i), i < 2}; }, "."); to = &f; const auto c = f.calls(); expect(c.look("routes,norms,timings,words,choices,units=8,state=0,indexer=3,latent=20,path,attention=3").empty(), "levels accepted"); f.open(page.pages()); expect(parseJson(c.sky())["ids"].array()->size() > 100, "the words of the common basis"); expect(c.study().empty() && soon([&] { return page.studied(); }), "the study ends"); const auto starry = c.stars(255); expect(starry.empty() && soon([&] { return page.studied("stars"); }), "the words of the galaxy are read"); c.shot(0, 0); const auto sense = parseJson(c.sense()); const auto run = c.send(R"({"messages":[{"role":"user","content":"Bonjour à tous"}]})"); const bool over = soon([&] { return page.over(); }) && soon([&] { return page.quiet(); }); f.close();
        then("the answer comes whole, each piece with the position of its token", [&] { expect(over && run == "1", "one run, finished"); std::string s; std::vector<u32> at; for (const auto& t : page.texts) { for (const auto& p : t.pieces) s += p; at.insert(at.end(), t.positions.begin(), t.positions.end()); } expect(s.starts_with("This is") && s.contains("five hundred and twelve. The paths"), "the whole text"); expect(std::ranges::is_sorted(at) && !at.empty() && at.front() == 4, "positions after a prompt of four tokens"); });
        then("every token read appears once, in order, with all its measurements", [&] { u32 next = 0; bool ok = true; for (const auto& s : page.steps) { const usize n = s.head[4]; ok &= s.tokens.size() == n * 3 && s.experts.size() == n * 280 && s.weights.size() == n * 280 && s.norms.size() == n * 160 && s.steps.size() == s.head[5] * 9 && s.times.size() == s.head[5] * s.stages.size(); for (usize k = 0; k < n; ++k) ok &= s.tokens[k * 3] == 1 && s.tokens[k * 3 + 1] == next++; } expect(ok, "sizes and positions"); expect(page.steps.back().head[1] == 0, "nothing lost"); });
        then("each token has the ten likeliest words to follow it, and each refused guess its word", [&] { bool ok = true; usize count = 0, no = 0; for (const auto& s : page.steps) { const usize n = s.choiceTokens.size() / 2; count += n; ok &= s.choiceIds.size() == n * 10 && s.choiceValues.size() == n * 10 && s.refused.size() % 3 == 0; for (usize k = 0; k < n; ++k) for (usize w = 0; w < 10; ++w) ok &= std::count(s.choiceIds.begin() + static_cast<std::ptrdiff_t>(k * 10), s.choiceIds.begin() + static_cast<std::ptrdiff_t>(k * 10 + 10), s.choiceIds[k * 10 + w]) == 1 && s.choiceValues[k * 10 + w] <= 0 && (w == 0 || s.choiceValues[k * 10 + w] <= s.choiceValues[k * 10 + w - 1]); for (usize q = 0; q < s.refused.size(); q += 3, ++no) ok &= s.refused[q] < s.head[5] && s.refused[q + 1] >= s.steps[s.refused[q] * 9 + 3]; } expect(ok, "sizes, order and places"); expect(count > 60 && no > 0, "choices and refusals"); });
        then("the page knows the number of the answer before its first word, and its end after the last", [&] { expect(page.late == 0, std::to_string(page.late) + " pieces of text came before the start"); expect(page.ended > 0 && page.ended == page.texts.size(), "the end comes last"); });
        then("the experts are sorted by weight", [&] { bool ok = true; for (const auto& s : page.steps) for (usize i = 0; i < s.weights.size(); i += 10) ok &= std::is_sorted(s.weights.begin() + static_cast<std::ptrdiff_t>(i), s.weights.begin() + static_cast<std::ptrdiff_t>(i + 10), std::greater{}); expect(ok, "decreasing weights"); });
        then("the cloud holds the tokens read, and says what it shows", [&] { const auto& c = page.clouds.back(); expect(c.points.size() == c.tokens.size() && c.points.size() > 60, "one point per token"); expect(c.shares.size() == 4 && c.shares[3] > 0 && c.shares[3] <= 1.001f && c.head[1] == 20, "shares and block"); });
        then("the state of the model comes in the view the page shows, with the closest words", [&] { expect(!page.thoughts.empty(), "thoughts"); const auto& t = page.thoughts.back(); expect(t.head.size() == 3 && t.head[2] == 0 && t.points.size() % 3 == 0 && t.points.size() <= 120 && t.nearest.size() == 5 && t.closeness[0] >= t.closeness[4], "one trail, five words"); });
        then("each step brings the path of its watched token, in every space", [&] { usize count = 0; bool ok = !page.walks.empty(), moved = false; for (const auto& p : page.walks) { const usize n = p.head[2], m = p.head[3]; count += n; ok &= p.head[1] == 40 && p.tokens.size() == n * 2 && p.comet.size() == n * 240 && p.own.size() == n * 240 && p.jumps.size() == n * 80 && p.goals.size() == n * 10 && p.places.size() == n * 30 && p.pulls.size() == n * 800 && p.needles.size() == n * 160 && p.field.size() == n * 80 && p.threadTokens.size() == m * 3 && p.sources.size() == m * 128 && p.threads.size() == m * 512; for (const float x : p.comet) moved |= x != 0; } usize steps = 0; for (const auto& s : page.steps) steps += s.head[5]; expect(ok && moved, "sizes"); expect(count == steps, "one path per step"); });
        then("the page can draw an analogy and steer, within reason", [&] { expect(starry.empty() && !c.galaxy().empty(), "the galaxy came"); const auto words = parseJson(c.galaxy())["words"].array()->size(); const auto v = c.shot(3, 0); expect(v.size() == 3 + 25 + 16 + words * 4 && v[3 + 15] == -1, "the computed point fourth"); expect(c.shot(3, 50).empty() && c.shot(9, 0).empty(), "out of range"); expect(c.steer({1, 0, 0, 0}).empty() && c.steer({0, 0, 0, 0}).empty(), "accepted"); expect(c.steer({1}).starts_with("error") && c.steer({99, 0, 0, 0}).starts_with("error"), "refused"); expect(sense["ranks"].array()->size() == 2000 && *sense["simulated"].boolean(), "the study says it is simulated"); });
        then("never more than thirty messages per second", [&] { usize most = 0; for (usize a = 0, b = 0; b < page.times.size(); ++b) { while (page.times[b] - page.times[a] >= std::chrono::seconds(1)) ++a; most = std::max(most, b - a + 1); } expect(most <= 31, std::to_string(most) + " messages in one second"); });
    });
    given("a page that wants another word, and the kinds of text", [&] {
        Page page; Feed* to = nullptr; Demo demo(.1, [&](const Job& j, u64 n) { if (to) to->begins(j, n); }); Feed f(demo, [&](u32 i) { return std::pair{demo.word(i), i < 2}; }, "."); to = &f; const auto c = f.calls(); c.look("routes,choices"); f.open(page.pages()); const auto r = c.send("{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}"); const bool over = soon([&] { return page.over(); }); const auto n = c.branch(1, 12, 500, 20); const auto busy = c.branch(1, 12, 500, 20); const bool taken = soon([&] { return page.studied("branch"); }); const auto wrong = c.domains(); const bool sorted = soon([&] { return page.studied("domains"); });
        then("the model goes on from there with this word, and says it", [&] { const std::scoped_lock l(page.m); expect(!r.starts_with("error") && over && n == "1" && taken, "one branch " + n); std::string s; for (const auto& e : page.events) if (e.contains("\"kind\":\"branch\"")) s += *parseJson(e)["text"].str(); expect(s.starts_with(demo.word(500)) && s.size() > demo.word(500).size() + 20, "its text: " + s); });
        then("one branch at a time, from a place still known", [&] { expect(busy.starts_with("error"), "already busy"); expect(c.branch(9, 1, 500, 20).starts_with("error") && c.branch(1, 0, 500, 20).starts_with("error") && c.branch(1, 99999, 500, 20).starts_with("error") && c.branch(1, 12, 500, 0).starts_with("error"), "unknown answer, before it, after it, nothing to write"); });
        then("the experts are placed once", [&] { expect(wrong.empty() && sorted && c.shares().size() == 6 * 28 * 512 && c.districts().contains("Cooking"), "shares and names"); expect(c.domains().empty(), "nothing to do the second time"); });
    });
    given("an engine that nobody reads", [&] {
        Demo demo(0); demo.look(levelsOf("timings")); std::atomic<bool> over = false; std::atomic<usize> told = 0; Job j; j.prompt = {1, 2, 3}; j.token = [&](u32) { ++told; return true; }; j.done = [&](const Stats&, const std::string&) { over = true; }; demo.submit(std::move(j)); const bool ended = soon([&] { return over.load(); });
        then("it finishes all the same, and counts the steps it dropped", [&] { expect(ended && told > 40, "the whole answer"); expect(demo.lost() > 0, "losses are counted"); });
    });
    given("a model that writes no draft, and a page that asks for two", [&] {
        /// The word that follows is the next number.
        struct Counter final : Model { Plan p; std::array<float, 8> y{}; Counter() { p.words = 8; p.blocks = 1; } const Plan& plan() const override { return p; } usize context() const override { return 64; } usize batch() const override { return 16; } void reset() override { pos = 0; } void snapshot(usize, std::optional<usize> at) override { if (at) pos = *at; } void look(const ProbeLevels&) override {} bool frame(Frame&) override { return false; } std::string device() const override { return "none"; } std::vector<float> wordVector(u32) const override { return {}; }
            std::span<const float> step(std::span<const u32> t, usize, Profile*) override { y.fill(0); y[(t.back() + 1) % 8] = 9; pos += t.size(); return y; } std::span<const float> again() override { return y; } std::span<const float> logitsOf(usize) const override { return y; } };
        Host host([] { return std::make_unique<Counter>(); }, 2); host.drafts(2); std::vector<u32> told; std::string error; std::atomic<bool> over = false; Job j; j.prompt = {1, 2, 3}; j.max = 4; j.sampling.temp = 0; j.token = [&](u32 t) { told.push_back(t); return true; }; j.done = [&](const Stats&, const std::string& e) { error = e; over = true; }; host.submit(std::move(j)); const bool ended = soon([&] { return over.load(); });
        then("it writes word by word, without an error", [&] { expect(ended && error.empty(), "no error"); expect(told == std::vector<u32>{4, 5, 6, 7}, "the numbers that follow"); });
    });
    given("a measurement that cannot be read", [&] {
        struct Broken final : Demo { bool frame(Frame&) override { throw std::runtime_error("no such row"); } }; Page page; Broken source; Feed f(source, [&](u32 i) { return std::pair{source.word(i), i < 2}; }, "."); f.open(page.pages()); const bool told = soon([&] { const std::scoped_lock l(page.m); return page.said.contains("no such row"); }); f.close();
        then("the program goes on, and the page says why", [&] { expect(told, "the reason in the state"); });
    });
    given("a request that is not a conversation", [&] {
        Demo demo; Feed f(demo, [&](u32 i) { return std::pair{demo.word(i), i < 2}; }, "."); const auto c = f.calls();
        then("the page receives the reason", [&] { expect(c.send("{").starts_with("error"), "malformed text"); expect(c.send("{}").starts_with("error"), "no message"); expect(c.look("rien").starts_with("error"), "unknown level"); });
    });
}};
}
