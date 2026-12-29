// Author: UnusMundusWave
//
// Halo — source: what the interface needs of an engine, real or simulated.
module;
#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>
export module halo.source;
import halo.util;
import halo.tokenizer;
import halo.json;
import halo.engine;
import halo.host;
import halo.sense;
import halo.galaxy;
import halo.districts;

export namespace halo {

struct Description {
    bool simulated = false, ready = false; std::string model, device, formats, error; usize ctx = 0, drafts = 0, done = 0, total = 0; double gib = 0;
    std::vector<u32> kinds; // of each block: see Plan::kind
    usize width = 3072, words = 262144, experts = 512, chosen = 10, heads = 16, streams = 3, memoryHeads = 24, memoryLines = 64; Signs signs; std::string memory = "GDP"; std::string probes = "routes,norms,timings,words,choices,units,state,indexer,latent,path,attention,streams"; std::vector<u32> units; bool meaning = true, chats = true; // `meaning`: its directions can be studied and steered; `chats`: it answers, rather than only going on with a text
};

class Source {
public:
    virtual ~Source() = default;
    virtual Description describe() = 0;
    virtual bool frame(Frame& f) = 0;      // oldest step not read yet
    virtual u64 lost() = 0;                // steps that were not kept because nobody read them in time
    virtual void look(const ProbeLevels& v) = 0;
    virtual void drafts(usize n) = 0;
    virtual void submit(Job j) = 0;
    virtual std::vector<u32> encode(const Json& request) = 0; // chat template, then tokens
    virtual std::string word(u32 id) = 0;
    virtual u32 eos() = 0;
    virtual std::vector<u32> tokens(const std::string& text) = 0;   // of a plain text
    virtual std::vector<float> wordVector(u32 id) = 0;              // row of the output head: the logit of the word is its product with the state
    /// Learns what the directions of the states mean. Returns at once; the callbacks come from another thread and must be short.
    virtual void study(std::function<void(usize, usize)> progress, std::function<void(std::shared_ptr<const Sense>, const std::string& error)> done) = 0;
    /// Reads a few thousand words and keeps their states after `block`; same rules as `study`.
    virtual void stars(usize block, std::function<void(usize, usize)> progress, std::function<void(std::shared_ptr<const Galaxy>, const std::string& error)> done) = 0;
    /// Reads the texts of the domains; same rules.
    virtual void domains(std::function<void(usize, usize)> progress, std::function<void(std::shared_ptr<const Districts>, const std::string& error)> done) = 0;
    /// What tells the units of a block apart, one direction each: what a neuron writes, or what the router looks for before it calls an expert. Empty: this block has none.
    virtual std::vector<float> patterns(usize block) = 0;
    virtual void steer(usize block, std::vector<float> flows) = 0;  // [3][3072] added after a block; empty: nothing
    virtual void aim(usize block, std::vector<float> directions) = 0; // [3][3072]: what the attention probe of this block measures along
};

/// "routes,norms,timings,words,choices,units=8,state=0,indexer=3,latent=20"
inline ProbeLevels levelsOf(std::string_view s) {
    ProbeLevels v; while (!s.empty()) {
        const auto c = s.find(','); const auto x = s.substr(0, c); s = c == s.npos ? std::string_view{} : s.substr(c + 1); if (x.empty()) continue; const auto e = x.find('='); const auto k = x.substr(0, e); int n = 0; if (e != x.npos) { const std::string d(x.substr(e + 1)); ensure(!d.empty() && d.size() < 4 && std::ranges::all_of(d, [](char q) { return q >= '0' && q <= '9'; }), "block number: {}", d); n = std::stoi(d); }
        if (k == "routes") v.routes = true; else if (k == "norms") v.norms = true; else if (k == "timings") v.timings = true; else if (k == "words") v.lens = true; else if (k == "choices") v.choices = true; else if (k == "units") v.units = n; else if (k == "state") v.gdp = n; else if (k == "indexer") v.indexer = n; else if (k == "latent") v.latent = n; else if (k == "path") v.path = true; else if (k == "pushes") v.pushes = true; else if (k == "attention") v.threads = n; else if (k == "streams") v.flows = n; else fail("unknown probe: {}", k);
    } return v;
}

/// Writes the routes in the `localmind.routes` format, version 1: which experts, at which position. No text, no token id, no weight.
class RouteRecording {
public:
    static constexpr usize EXPERTS = 512, PER_TOKEN = 10;
    RouteRecording(const std::string& path, usize layers) : f_(path, std::ios::binary) {
        ensure(static_cast<bool>(f_), "cannot write {}", path); const auto none = [](const char* list) -> Json { return JsonObject{{"slots", 0}, {"used", 0}, {"drawn", 0}, {list, JsonArray{}}}; };
        line(JsonObject{{"format", "localmind.routes"}, {"version", 1}, {"model", JsonObject{{"layers", static_cast<u64>(layers)}, {"experts", static_cast<u64>(EXPERTS)}, {"expertsPerToken", static_cast<u64>(PER_TOKEN)}, {"expertBytes", 0}}}, {"cache", none("owners")}, {"arena", none("experts")}, {"usage", JsonArray(layers * EXPERTS, Json(0))}, {"prior", JsonArray{}}, {"extents", JsonArray{}}});
    }
    /// One token at one layer. The router's order is the decreasing weight.
    void lookup(double seconds, usize position, usize layer, std::span<const u32> experts, std::span<const float> weights) {
        std::vector<usize> o(experts.size()); std::iota(o.begin(), o.end(), usize{0}); std::ranges::stable_sort(o, std::greater{}, [&](usize i) { return weights[i]; }); JsonArray x; for (const usize i : o) x.push_back(static_cast<u64>(experts[i]));
        line(JsonObject{{"e", "lookup"}, {"t", std::round(seconds * 1e4) / 1e4}, {"p", static_cast<u64>(position)}, {"l", static_cast<u64>(layer)}, {"x", std::move(x)}, {"h", JsonArray{}}}); ++count_;
    }
    usize count() const { return count_; }
private:
    std::ofstream f_; usize count_ = 0;
    void line(Json j) { f_ << dump(j) << '\n'; }
};

} // namespace halo
