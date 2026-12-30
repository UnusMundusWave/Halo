// Author: UnusMundusWave
//
// Halo — models: the architecture named in the file decides who computes it. A new model adds one line here; docs/MODELS.md tells the rest.
module;
#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>
export module halo.models;
export import halo.model;
import halo.util;
import halo.gguf;
import halo.nano;
import halo.gpt2;
import halo.qwen;
import halo.muse;

export namespace halo {

/// What is asked of a model when it is opened; each one keeps what it has a use for.
struct Wanted { usize context = 32768, batch = 2048, layers = ~usize{0}; bool exact = false, head = true, drafts = true; std::string draft = {}; usize seats = 1; std::string eyes = {}; usize squares = 0; float sureness = 0.4f; };
using Progress = std::function<void(usize done, usize total)>;

inline std::unique_ptr<Model> openModel(Gguf g, const Wanted& w, const Progress& progress) {
    const auto name = g.text("general.architecture");
    ensure(w.eyes.empty() || name == "qwen4exp" || name == "nemochonk" || name == "muse-glimmer", "--mmproj: only Qwen3.8 Flash Next, NemoChonk Nano and Muse Glimmer read images here");
    if (name == "gpt2") return std::make_unique<Gpt2>(g, w.context);
    if (name == "qwen4exp") return std::make_unique<Qwen>(std::move(g), Qwen::Options{w.context, w.batch, w.layers, w.drafts ? w.draft : "", w.exact, w.seats, w.eyes, w.squares, w.sureness}, progress);
    if (name == "muse-glimmer") return std::make_unique<Muse>(std::move(g), Muse::Options{w.context, w.batch, w.layers, w.drafts ? w.draft : "", w.exact, w.seats, w.eyes, w.squares}, progress);
    ensure(name == "nemochonk", "Halo has no code for the architecture “{}”: gpt2, muse-glimmer, nemochonk or qwen4exp expected", name);
    return std::make_unique<Nano>(std::move(g), Opts{.ctx = w.context, .ub = w.batch, .mode = w.exact ? Mode::Exact : Mode::Q8, .layers = w.layers, .head = w.head, .mtp = w.drafts, .eyes = w.eyes, .squares = w.squares, .seats = w.seats}, progress);
}
/// Width of the state and size of the vocabulary: known before anything is loaded.
struct Size { usize width, words; };
inline Size sizeOf(const Gguf& g) { const auto& t = g.t("token_embd.weight"); return {t.cols(), t.rows()}; }

/// Row of the head: the direction of a word. A file without a head uses the words themselves for it.
inline std::vector<float> wordOf(const Gguf& g, u32 id) { return g.rows(g.t(g.has("output.weight") ? "output.weight" : "token_embd.weight"), id, 1); }

/// The units of a block, one direction of length 1 each: what a neuron writes in the state or, in a block with experts, what the router looks for before it calls one.
inline std::vector<float> patternsOf(const Gguf& g, usize block) {
    const usize D = sizeOf(g).width; const auto router = std::format("blk.{}.ffn_gate_inp.weight", block), down = std::format("blk.{}.ffn_down.weight", block); std::vector<float> o;
    if (g.has(router)) o = g.all(router); else if (g.has(down) && g.text("general.architecture") == "gpt2") { const auto w = g.all(down); const usize n = w.size() / D; o.resize(w.size()); for (usize r = 0; r < D; ++r) for (usize k = 0; k < n; ++k) o[k * D + r] = w[r * n + k]; }
    for (usize k = 0; k + D <= o.size(); k += D) { double s = 0; for (usize i = 0; i < D; ++i) s += static_cast<double>(o[k + i]) * o[k + i]; if (s > 0) for (usize i = 0; i < D; ++i) o[k + i] = static_cast<float>(o[k + i] / std::sqrt(s)); } return o;
}

/// How the answers of the API name the model.
inline std::string idOf(const Gguf& g) { const auto name = g.text("general.architecture"); return name == "gpt2" ? "gpt2" : name == "qwen4exp" ? "qwen3.8-flash-next" : name == "muse-glimmer" ? "muse-glimmer-1.5" : "mistral-5-nano"; }

} // namespace halo
