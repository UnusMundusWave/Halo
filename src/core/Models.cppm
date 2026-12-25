// Author: UnusMundusWave
//
// Halo — models: the architecture named in the file decides who computes it. A new model adds one line here; docs/MODELS.md tells the rest.
module;
#include <algorithm>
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
import halo.engine;
import halo.gpt2;
import halo.qwen;

export namespace halo {

/// What is asked of a model when it is opened; each one keeps what it has a use for.
struct Wanted { usize context = 32768, batch = 2048, layers = ~usize{0}; bool exact = false, head = true, drafts = true; };
using Progress = std::function<void(usize done, usize total)>;

inline std::unique_ptr<Model> openModel(Gguf g, const Wanted& w, const Progress& progress) {
    const auto name = g.text("general.architecture");
    if (name == "gpt2") return std::make_unique<Gpt2>(g, w.context);
    if (name == "qwen4exp") return std::make_unique<Qwen>(std::move(g), Qwen::Options{w.context, std::min<usize>(w.batch, 128), w.layers}, progress);
    ensure(name == "nemochonk", "Halo has no code for the architecture “{}”: gpt2, nemochonk or qwen4exp expected", name);
    return std::make_unique<Engine>(std::move(g), Opts{.ctx = w.context, .ub = w.batch, .mode = w.exact ? Mode::Exact : Mode::Q8, .layers = w.layers, .head = w.head, .mtp = w.drafts}, progress);
}
/// Width of the state and size of the vocabulary: known before anything is loaded.
struct Size { usize width, words; };
inline Size sizeOf(const Gguf& g) { const auto& t = g.t("token_embd.weight"); return {t.cols(), t.rows()}; }

/// Row of the head: the direction of a word. A file without a head uses the words themselves for it.
inline std::vector<float> wordOf(const Gguf& g, u32 id) { return g.rows(g.t(g.has("output.weight") ? "output.weight" : "token_embd.weight"), id, 1); }

/// How the answers of the API name the model.
inline std::string idOf(const Gguf& g) { const auto name = g.text("general.architecture"); return name == "gpt2" ? "gpt2" : name == "qwen4exp" ? "qwen3.8-flash-next" : "mistral-5-nano"; }

} // namespace halo
