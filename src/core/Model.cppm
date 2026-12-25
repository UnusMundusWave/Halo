// Author: UnusMundusWave
//
// Halo — model: what every architecture gives to the rest of the program. The session, the API and the views only know this.
// A new model fills a Plan, computes a step, and says what its probes read: see docs/MODELS.md.
module;
#include <format>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module halo.model;
export import halo.probe;
import halo.util;

export namespace halo {

/// What writes in the state. A block holds one or two of them, and the word does not mean the same thing in every model: writes are what can be counted and compared.
enum class Part : u8 { Attention, Memory, Dense, Experts };
constexpr std::string_view name(Part p) { constexpr std::string_view n[] = {"attention", "memory", "dense", "experts"}; return n[static_cast<usize>(p)]; }
struct Write { usize block; Part part; };

/// The shape of a model, read in its file. Nothing in the views may assume another one.
struct Plan {
    std::string architecture, title; usize width = 0, words = 0, blocks = 0, context = 0, heads = 0, streams = 1, experts = 0, chosen = 0; std::vector<Write> writes;
    /// Points to read: the entry, then one after every write.
    usize points() const { return writes.size() + 1; }
    usize count(Part p) const { usize n = 0; for (const auto& w : writes) n += w.part == p; return n; }
    /// One letter per block: A attention, M memory, and + when something follows the mixer: d dense, x experts.
    std::string letters() const { std::string s; std::optional<usize> last; for (const auto& w : writes) { if (last != w.block && last) s += ' '; last = w.block; s += w.part == Part::Attention ? 'A' : w.part == Part::Memory ? 'M' : w.part == Part::Dense ? 'd' : 'x'; } return s; }
};

using Profile = std::map<std::string_view, double>; // µs per label

class Model {
public:
    static constexpr usize SNAPS = 4;
    usize pos = 0;
    /// Filter of the head, for the models that have one: with a value m, only the words within m of the best score need be exact.
    std::optional<float> margin;

    virtual ~Model() = default;
    virtual const Plan& plan() const = 0;
    /// Longest text, and most tokens per step.
    virtual usize context() const = 0;
    virtual usize batch() const = 0;

    virtual void reset() = 0;
    /// Advances by `tokens`. Gives the logits of the last `nlog` tokens (0 to 4); empty when the filter is on.
    virtual std::span<const float> step(std::span<const u32> tokens, usize nlog, Profile* prof = nullptr) = 0;
    /// The logits of the last token read, once more.
    virtual std::span<const float> again() = 0;
    /// Whole logits of position `i` of the last call.
    virtual std::span<const float> logitsOf(usize i) const = 0;
    /// Saves the state in a slot, right after `step`; or, with `restore` = position, brings it back.
    virtual void snapshot(usize k, std::optional<usize> restore) = 0;

    // --- drafts and filter: a model without them keeps these answers
    virtual usize drafts() const { return 0; }
    virtual std::vector<u32> spec(u32, usize, Profile* = nullptr) { fail("this model writes no draft"); }
    virtual void accept(std::span<const u32>, usize) { fail("this model writes no draft"); }
    virtual bool filtered() const { return false; }
    virtual std::optional<std::vector<std::pair<u32, float>>> candidates(usize) const { return {}; }
    virtual std::span<const float> logitsAt(usize i) { return logitsOf(i); }

    // --- probes
    /// Switches what is watched, between two steps. What a model does not have stays empty in the frames.
    virtual void look(const ProbeLevels& v) = 0;
    /// The oldest step not yet read, from any one thread.
    virtual bool frame(Frame& f) = 0;
    /// Same value: the same tokens leave the same state. 0: no steering.
    virtual u64 steering() const { return 0; }
    /// Row of the head: the direction of a word.
    virtual std::vector<float> wordVector(u32 id) const = 0;
};

} // namespace halo
