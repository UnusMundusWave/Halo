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
import halo.picture;

export namespace halo {

/// What writes in the state. A block holds one or two of them, and the word does not mean the same thing in every model: writes are what can be counted and compared.
enum class Part : u8 { Attention, Memory, Dense, Experts, Table };
constexpr std::string_view name(Part p) { constexpr std::string_view n[] = {"attention", "memory", "dense", "experts", "table"}; return n[static_cast<usize>(p)]; }
/// `row`: where `Frame::path` holds the state after it: two rows per block, then those of the writes that come on top.
struct Write { usize block; Part part; usize row; };

/// The shape of a model, read in its file. Nothing in the views may assume another one.
struct Plan {
    std::string architecture, title; usize width = 0, words = 0, blocks = 0, context = 0, heads = 0, streams = 1, experts = 0, chosen = 0, memoryHeads = 24, memoryLines = 64; std::vector<Write> writes;
    std::string memory = "memory"; // what its recurrent part is called
    std::string probes;       // the levels its probes can give, as `look` names them: a view that needs another one is not shown
    std::vector<u32> units;   // of each block: hidden units of its dense network, none if it has no such network
    /// Points to read: the entry, then one after every write.
    usize points() const { return writes.size() + 1; }
    usize count(Part p) const { usize n = 0; for (const auto& w : writes) n += w.part == p; return n; }
    /// What a block does: 0 memory and experts, 1 attention and experts, 2 memory and dense network, 3 memory alone, 4 attention and dense network, 5 attention alone.
    u32 kind(usize block) const { bool a = false, x = false, d = false; for (const auto& w : writes) if (w.block == block) { a |= w.part == Part::Attention; x |= w.part == Part::Experts; d |= w.part == Part::Dense; } return a ? x ? 1 : d ? 4 : 5 : x ? 0 : d ? 2 : 3; }
    /// A group of letters per block: t table, A attention, M memory, d dense, x experts.
    std::string letters() const { std::string s; std::optional<usize> last; for (const auto& w : writes) { if (last != w.block && last) s += ' '; last = w.block; s += w.part == Part::Attention ? 'A' : w.part == Part::Memory ? 'M' : w.part == Part::Dense ? 'd' : w.part == Part::Table ? 't' : 'x'; } return s; }
};

using Profile = std::map<std::string_view, double>; // µs per label

class Model {
public:
    static constexpr usize SNAPS = 4;
    usize pos = 0;
    /// For the models that have one: with a value m, only the words within m of the best score need be exact.
    std::optional<float> margin;

    virtual ~Model() = default;
    virtual const Plan& plan() const = 0;
    /// Longest text, and most tokens per step.
    virtual usize context() const = 0;
    virtual usize batch() const = 0;

    virtual void reset() = 0;
    /// Advances by `tokens`. Gives the logits of the last `nlog` tokens (0 to 4); empty when the filter is on.
    virtual std::span<const float> step(std::span<const u32> tokens, usize nlog, Profile* prof = nullptr) = 0;
    /// All that the next steps will read.
    virtual void expect(std::span<const u32>) {}
    /// For a model that sees: what turns an image into tokens. The tokens read must come from it, and the images stay held until they are read. Null: it reads text only.
    virtual Album* album() { return nullptr; }
    /// The logits of the last token read, once more.
    virtual std::span<const float> again() = 0;
    /// Whole logits of position `i` of the last call.
    virtual std::span<const float> logitsOf(usize i) const = 0;
    /// Saves the state in a slot, right after `step`; or, with `restore` = position, brings it back.
    virtual void snapshot(usize k, std::optional<usize> restore) = 0;
    /// Conversations kept side by side. `seat` says which one the next calls are about; the others stay as they are.
    virtual usize seats() const { return 1; }
    virtual void seat(usize) {}
    /// Copies here the snapshot `k` of another conversation, taken after `n` tokens, with all that goes with it.
    virtual void adopt(usize, usize, usize) { fail("this model keeps one conversation"); }
    virtual usize batchSeats() const { return 0; }
    virtual void stepSeats(std::span<const usize>, std::span<const u32>, Profile* = nullptr) { fail("this model decodes one conversation at a time"); }
    virtual bool sharedDrafts() const { return false; }
    virtual std::vector<std::vector<u32>> specSeats(std::span<const usize>, std::span<const u32>, std::span<const usize>, Profile* = nullptr) { fail("this model writes no draft for several conversations"); }
    virtual void acceptSeats(std::span<const usize>) { fail("this model writes no draft for several conversations"); }

    // --- drafts and filter: a model without them keeps these answers
    virtual usize drafts() const { return 0; }
    /// May write fewer drafts than asked.
    virtual bool paced() const { return false; }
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
    /// Number of the last step shown to the reader, on the thread of the steps; and the steps nobody read in time.
    virtual u64 published() const { return 0; }
    virtual u64 lostFrames() { return 0; }
    /// Adds `v`, `strength` times, to the streams that leave a block; `straight` stops it.
    virtual void steer(usize, std::span<const float>, float) { fail("this model is not steered"); }
    virtual void straight() {}
    /// Same value: the same tokens leave the same state. 0: no steering.
    virtual u64 steering() const { return 0; }
    /// What computes it, in which formats, and the memory it takes there.
    virtual std::string device() const = 0;
    virtual std::string formats() const { return {}; }
    virtual double gib() const { return 0; }
    /// Row of the head: the direction of a word.
    virtual std::vector<float> wordVector(u32 id) const = 0;
};

} // namespace halo
