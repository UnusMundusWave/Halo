// Author: UnusMundusWave
//
// The page and the bridge, behind a plain header: WebFront is built without modules, the engine with them.
// Every `Pages` function may be called from any thread; every `Calls` function runs on the server thread and returns at once.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace app {

/// What the steps of the engine showed since the last message. One entry per token read, in order; typed arrays only.
struct Steps {
    std::vector<std::uint32_t> head;       // message number, steps lost by the engine side, MoE layers, blocks, tokens, steps
    std::vector<std::uint32_t> tokens;     // [token] run, position, id
    std::vector<std::uint32_t> steps;      // [step] run, position, tokens read, tokens kept, speculative, rows computed again by the head for each of 4 tokens
    std::vector<std::uint16_t> experts;    // [token][MoE layer][10], by decreasing weight
    std::vector<float>         weights;    // same
    std::vector<float>         norms;      // [token][block][RMS of the three flows, L2 norm]
    std::vector<std::string>   stages; std::vector<float> times;   // [step][stage], ms
    std::vector<std::uint32_t> unitIds; std::vector<float> unitValues;             // last token: 32 units of the dense FFN
    std::vector<std::uint32_t> expertUnitIds; std::vector<float> expertUnitValues; // last token: [10 experts][8 units]
    std::vector<float>         gdp;        // last token: [24 heads][64 lines]
    std::vector<std::uint32_t> kept;       // last token: positions kept by the indexer
    std::vector<std::uint32_t> choiceTokens, choiceIds; std::vector<float> choiceValues; // [token] run, position; [token][10] likeliest words to follow it, and their log-probability
    std::vector<std::uint32_t> refused;    // [draft refused] step of this message, place in its cycle, word
    std::vector<std::uint32_t> lensTokens; // [step with a lens] run, position
    std::vector<std::uint32_t> lensIds; std::vector<float> lensValues;             // [step with a lens][block][5]
    std::vector<std::uint32_t> pushTokens, pushIds; std::vector<float> pushValues; // [step] run, position; [step][block][14] units that write the most; [step][block][14 lengths, then the sum over every unit]
};
struct Text { std::uint32_t run = 0; std::vector<std::uint32_t> positions; std::vector<std::uint8_t> kinds; std::vector<std::string> pieces; }; // kinds: 0 answer, 1 reasoning
struct Cloud { std::vector<std::uint32_t> head; std::vector<std::uint32_t> tokens; std::vector<float> points, shares; };                        // head: version, block, frozen; tokens: [point] run, position, id

/// The watched token of each step, seen through directions that have a meaning.
struct Paths {
    std::vector<std::uint32_t> head;      // message number, blocks, steps with a path, steps with threads
    std::vector<std::uint32_t> tokens;    // [step] run, position
    std::vector<float> jumps;             // [step][2 × blocks] length of what each half block added, in the whole space
    std::vector<float> comet, own, share; // [step][2 × blocks][3] in the common basis, then in the basis of this token alone; share of the movement the latter shows
    std::vector<std::uint32_t> goals; std::vector<float> places; // [step][10] likeliest words, and their direction in the basis of the token: [step][10][3]
    std::vector<float> pulls;             // [step][10][2 × blocks] score (logit) of each of these words after each half block
    std::vector<float> needles, field;    // [step][blocks][4 axes]; [step][blocks][2]; empty before the study
    std::vector<std::uint32_t> threadTokens, sources; std::vector<float> threads; // [step] run, position, block; [step][16 heads][8] position read; [step][16][8] share, then what it brings along 3 axes
};

/// The last states of the conversation in the view of the galaxy the page shows, the newest last; then the words closest to the newest.
struct Thoughts { std::vector<std::uint32_t> head; std::vector<float> points; std::vector<std::uint32_t> nearest; std::vector<float> closeness; }; // head: run, position, view

struct Calls {
    std::function<std::string()> status;
    std::function<std::string(const std::string& request)> send;   // the run number, or "error: …"
    std::function<void()> stop;
    std::function<std::string(const std::string& levels)> look;    // empty, or what is wrong
    std::function<void(std::uint32_t)> drafts;
    std::function<void(bool)> freeze;
    std::function<std::vector<std::string>(const std::vector<std::uint32_t>& ids)> words;
    std::function<std::string()> study;                            // starts the study; empty, or what is wrong
    std::function<std::string()> sense, sky;                       // JSON: results of the study; the words placed in the common basis
    std::function<std::vector<float>(const std::vector<std::uint32_t>& ids)> places;  // [word][3] in the common basis
    std::function<std::string(std::uint32_t block)> stars;         // reads the words of the galaxy at this block; 255: the best one
    std::function<std::string()> domains;                          // reads the texts of the domains; empty, or what is wrong
    std::function<std::string()> districts;                        // JSON: domains and figures
    std::function<std::vector<float>()> shares;                    // [domain][layer][512] part of the use of each expert
    std::function<std::string(std::uint32_t run, std::uint32_t position, std::uint32_t word, std::uint32_t count)> branch; // another word after this token: the number of the branch, or "error: …"
    std::function<std::string(std::uint32_t run, std::uint32_t position, const std::vector<std::uint32_t>& words, std::uint32_t count)> roads; // two texts from the same place, one per word: the number of the pair, or "error: …"
    std::function<std::vector<float>()> parting;                   // the last pair compared: pair, writes, words of each road, then the fields of halo::Parting; empty while it is written
    std::function<std::vector<float>()> maps;                      // the units of every block on two axes: blocks, units, then for each block its number, the share the axes keep, and [unit][2]; empty while they are computed
    std::function<std::string()> galaxy;                           // JSON: its words, themes, pairs and series
    std::function<std::vector<float>(std::uint32_t kind, std::uint32_t index)> shot; // a view: see Galaxy::shot
    std::function<std::string(const std::vector<float>& strengths)> steer;
    std::function<std::string(bool)> record;                       // path of the file, or "error: …"
};
struct Pages {
    std::function<void(const std::string& json)> status, event;
    std::function<void(const Text&)> text;
    std::function<void(const Steps&)> steps;
    std::function<void(const Cloud&)> cloud;
    std::function<void(const Paths&)> paths;
    std::function<void(const Thoughts&)> thoughts;
};
struct WindowOptions { bool window = true; unsigned short port = 0; std::string root; };

/// Shows the page and returns when the window is closed (or at Ctrl+C without a window). `opened` receives the way to the page;
/// `closing` must stop everything that uses it before it returns.
int show(const Calls& calls, const WindowOptions& options, const std::function<void(const Pages&)>& opened, const std::function<void()>& closing);

}
