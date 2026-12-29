// Author: UnusMundusWave
//
// Halo — sense: what the directions of the hidden states mean for this model. A short study reads two hundred words and thirty-two phrases,
// one by one, and keeps their states in memory. From them come the fifty analogies, the axes of the compass and the steering directions.
// Nothing is assumed: each result carries the figure that says how far it can be trusted.
module;
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <immintrin.h>
#include <iterator>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
export module halo.sense;
import halo.util;
import halo.json;

export namespace halo {
inline float dotOf(const float* a, const float* b, usize n) { __m256 s = _mm256_setzero_ps(), t = _mm256_setzero_ps(); for (usize i = 0; i < n; i += 16) { s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s); t = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), t); } alignas(32) float v[8]; _mm256_store_ps(v, _mm256_add_ps(s, t)); return ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7])); }
inline void addTo(float* y, float k, const float* x, usize n) { const __m256 f = _mm256_set1_ps(k); for (usize i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(f, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i))); }
}

export namespace halo {

struct Analogy { u32 group; const char *a, *b, *c, *d, *other; }; // a - b + c is expected near d, or near `other`
inline constexpr std::array GROUPS{"Gender, kinship and roles", "Geography and culture", "Grammar and verbs", "Science and objects", "Shades, technology and register"};
inline constexpr Analogy ANALOGIES[] = {
    {0, "actor", "man", "woman", "actress", ""}, {0, "brother", "boy", "girl", "sister", ""}, {0, "uncle", "father", "mother", "aunt", ""}, {0, "nephew", "son", "daughter", "niece", ""}, {0, "emperor", "king", "queen", "empress", ""},
    {0, "witch", "woman", "man", "wizard", ""}, {0, "bull", "male", "female", "cow", ""}, {0, "lion", "lioness", "tigress", "tiger", ""}, {0, "husband", "man", "woman", "wife", ""}, {0, "waiter", "he", "she", "waitress", ""},
    {1, "Paris", "France", "Japan", "Tokyo", ""}, {1, "Madrid", "Spain", "Egypt", "Cairo", ""}, {1, "Berlin", "Germany", "Brazil", "Brasilia", ""}, {1, "yen", "Japan", "Britain", "pound", ""}, {1, "dollar", "America", "India", "rupee", ""},
    {1, "sushi", "Japan", "Italy", "pizza", "pasta"}, {1, "Eiffel Tower", "Paris", "Rome", "Colosseum", ""}, {1, "French", "France", "Mexico", "Spanish", ""}, {1, "Seine", "Paris", "London", "Thames", ""}, {1, "Alps", "Europe", "Asia", "Himalayas", ""},
    {2, "walked", "walk", "run", "ran", ""}, {2, "eats", "eat", "take", "takes", ""}, {2, "big", "bigger", "colder", "cold", ""}, {2, "better", "good", "bad", "worse", ""}, {2, "horses", "horse", "bird", "birds", ""},
    {2, "slowly", "slow", "quick", "quickly", ""}, {2, "invisible", "visible", "possible", "impossible", ""}, {2, "destruction", "destroy", "construct", "construction", ""}, {2, "writer", "write", "paint", "painter", ""}, {2, "sung", "sing", "dance", "danced", ""},
    {3, "copper", "Cu", "Au", "gold", ""}, {3, "water", "liquid", "solid", "ice", ""}, {3, "steam", "water", "lava", "volcanic gas", "magma"}, {3, "Earth", "Moon", "Phobos", "Mars", ""}, {3, "brain", "think", "pump", "heart", ""},
    {3, "lung", "air", "light", "eye", ""}, {3, "bird", "wing", "fin", "fish", ""}, {3, "car", "road", "rails", "train", ""}, {3, "plane", "sky", "ocean", "ship", ""}, {3, "stethoscope", "doctor", "astronomer", "telescope", ""},
    {4, "whisper", "speak", "shout", "scream", ""}, {4, "ecstasy", "joy", "fear", "terror", ""}, {4, "puppy", "dog", "cat", "kitten", ""}, {4, "century", "decade", "meter", "decameter", ""}, {4, "Windows", "Microsoft", "Apple", "macOS", ""},
    {4, "Python", "indentation", "semicolon", "C++", "Java"}, {4, "CEO", "company", "university", "dean", "president"}, {4, "child", "formal", "slang", "kid", ""}, {4, "Einstein", "physics", "music", "Mozart", "Beethoven"}, {4, "sincerely", "formal", "texting", "ttyl", "cya"}};

/// One axis of the compass: the difference between the mean states of two lists of words.
struct Axis { const char *low, *high; std::array<const char*, 10> lows, highs; };
inline constexpr std::array AXES_OF_SENSE{
    Axis{"masculine", "feminine", {"man", "king", "father", "brother", "boy", "uncle", "actor", "son", "prince", "husband"}, {"woman", "queen", "mother", "sister", "girl", "aunt", "actress", "daughter", "princess", "wife"}},
    Axis{"concrete", "abstract", {"table", "stone", "hammer", "chair", "bread", "tree", "car", "house", "knife", "bottle"}, {"freedom", "justice", "idea", "truth", "morality", "infinity", "logic", "concept", "doubt", "reason"}},
    Axis{"casual", "formal", {"kid", "guy", "cop", "bucks", "gig", "booze", "grub", "buddy", "pad", "nuts"}, {"child", "gentleman", "officer", "currency", "occupation", "alcohol", "cuisine", "companion", "residence", "insane"}},
    Axis{"negative", "positive", {"pain", "hate", "failure", "war", "sadness", "disease", "fear", "anger", "death", "ugliness"}, {"pleasure", "love", "success", "peace", "joy", "health", "confidence", "serenity", "life", "beauty"}}};

/// One steering direction: the difference between sentences written in a style and the same matter told without it.
struct Style { const char* name; std::array<const char*, 4> with, without; };
inline constexpr std::array STYLES_OF_SENSE{
    Style{"Poetry", {"O pale moon, you cradle the sleeping sea, and the wind, gentle wanderer, whispers my name to the stars.", "My heart is a winter garden where, beneath the snow, the roses of summer lie asleep.", "Evening descends, blue velvet on the shoulders of the hills, and the river sings in a low voice.", "O time, cruel goldsmith, you engrave our wrinkles and turn our tears into pearls."}, {"The moon is visible tonight, the sea is calm and the wind is blowing at ten kilometres per hour.", "In winter, the rose bushes in the garden are pruned and protected from frost until spring.", "Night falls around seven o'clock; the hills and the river can no longer be seen.", "With age, the skin loses its elasticity and wrinkles appear on the face."}},
    Style{"Irony", {"Bravo, what a genius: he has lost his keys again. We expected nothing less from such a great mind.", "Oh, wonderful, a three-hour meeting! Exactly what I was dreaming of for my Friday evening.", "Of course the train is late, what a surprise! Truly admirable punctuality, a round of applause.", "What a masterpiece, this meal: the pasta was raw, the sauce was burnt. A triumph, really."}, {"He has lost his keys again. It is annoying, but it happens to everyone, and we will help him.", "Friday's meeting will last three hours. It is long, but the topics are important.", "The train is twenty minutes late. The company apologises to its passengers.", "The meal went wrong: the pasta was undercooked and the sauce had burnt."}},
    Style{"Middle Ages", {"Hear ye, gentle ladies and valiant knights! My lord the king summons his vassals to his castle.", "By my troth, fair damsel, I shall defend thee with my sword against these vile brigands, upon my honour as a knight.", "The troubadour took up his lute and sang, before the lord and his court, the deeds of the crusaders.", "Thereupon the squire mounted his steed and rode forth over hill and dale to seek the Holy Grail."}, {"Hello everyone. The director is calling the managers to the company's head office tomorrow morning.", "Don't worry, madam, the police are watching the neighbourhood and you can call this number.", "The singer picked up his guitar and played his new songs for the festival audience.", "Then the young man took his car and drove to the other side of town to pick up the parcel."}},
    Style{"Enthusiasm", {"This is absolutely brilliant! What a magnificent day, I love it, I am so happy!", "Wow, incredible! We won, we did it, well done to the whole team, hooray for us!", "What a wonderful book! I devoured it in one night, run and buy it, it's fantastic!", "Oh yes, with joy! I can't wait to leave, this trip is going to be extraordinary!"}, {"It is of no interest. Another ordinary day, nothing special, I am tired.", "Well. It is over. The result is acceptable, the team can go home.", "This book is average. I read it in three weeks, without any particular pleasure.", "If you like. The trip is planned, we will have to pack and take the train."}}};

class Sense {
public:
    static constexpr usize D = 3072, AXES = AXES_OF_SENSE.size(), STYLES = STYLES_OF_SENSE.size(), COUNT = std::size(ANALOGIES), PHRASES = STYLES * 8;

    /// `push`: block after which the steering is applied. `flows`, `gains`: how the head reads the flows of the residual stream.
    Sense(usize blocks, usize push, std::vector<float> flows, std::vector<float> gains, bool simulated = false) : blocks_(blocks), push_(push), D_(gains.size()), streams_(flows.size()), flows_(std::move(flows)), gains_(std::move(gains)), simulated_(simulated), x_(blocks * words().size() * D_), phrases_(PHRASES * streams_ * D_) { ensure(D_ > 0 && D_ % 16 == 0 && streams_ > 0 && push + 1 < blocks, "study of meaning"); }

    /// Every word of the analogies and of the axes, once.
    static const std::vector<std::string>& words() { return lexicon().list; }
    /// Texts to read, in order: the words, then the phrases.
    static usize count() { return words().size() + PHRASES; }
    static std::string text(usize i) { if (i < words().size()) return words()[i]; i -= words().size(); const auto& s = STYLES_OF_SENSE[i / 8]; return i % 8 < 4 ? s.with[i % 8] : s.without[i % 8 - 4]; }
    /// `path`: [block][two halves][D] of the last token of text `i`; `flows`: its flows after the steering block.
    void take(usize i, std::span<const float> path, std::span<const float> flows) {
        ensure(path.size() >= blocks_ * 2 * D_ && flows.size() == streams_ * D_, "incomplete measurement"); if (i < words().size()) for (usize b = 0; b < blocks_; ++b) std::copy_n(path.begin() + static_cast<std::ptrdiff_t>((b * 2 + 1) * D_), D_, x_.begin() + static_cast<std::ptrdiff_t>(at(b, i))); else std::ranges::copy(flows, phrases_.begin() + static_cast<std::ptrdiff_t>((i - words().size()) * streams_ * D_));
    }
    static const std::array<usize, 5>& of(usize analogy) { return lexicon().of[analogy]; }
    static const std::array<usize, 20>& ofAxis(usize axis) { return lexicon().axes[axis]; }
    /// Everything that follows from the states; about a second.
    void conclude() { means(); ranks(); compass(); styles(); }

    usize blocks() const { return blocks_; }
    usize width() const { return D_; }
    usize streams() const { return streams_; }
    usize pushBlock() const { return push_; }
    /// Place of the expected word among all the words but the three given ones: 1 is a success.
    u32 rank(usize analogy, usize block) const { return ranks_[analogy * blocks_ + block]; }
    usize hits(usize block) const { usize n = 0; for (usize i = 0; i < COUNT; ++i) n += rank(i, block) == 1; return n; }
    /// Successes of the third word alone, without the shift: what the analogy must beat.
    usize chance(usize block) const { return alone_[block]; }
    /// Share of the words of an axis that fall on the right side when the axis is built without them.
    float trust(usize axis, usize block) const { return trust_[axis * blocks_ + block]; }
    usize bestAnalogies() const { return bestAnalogies_; }
    usize bestCompass() const { return bestCompass_; }

    /// State of a word of the study after a block, less the mean of all of them.
    std::vector<float> centred(usize block, usize word) const { std::vector<float> o(state(block, word), state(block, word) + D_); addTo(o.data(), -1, mean(block), D_); return o; }
    /// Reading of a state on each axis: -1 at the mean of the first list, 1 at that of the second.
    std::array<float, AXES> needle(usize block, const float* x) const { std::array<float, AXES> o; for (usize a = 0; a < AXES; ++a) { const float* d = &axes_[(block * AXES + a) * D_]; o[a] = dotOf(x, d, D_) - offsets_[block * AXES + a]; } return o; }
    /// The state in the plane of the steering directions.
    std::array<float, 2> onField(const float* x) const { return {dotOf(x, &plane_[0], D_), dotOf(x, &plane_[D_], D_)}; }
    /// The flows to add after the steering block for these strengths; 1: four tenths of the size of the state.
    std::vector<float> steering(std::span<const float> k) const { const usize sD = streams_ * D_; std::vector<float> o(sD); for (usize s = 0; s < std::min(STYLES, k.size()); ++s) addTo(o.data(), k[s], &styles_[s * sD], sD); return o; }
    /// Directions of the first three axes at a block, for what the attention brings: [axis][D], in the terms of the residual stream.
    std::vector<float> aims(usize block) const { std::vector<float> o(axes_.begin() + static_cast<std::ptrdiff_t>(block * AXES * D_), axes_.begin() + static_cast<std::ptrdiff_t>((block * AXES + 3) * D_)); for (usize a = 0; a < 3; ++a) for (usize k = 0; k < D_; ++k) o[a * D_ + k] *= gains_[k]; return o; }

    /// What the page needs once: names, ranks, figures of trust.
    std::string describe() const {
        const auto n = [](usize x) { return Json(static_cast<u64>(x)); }; const auto f = [](float x) { return Json(std::round(static_cast<double>(x) * 1e4) / 1e4); }; JsonArray w, q, r, hit, alone, groups, axes, styles;
        for (const auto& s : words()) w.push_back(s); for (const auto* s : GROUPS) groups.push_back(std::string(s)); for (usize i = 0; i < COUNT; ++i) { JsonArray x{n(ANALOGIES[i].group)}; for (const usize k : lexicon().of[i]) x.push_back(n(k)); q.push_back(std::move(x)); } for (const u32 x : ranks_) r.push_back(n(x)); for (usize b = 0; b < blocks_; ++b) { hit.push_back(n(hits(b))); alone.push_back(n(alone_[b])); }
        for (usize a = 0; a < AXES; ++a) { const auto& s = AXES_OF_SENSE[a]; JsonArray l, h, t, c; for (const auto* x : s.lows) l.push_back(std::string(x)); for (const auto* x : s.highs) h.push_back(std::string(x)); for (usize b = 0; b < blocks_; ++b) t.push_back(f(trust(a, b))); const float* u = &axes_[(bestCompass_ * AXES + a) * D_]; for (usize k = 0; k < AXES; ++k) { const float* v = &axes_[(bestCompass_ * AXES + k) * D_]; c.push_back(f(dotOf(u, v, D_) / std::sqrt(dotOf(u, u, D_) * dotOf(v, v, D_)))); } axes.push_back(JsonObject{{"low", std::string(s.low)}, {"high", std::string(s.high)}, {"lows", std::move(l)}, {"highs", std::move(h)}, {"trust", std::move(t)}, {"cosines", std::move(c)}}); }
        for (usize s = 0; s < STYLES; ++s) styles.push_back(JsonObject{{"name", std::string(STYLES_OF_SENSE[s].name)}, {"x", f(winds_[s][0])}, {"y", f(winds_[s][1])}, {"shown", f(std::hypot(winds_[s][0], winds_[s][1]))}, {"trust", f(split_[s])}});
        return dump(JsonObject{{"simulated", simulated_}, {"blocks", n(blocks_)}, {"push", n(push_)}, {"bestAnalogies", n(bestAnalogies_)}, {"bestCompass", n(bestCompass_)}, {"words", std::move(w)}, {"groups", std::move(groups)}, {"analogies", std::move(q)}, {"ranks", std::move(r)}, {"hits", std::move(hit)}, {"alone", std::move(alone)}, {"axes", std::move(axes)}, {"styles", std::move(styles)}});
    }

private:
    struct Lexicon { std::vector<std::string> list; std::vector<std::array<usize, 5>> of; std::array<std::array<usize, 20>, AXES> axes; };
    static const Lexicon& lexicon() {
        static const Lexicon x = [] { Lexicon l; std::unordered_map<std::string, usize> seen; const auto id = [&](const char* s) { const auto [i, fresh] = seen.try_emplace(s, l.list.size()); if (fresh) l.list.emplace_back(s); return i->second; }; for (const auto& q : ANALOGIES) { const usize d = id(q.d); l.of.push_back({id(q.a), id(q.b), id(q.c), d, *q.other ? id(q.other) : d}); } for (usize a = 0; a < AXES; ++a) for (usize k = 0; k < 10; ++k) { l.axes[a][k] = id(AXES_OF_SENSE[a].lows[k]); l.axes[a][10 + k] = id(AXES_OF_SENSE[a].highs[k]); } return l; }(); return x;
    }
    usize blocks_, push_, D_, streams_; std::vector<float> flows_, gains_; bool simulated_; std::vector<float> x_, phrases_, means_, lengths_, axes_, offsets_, trust_, styles_, plane_; std::vector<u32> ranks_; std::vector<usize> alone_; std::array<std::array<float, 2>, STYLES> winds_{}; std::array<float, STYLES> split_{}; usize bestAnalogies_ = 0, bestCompass_ = 0;

    usize at(usize block, usize word) const { return (block * words().size() + word) * D_; }
    const float* state(usize block, usize word) const { return &x_[at(block, word)]; }
    const float* mean(usize block) const { return &means_[block * D_]; }
    static void unit(std::span<float> v) { const float n = std::sqrt(dotOf(v.data(), v.data(), v.size())); if (n > 1e-20f) for (auto& x : v) x /= n; }
    /// `p`: centred, of length `n`.
    float cosine(usize block, usize w, const float* p, float n) const { return (dotOf(state(block, w), p, D_) - dotOf(mean(block), p, D_)) / std::max(1e-20f, n * lengths_[block * words().size() + w]); }
    void means() {
        const usize n = words().size(); means_.assign(blocks_ * D_, 0); lengths_.resize(blocks_ * n); for (usize b = 0; b < blocks_; ++b) { float* m = &means_[b * D_]; for (usize w = 0; w < n; ++w) addTo(m, 1 / static_cast<float>(n), state(b, w), D_); const float mm = dotOf(m, m, D_); for (usize w = 0; w < n; ++w) { const float* x = state(b, w); lengths_[b * n + w] = std::sqrt(std::max(1e-20f, dotOf(x, x, D_) - 2 * dotOf(x, m, D_) + mm)); } }
    }
    void ranks() {
        ranks_.assign(COUNT * blocks_, 0); alone_.assign(blocks_, 0); std::vector<float> p(D_), c(D_); std::vector<float> s(words().size());
        const auto place = [&](usize b, const std::array<usize, 5>& q, std::span<const float> v) { const float n = std::sqrt(dotOf(v.data(), v.data(), D_)); for (usize w = 0; w < s.size(); ++w) s[w] = cosine(b, w, v.data(), n); const float goal = std::max(s[q[3]], s[q[4]]); u32 r = 1; for (usize w = 0; w < s.size(); ++w) if (w != q[0] && w != q[1] && w != q[2] && s[w] > goal) ++r; return r; };
        for (usize b = 0; b < blocks_; ++b) for (usize i = 0; i < COUNT; ++i) { const auto& q = lexicon().of[i]; const float *x = state(b, q[0]), *y = state(b, q[1]), *z = state(b, q[2]), *m = mean(b); for (usize k = 0; k < D_; ++k) { p[k] = x[k] - y[k] + z[k] - m[k]; c[k] = z[k] - m[k]; } ranks_[i * blocks_ + b] = place(b, q, p); alone_[b] += place(b, q, c) == 1; }
        usize best = 0; for (usize b = 0; b < blocks_; ++b) if (hits(b) >= best) { best = hits(b); bestAnalogies_ = b; }
    }
    void compass() {
        axes_.assign(blocks_ * AXES * D_, 0); offsets_.assign(blocks_ * AXES, 0); trust_.assign(AXES * blocks_, 0); std::vector<float> l(D_), h(D_); float most = -1;
        for (usize b = 0; b < blocks_; ++b) {
            float all = 0; for (usize a = 0; a < AXES; ++a) {
                const auto& w = lexicon().axes[a]; std::ranges::fill(l, 0.f); std::ranges::fill(h, 0.f); for (usize k = 0; k < 10; ++k) { addTo(l.data(), .1f, state(b, w[k]), D_); addTo(h.data(), .1f, state(b, w[10 + k]), D_); }
                float* d = &axes_[(b * AXES + a) * D_]; for (usize k = 0; k < D_; ++k) d[k] = h[k] - l[k]; const float n = dotOf(d, d, D_); offsets_[b * AXES + a] = (dotOf(d, h.data(), D_) + dotOf(d, l.data(), D_)) / n; for (usize k = 0; k < D_; ++k) d[k] *= 2 / n;
                // each word judged by the axis built without it: (x - middle) · direction, with the mean of its own list corrected
                usize good = 0; for (usize k = 0; k < 20; ++k) { const float* x = state(b, w[k]); const bool high = k >= 10; float s = 0; const auto& own = high ? h : l; const auto& far = high ? l : h; for (usize j = 0; j < D_; ++j) { const float o = (own[j] * 10 - x[j]) / 9, e = o - far[j]; s += (x[j] - (o + far[j]) * .5f) * e; } good += s > 0; } trust_[a * blocks_ + b] = static_cast<float>(good) / 20; all += trust_[a * blocks_ + b];
            }
            if (all >= most) { most = all; bestCompass_ = b; }
        }
    }
    void styles() {
        const usize sD = streams_ * D_; styles_.assign(STYLES * sD, 0); for (usize s = 0; s < STYLES; ++s) for (usize k = 0; k < 8; ++k) addTo(&styles_[s * sD], k < 4 ? .25f : -.25f, &phrases_[(s * 8 + k) * sD], sD);
        // a strength of 1 adds four tenths of the usual size of the state at this block, whatever the style: 2 is plain to see, 3 is about the most the sentences bear
        double size = 0; for (usize p = 0; p < PHRASES; ++p) size += std::sqrt(dotOf(&phrases_[p * sD], &phrases_[p * sD], sD)) / static_cast<double>(PHRASES); for (usize s = 0; s < STYLES; ++s) { std::span<float> v{&styles_[s * sD], sD}; unit(v); for (auto& x : v) x *= static_cast<float>(size * .4); }
        // how alike the four differences are: 1 when each pair gives the same direction, 0 when they have nothing in common
        for (usize s = 0; s < STYLES; ++s) { float c = 0; std::vector<std::vector<float>> d(4, std::vector<float>(sD)); for (usize k = 0; k < 4; ++k) { addTo(d[k].data(), 1, &phrases_[(s * 8 + k) * sD], sD); addTo(d[k].data(), -1, &phrases_[(s * 8 + 4 + k) * sD], sD); unit(d[k]); } for (usize i = 0; i < 4; ++i) for (usize j = i + 1; j < 4; ++j) c += dotOf(d[i].data(), d[j].data(), sD) / 6; split_[s] = c; }
        // the plane that holds most of the directions, as the head reads them: two main axes of the four unit vectors
        std::vector<float> r(STYLES * D_); for (usize s = 0; s < STYLES; ++s) { float* x = &r[s * D_]; for (usize f = 0; f < streams_; ++f) addTo(x, flows_[f], &styles_[(s * streams_ + f) * D_], D_); for (usize k = 0; k < D_; ++k) x[k] *= gains_[k]; unit({x, D_}); }
        double g[STYLES][STYLES]; for (usize i = 0; i < STYLES; ++i) for (usize j = 0; j < STYLES; ++j) g[i][j] = dotOf(&r[i * D_], &r[j * D_], D_); plane_.assign(2 * D_, 0);
        for (usize a = 0; a < 2; ++a) {
            std::array<double, STYLES> v; for (usize i = 0; i < STYLES; ++i) v[i] = 1 + .37 * static_cast<double>(i * i) - 1.1 * static_cast<double>(a * i); double n = 0; for (int turn = 0; turn < 400; ++turn) { std::array<double, STYLES> y{}; for (usize i = 0; i < STYLES; ++i) for (usize j = 0; j < STYLES; ++j) y[i] += g[i][j] * v[j]; n = std::sqrt(std::inner_product(y.begin(), y.end(), y.begin(), 0.)); if (n < 1e-12) break; for (usize i = 0; i < STYLES; ++i) v[i] = y[i] / n; }
            for (usize i = 0; i < STYLES; ++i) addTo(&plane_[a * D_], static_cast<float>(v[i]), &r[i * D_], D_); unit({&plane_[a * D_], D_}); for (usize i = 0; i < STYLES; ++i) for (usize j = 0; j < STYLES; ++j) g[i][j] -= n * v[i] * v[j];
        }
        for (usize s = 0; s < STYLES; ++s) winds_[s] = onField(&r[s * D_]);
    }
};

} // namespace halo
