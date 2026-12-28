// Author: UnusMundusWave
//
// Halo — galaxy: many words as the model holds them at one block, and the ways to look at them. The words are read by the engine, in a
// shuffled order; the themes, pairs and series below are ours and only serve to name and to judge what the states show.
// A view is three directions of the 3072: every picture is a true projection of the states, never an arrangement.
module;
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <functional>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
export module halo.galaxy;
import halo.util;
import halo.json;
import halo.pca;
import halo.sense;

export namespace halo {

struct Theme { const char* name; u32 family; const char* words; };      // words cut at spaces
struct Relation { const char *name, *pairs; };                          // start>end
struct Series { const char* name; bool closed; const char* words; };    // in their order; closed: the last one comes before the first
inline constexpr std::array FAMILIES{"Living things", "Places", "People and feelings", "Science and technology", "Actions and grammar", "Everyday things"};
inline constexpr Theme THEMES[] = {
    {"animals", 0, "dog cat horse cow pig sheep goat lion tiger bear wolf fox rabbit mouse elephant monkey deer camel giraffe zebra"}, {"birds", 0, "eagle hawk owl crow raven sparrow pigeon duck goose swan parrot chicken turkey penguin robin"}, {"sea life", 0, "shark whale dolphin salmon tuna octopus crab lobster squid seal turtle trout cod shrimp"}, {"insects", 0, "ant bee wasp butterfly mosquito beetle spider fly cricket moth"},
    {"trees and plants", 0, "oak pine maple willow birch cedar palm rose tulip lily daisy grass moss fern bamboo"}, {"body", 0, "head arm leg hand foot eye ear nose mouth heart lung liver brain bone skin finger knee shoulder neck stomach"}, {"diseases", 0, "cancer flu malaria diabetes asthma pneumonia fever cholera measles stroke"},
    {"countries", 1, "France Spain Italy Germany Japan China Russia Egypt Greece Austria Poland Portugal Ireland Sweden Norway Denmark Finland Hungary Peru Cuba"}, {"capitals", 1, "Paris Madrid Rome Berlin Tokyo Beijing Moscow Cairo Athens Vienna Warsaw Lisbon Dublin Stockholm Oslo Copenhagen Helsinki Budapest Lima Havana"}, {"American states", 1, "Texas California Florida Ohio Alabama Oregon Nevada Montana Kansas Utah Maine Vermont Georgia Virginia Arizona"},
    {"landscapes", 1, "mountain river lake ocean desert forest valley island beach hill cliff canyon glacier volcano swamp"}, {"buildings", 1, "house castle church school hospital library museum prison factory hotel temple tower bridge palace cathedral"}, {"rooms", 1, "kitchen bedroom bathroom garage attic basement hallway balcony corridor cellar"},
    {"family", 2, "father mother brother sister son daughter uncle aunt nephew niece husband wife grandfather grandmother cousin"}, {"jobs", 2, "doctor teacher lawyer nurse engineer farmer baker carpenter plumber pilot soldier journalist dentist chef butcher judge"}, {"joys", 2, "joy happiness love delight pleasure pride hope gratitude serenity excitement"}, {"sorrows", 2, "sadness fear anger grief shame guilt despair hatred jealousy anxiety"}, {"character", 2, "brave honest lazy clever cruel generous stubborn shy arrogant patient greedy loyal"}, {"royalty", 2, "king queen prince princess emperor empress duke duchess baron knight"},
    {"first names", 2, "John Mary James Emma Robert Alice David Sarah Michael Laura Peter Julia Thomas Anna"}, {"composers", 2, "Mozart Beethoven Bach Chopin Vivaldi Wagner Verdi Schubert Brahms Debussy"}, {"scientists", 2, "Einstein Newton Darwin Galileo Curie Bohr Kepler Faraday Maxwell Turing"}, {"religion", 2, "God angel prayer priest Bible Quran church mosque heaven hell soul faith"},
    {"metals", 3, "gold silver iron copper lead tin zinc nickel aluminum platinum steel titanium"}, {"physics", 3, "energy force mass gravity electron proton atom photon magnet voltage velocity momentum quantum"}, {"mathematics", 3, "algebra geometry equation theorem integral matrix vector polynomial derivative triangle circle integer"}, {"planets", 3, "Mercury Venus Earth Mars Jupiter Saturn Uranus Neptune"}, {"code", 3, "function variable array string pointer compiler loop boolean class debug algorithm syntax"}, {"programming languages", 3, "Python Java Rust JavaScript Perl Ruby Haskell Fortran Pascal Swift"}, {"companies", 3, "Google Microsoft Apple Amazon Facebook Intel Nvidia Samsung Sony Toyota"}, {"medicine", 3, "vaccine surgery antibiotic diagnosis therapy syringe pharmacy pill dose clinic"},
    {"verbs", 4, "walk run sing take give write see eat drink speak drive fly begin fall know break choose swim"}, {"past", 4, "walked ran sang took gave wrote saw ate drank spoke drove flew began fell knew broke chose swam"}, {"sizes", 4, "big small tall short long wide narrow huge tiny thick thin deep"}, {"small words", 4, "the and but with from about because although however therefore into upon"}, {"pronouns", 4, "he she they we you it him her them us"}, {"adverbs", 4, "quickly slowly carefully suddenly easily quietly loudly gently badly happily"},
    {"fruit and vegetables", 5, "apple banana orange lemon grape cherry peach pear strawberry tomato potato carrot onion cabbage spinach"}, {"dishes", 5, "pizza pasta sushi soup salad sandwich burger curry omelette pancake cake pie"}, {"drinks", 5, "water wine beer coffee tea milk juice whisky vodka lemonade"}, {"furniture", 5, "table chair sofa bed desk shelf wardrobe lamp stool bench"}, {"clothes", 5, "shirt trousers dress skirt shoes hat coat jacket socks gloves scarf tie"}, {"tools", 5, "hammer saw drill screwdriver wrench pliers axe shovel ladder nail"}, {"vehicles", 5, "car truck bus train plane boat bicycle motorcycle ship helicopter tractor taxi"}, {"weapons", 5, "sword gun rifle bomb knife spear cannon missile pistol dagger"}, {"instruments", 5, "piano guitar violin drum trumpet flute cello harp clarinet saxophone"}, {"sports", 5, "football tennis basketball golf rugby hockey boxing baseball cricket cycling"}, {"money", 5, "money dollar euro bank price tax loan debt salary cash"}, {"weather", 5, "rain snow wind storm cloud fog thunder lightning hail frost"}};
inline constexpr Relation RELATIONS[] = {
    {"Country to capital", "France>Paris Spain>Madrid Italy>Rome Germany>Berlin Japan>Tokyo China>Beijing Russia>Moscow Egypt>Cairo Greece>Athens Austria>Vienna Poland>Warsaw Portugal>Lisbon Ireland>Dublin Sweden>Stockholm Norway>Oslo Denmark>Copenhagen Finland>Helsinki Hungary>Budapest Peru>Lima Cuba>Havana"},
    {"Country to language", "France>French Spain>Spanish Italy>Italian Germany>German Japan>Japanese China>Chinese Russia>Russian Greece>Greek Poland>Polish Portugal>Portuguese Sweden>Swedish Norway>Norwegian Denmark>Danish Finland>Finnish Hungary>Hungarian"},
    {"Masculine to feminine", "man>woman king>queen father>mother brother>sister boy>girl uncle>aunt actor>actress son>daughter prince>princess husband>wife emperor>empress nephew>niece waiter>waitress wizard>witch duke>duchess hero>heroine"},
    {"Present to past", "walk>walked run>ran sing>sang take>took give>gave write>wrote see>saw eat>ate drink>drank speak>spoke drive>drove fly>flew begin>began fall>fell know>knew break>broke choose>chose swim>swam"},
    {"One to many", "dog>dogs cat>cats horse>horses car>cars house>houses tree>trees river>rivers table>tables book>books king>kings mouse>mice foot>feet child>children man>men city>cities knife>knives"},
    {"Adjective to comparative", "big>bigger small>smaller fast>faster slow>slower cold>colder warm>warmer strong>stronger weak>weaker tall>taller old>older young>younger rich>richer poor>poorer dark>darker bright>brighter deep>deeper"},
    {"Animal to its young", "dog>puppy cat>kitten cow>calf horse>foal sheep>lamb lion>cub pig>piglet duck>duckling chicken>chick frog>tadpole"},
    {"Word to its opposite", "hot>cold day>night war>peace love>hate rich>poor strong>weak open>closed alive>dead true>false light>dark empty>full early>late"}};
inline constexpr Series SERIES[] = {
    {"Days of the week", true, "Monday Tuesday Wednesday Thursday Friday Saturday Sunday"}, {"Months", true, "January February March April May June July August September October November December"},
    {"Numbers from 0 to 99", false, "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99"},
    {"Years", false, "1900 1905 1910 1915 1920 1925 1930 1935 1940 1945 1950 1955 1960 1965 1970 1975 1980 1985 1990 1995 2000 2005 2010 2015 2020"}, {"Letters", false, "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z"}, {"Colours", true, "red orange yellow green turquoise blue violet purple magenta pink"}};

class Galaxy {
public:
    static constexpr usize D = 3072, NEAR = 8, NONE = ~usize{0}; static constexpr u32 DUST = 255;
    enum Kind : u32 { Overview, Shape, Shift, Flight };
    /// Three directions, and where their origin is; `scale`: length drawn as 1.
    struct View { std::vector<float> axes; std::array<float, 3> origin{}; float scale = 1; };
    struct Shot { View view; std::vector<float> data; };

    /// `dust`: words of the vocabulary without a theme.
    Galaxy(usize block, const std::vector<std::string>& dust, bool simulated = false, usize width = D) : block_(block), D_(width), simulated_(simulated), named_(lexicon().list.size()), words_(lexicon().list) { ensure(D_ > 0 && D_ % 16 == 0, "galaxy width"); std::unordered_map<std::string_view, usize> has; for (const auto& w : lexicon().list) has.emplace(w, 0); for (const auto& w : dust) if (!has.contains(w)) words_.push_back(w); x_.resize(words_.size() * D_); }

    usize block() const { return block_; }
    usize width() const { return D_; }
    usize count() const { return words_.size(); }
    usize named() const { return named_; }
    const std::string& word(usize i) const { return words_[i]; }
    void take(usize i, std::span<const float> state) { ensure(state.size() == D_, "a state of {} values", state.size()); std::ranges::copy(state, x_.begin() + static_cast<std::ptrdiff_t>(i * D_)); }
    /// Order in which the words are read: shuffled, so that the neighbours of a word in the text say nothing of its theme.
    std::vector<usize> order() const { std::vector<usize> o(count()); std::iota(o.begin(), o.end(), usize{0}); u64 r = 88172645463325252ull; for (usize i = o.size(); i > 1; --i) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; std::swap(o[i - 1], o[r % i]); } return o; }

    /// Centres the states, then measures what the page announces: neighbours of the same theme, shifts, series.
    void conclude() {
        const usize n = count(); std::vector<float> m(D_); for (usize i = 0; i < n; ++i) addTo(m.data(), 1 / static_cast<float>(n), at(i), D_); lengths_.resize(n); for (usize i = 0; i < n; ++i) { addTo(at(i), -1, m.data(), D_); lengths_[i] = std::max(1e-12f, std::sqrt(dotOf(at(i), at(i), D_))); }
        usize good = 0, judged = 0; double chance = 0; std::vector<usize> size(std::size(THEMES)); for (const auto t : lexicon().theme) if (t < size.size()) ++size[t]; for (usize i = 0; i < named_; ++i) { if (lexicon().theme[i] >= size.size()) continue; float best = -2; usize who = 0; for (usize k = 0; k < named_; ++k) if (k != i && lexicon().theme[k] < size.size()) if (const float c = cosine(i, k); c > best) { best = c; who = k; } ++judged; good += lexicon().theme[who] == lexicon().theme[i]; }
        for (const usize s : size) chance += static_cast<double>(s) * static_cast<double>(s - 1); purity_ = static_cast<float>(good) / static_cast<float>(judged); chance_ = static_cast<float>(chance / static_cast<double>(judged) / static_cast<double>(judged - 1));
        for (const auto& p : lexicon().pairs) shifts_.push_back(judge(p)); for (usize s = 0; s < std::size(SERIES); ++s) { const auto& v = lexicon().series[s]; usize near = 0; for (usize i = 0; i < v.size(); ++i) { float best = -2; usize who = 0; for (usize k = 0; k < v.size(); ++k) if (k != i) if (const float c = cosine(v[i], v[k]); c > best) { best = c; who = k; } const usize d = who > i ? who - i : i - who; near += d == 1 || (SERIES[s].closed && d == v.size() - 1); } inOrder_.push_back(near); }
        std::vector<usize> all; for (usize i = 0; i < named_; ++i) if (lexicon().theme[i] < size.size()) all.push_back(i); std::tie(overview_, spread_) = main(all); overview_.scale = 0; std::vector<float> r; for (const usize i : all) { const auto p = place(overview_, at(i), false); r.push_back(std::hypot(p[0], p[1], p[2])); } std::ranges::sort(r); overview_.scale = r[r.size() * 9 / 10];
    }

    /// What a view shows: [share of the spread | cosine | -][rank or count][number of points of its own][their rows: word of the study or of the galaxy, x, y, z, cosine]
    /// [the 8 nearest words of the computed point: index, cosine], then for each word x, y, z and its closeness to the computed point.
    Shot shot(u32 kind, usize i, const Sense* sense) const {
        Shot s; std::vector<float> own; float first = 0, second = 0; std::vector<float> goal; std::array<usize, 4> hide; hide.fill(NONE);
        if (kind == Overview) { s.view = overview_; first = spread_; }
        else if (kind == Shape && i < std::size(SERIES)) { std::tie(s.view, first) = main(lexicon().series[i]); fitTo(s.view, lexicon().series[i]); second = static_cast<float>(inOrder_[i]); }
        else if (kind == Shift && i < std::size(RELATIONS)) { s.view = along(lexicon().pairs[i]); first = shifts_[i].cosine; second = static_cast<float>(shifts_[i].found); }
        else if (kind == Flight && sense && i < Sense::COUNT) { flight(s.view, *sense, i, own, goal, hide, second); }
        else fail("no such view");
        std::vector<std::pair<float, usize>> best; const float n = goal.empty() ? 1 : std::sqrt(dotOf(goal.data(), goal.data(), D_)); std::vector<float> close(count()); if (!goal.empty()) for (usize k = 0; k < count(); ++k) { close[k] = dotOf(at(k), goal.data(), D_) / (n * lengths_[k]); if (std::ranges::find(hide, k) == hide.end()) best.emplace_back(close[k], k); } if (!best.empty()) std::ranges::partial_sort(best, best.begin() + NEAR, std::greater{});
        s.data = {first, second, static_cast<float>(own.size() / 5)}; s.data.insert(s.data.end(), own.begin(), own.end()); for (usize k = 0; k < NEAR; ++k) { s.data.push_back(k < best.size() ? static_cast<float>(best[k].second) : -1); s.data.push_back(k < best.size() ? best[k].first : 0); }
        for (usize k = 0; k < count(); ++k) { const auto p = place(s.view, at(k)); s.data.insert(s.data.end(), {p[0], p[1], p[2], std::ranges::find(hide, k) == hide.end() ? close[k] : -2}); } return s;
    }
    /// `x`: centred.
    static std::array<float, 3> place(const View& v, const float* x, bool scaled = true) { const usize d = v.axes.size() / 3; std::array<float, 3> o; for (usize a = 0; a < 3; ++a) o[a] = (dotOf(x, &v.axes[a * d], d) - v.origin[a]) / (scaled ? v.scale : 1); return o; }
    /// The words closest to a centred state, by cosine.
    std::vector<std::pair<float, usize>> near(const float* x, usize n) const { std::vector<std::pair<float, usize>> o; const float l = std::max(1e-12f, std::sqrt(dotOf(x, x, D_))); for (usize i = 0; i < count(); ++i) o.emplace_back(dotOf(at(i), x, D_) / (l * lengths_[i]), i); std::ranges::partial_sort(o, o.begin() + static_cast<std::ptrdiff_t>(n), std::greater{}); o.resize(n); return o; }
    /// Rank of the expected word of an analogy among all the words of the galaxy but the three given ones.
    usize rank(const Sense& s, usize i) const { View v; std::vector<float> own, goal; std::array<usize, 4> hide; float r = 0; flight(v, s, i, own, goal, hide, r); return static_cast<usize>(r); }

    std::string describe() const {
        const auto n = [](usize x) { return Json(static_cast<u64>(x)); }; const auto f = [](float x) { return Json(std::round(static_cast<double>(x) * 1e4) / 1e4); }; const auto list = [&](const std::vector<usize>& v) { JsonArray o; for (const usize x : v) o.push_back(n(x)); return o; }; JsonArray w, t, themes, families, series, relations; for (const auto& x : words_) w.push_back(x); for (usize i = 0; i < named_; ++i) t.push_back(n(lexicon().theme[i]));
        for (const auto& x : THEMES) themes.push_back(JsonObject{{"name", std::string(x.name)}, {"family", n(x.family)}}); for (const auto* x : FAMILIES) families.push_back(std::string(x)); for (usize i = 0; i < std::size(SERIES); ++i) series.push_back(JsonObject{{"name", std::string(SERIES[i].name)}, {"closed", SERIES[i].closed}, {"words", list(lexicon().series[i])}, {"inOrder", n(inOrder_[i])}});
        for (usize i = 0; i < std::size(RELATIONS); ++i) { std::vector<usize> a, b; for (const auto& [x, y] : lexicon().pairs[i]) { a.push_back(x); b.push_back(y); } relations.push_back(JsonObject{{"name", std::string(RELATIONS[i].name)}, {"from", list(a)}, {"to", list(b)}, {"cosine", f(shifts_[i].cosine)}, {"mixed", f(shifts_[i].mixed)}, {"found", n(shifts_[i].found)}}); }
        return dump(JsonObject{{"simulated", simulated_}, {"block", n(block_)}, {"words", std::move(w)}, {"theme", std::move(t)}, {"themes", std::move(themes)}, {"families", std::move(families)}, {"series", std::move(series)}, {"relations", std::move(relations)}, {"purity", f(purity_)}, {"chance", f(chance_)}, {"spread", f(spread_)}});
    }
    static u32 themeOf(usize i) { return i < lexicon().theme.size() ? lexicon().theme[i] : DUST; }
    static const std::vector<std::pair<usize, usize>>& pairsOf(usize relation) { return lexicon().pairs[relation]; }
    static const std::vector<usize>& seriesOf(usize i) { return lexicon().series[i]; }
    float purity() const { return purity_; }
    float chance() const { return chance_; }
    struct Judged { float cosine = 0, mixed = 0; usize found = 0; };
    const std::vector<Judged>& shifts() const { return shifts_; }
    const std::vector<usize>& inOrder() const { return inOrder_; }

private:
    struct Lexicon { std::vector<std::string> list; std::vector<u32> theme; std::vector<std::vector<std::pair<usize, usize>>> pairs; std::vector<std::vector<usize>> series; };
    static const Lexicon& lexicon() {
        static const Lexicon x = [] {
            Lexicon l; std::unordered_map<std::string, usize> seen; const auto id = [&](std::string_view s, u32 theme) { const auto [i, fresh] = seen.try_emplace(std::string(s), l.list.size()); if (fresh) { l.list.emplace_back(s); l.theme.push_back(theme); } return i->second; }; const auto each = [](std::string_view s, auto&& f) { while (!s.empty()) { const auto c = s.find(' '); f(s.substr(0, c)); s = c == s.npos ? std::string_view{} : s.substr(c + 1); } };
            for (u32 t = 0; t < std::size(THEMES); ++t) each(THEMES[t].words, [&](std::string_view w) { id(w, t); }); for (const auto& r : RELATIONS) { l.pairs.emplace_back(); each(r.pairs, [&](std::string_view p) { const auto c = p.find('>'); const usize a = id(p.substr(0, c), DUST), b = id(p.substr(c + 1), DUST); l.pairs.back().emplace_back(a, b); }); } for (const auto& s : SERIES) { l.series.emplace_back(); each(s.words, [&](std::string_view w) { l.series.back().push_back(id(w, DUST)); }); } return l;
        }(); return x;
    }
    usize block_, D_; bool simulated_; usize named_; std::vector<std::string> words_; std::vector<float> x_, lengths_; View overview_; float spread_ = 0, purity_ = 0, chance_ = 0; std::vector<Judged> shifts_; std::vector<usize> inOrder_;

    const float* at(usize i) const { return &x_[i * D_]; }
    float* at(usize i) { return &x_[i * D_]; }
    float cosine(usize a, usize b) const { return dotOf(at(a), at(b), D_) / (lengths_[a] * lengths_[b]); }
    float unit(float* v) const { const float n = std::sqrt(dotOf(v, v, D_)); if (n > 1e-12f) for (usize i = 0; i < D_; ++i) v[i] /= n; return n; }
    /// The three directions that spread these words most, and the share of their spread they show.
    std::pair<View, float> main(const std::vector<usize>& of) const { Pca p(D_, of.size()); for (const usize i : of) p.add({at(i), D_}); p.refine(60); View v{std::vector<float>(3 * D_)}; for (usize a = 0; a < 3; ++a) std::ranges::copy(p.axis(a), v.axes.begin() + static_cast<std::ptrdiff_t>(a * D_)); const auto x = p.place(at(of[0]), false), y = p.place(at(of[0])); for (usize a = 0; a < 3; ++a) v.origin[a] = x[a] - y[a]; return {std::move(v), p.shares()[3]}; }
    void fitTo(View& v, const std::vector<usize>& of) const { float r = 1e-9f; for (const usize i : of) { const auto p = place(v, at(i), false); r = std::max(r, std::hypot(p[0], p[1], p[2])); } v.scale = r; }
    /// First axis: the mean shift of the pairs. The two others: where the middles of the pairs differ most.
    View along(const std::vector<std::pair<usize, usize>>& pairs) const {
        View v{std::vector<float>(3 * D_)}; float* e = v.axes.data(); std::vector<usize> all; for (const auto& [a, b] : pairs) { addTo(e, 1, at(b), D_); addTo(e, -1, at(a), D_); all.push_back(a); all.push_back(b); } unit(e); Pca p(D_, pairs.size()); std::vector<float> m(D_); for (const auto& [a, b] : pairs) { for (usize k = 0; k < D_; ++k) m[k] = (at(a)[k] + at(b)[k]) / 2; addTo(m.data(), -dotOf(m.data(), e, D_), e, D_); p.add(m); } p.refine(60);
        for (usize a = 0; a < 2; ++a) std::ranges::copy(p.axis(a), v.axes.begin() + static_cast<std::ptrdiff_t>((a + 1) * D_)); std::array<float, 3> o{}; for (const usize i : all) { const auto q = place(v, at(i), false); for (usize a = 0; a < 3; ++a) o[a] += q[a] / static_cast<float>(all.size()); } v.origin = o; fitTo(v, all); return v;
    }
    /// Are the shifts alike? Their mean cosine, that of the same words paired at random, and how many ends are the word nearest to the start moved by the mean shift of the OTHER pairs.
    Judged judge(const std::vector<std::pair<usize, usize>>& pairs) const {
        const usize n = pairs.size(); const auto shift = [&](usize a, usize b) { std::vector<float> d(D_); addTo(d.data(), 1, at(b), D_); addTo(d.data(), -1, at(a), D_); return d; }; std::vector<std::vector<float>> d, m; for (usize i = 0; i < n; ++i) { d.push_back(shift(pairs[i].first, pairs[i].second)); m.push_back(shift(pairs[i].first, pairs[(i + n / 2) % n].second)); } Judged o; std::vector<float> sum(D_); for (const auto& x : d) addTo(sum.data(), 1, x.data(), D_);
        const auto alike = [&](std::vector<std::vector<float>> v) { for (auto& x : v) unit(x.data()); float s = 0; for (usize i = 0; i < n; ++i) for (usize k = i + 1; k < n; ++k) s += dotOf(v[i].data(), v[k].data(), D_); return s * 2 / static_cast<float>(n * (n - 1)); }; o.cosine = alike(d); o.mixed = alike(m);
        for (usize i = 0; i < n; ++i) { std::vector<float> p(at(pairs[i].first), at(pairs[i].first) + D_); const float k = 1 / static_cast<float>(n - 1); addTo(p.data(), k, sum.data(), D_); addTo(p.data(), -k, d[i].data(), D_); const auto v = near(p.data(), 2); o.found += (v[0].second == pairs[i].first ? v[1] : v[0]).second == pairs[i].second; } return o;
    }
    /// The three axes hold A, B, C and the expected word: four points always fit in three dimensions, so the distances between them are the true ones.
    void flight(View& v, const Sense& s, usize i, std::vector<float>& own, std::vector<float>& goal, std::array<usize, 4>& hide, float& rank) const {
        v.axes.assign(3 * D_, 0.f); const auto& q = Sense::of(i); std::array<std::vector<float>, 5> x; for (usize k = 0; k < 5; ++k) x[k] = s.centred(block_, q[k]); goal.resize(D_); for (usize k = 0; k < D_; ++k) goal[k] = x[0][k] - x[1][k] + x[2][k]; const float n = std::sqrt(dotOf(goal.data(), goal.data(), D_)); const auto cos = [&](const std::vector<float>& a) { return dotOf(a.data(), goal.data(), D_) / (n * std::max(1e-12f, std::sqrt(dotOf(a.data(), a.data(), D_)))); }; const usize d = cos(x[4]) > cos(x[3]) ? 4 : 3;
        float* e = v.axes.data(); for (usize a = 0; a < 3; ++a) { const auto& to = x[a == 0 ? 0 : a == 1 ? 2 : d]; float* t = e + a * D_; for (usize k = 0; k < D_; ++k) t[k] = to[k] - x[1][k]; for (usize again = 0; again < 2; ++again) for (usize b = 0; b < a; ++b) addTo(t, -dotOf(t, e + b * D_, D_), e + b * D_, D_); if (unit(t) < 1e-6f) std::fill_n(t, D_, 0.f); }
        v.origin = {}; std::array<const std::vector<float>*, 5> show{&x[0], &x[1], &x[2], &goal, &x[d]}; std::array<float, 3> o{}; for (const auto* p : show) { const auto r = place(v, p->data(), false); for (usize a = 0; a < 3; ++a) o[a] += r[a] / 5; } v.origin = o; v.scale = 1e-9f; for (const auto* p : show) { const auto r = place(v, p->data(), false); v.scale = std::max(v.scale, std::hypot(r[0], r[1], r[2])); }
        own.clear(); for (usize k = 0; k < 5; ++k) { const auto r = place(v, show[k]->data()); own.insert(own.end(), {k == 3 ? -1.f : static_cast<float>(q[k == 4 ? d : k]), r[0], r[1], r[2], k == 3 ? 1.f : cos(*show[k])}); }
        hide.fill(NONE); usize h = 0; std::array<const std::string*, 4> names{&Sense::words()[q[0]], &Sense::words()[q[1]], &Sense::words()[q[2]], &Sense::words()[q[d]]}; for (usize k = 0; k < named_; ++k) for (const auto* w : names) if (words_[k] == *w && h < 4) { hide[h++] = k; break; }
        const float mine = cos(x[d]); usize r = 1; for (usize k = 0; k < count(); ++k) if (std::ranges::find(hide, k) == hide.end() && dotOf(at(k), goal.data(), D_) / (n * lengths_[k]) > mine) ++r; rank = static_cast<float>(r);
    }
};

} // namespace halo
