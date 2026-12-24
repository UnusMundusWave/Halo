// Author: UnusMundusWave
//
// halo — districts: which experts serve which kind of text. The engine reads two short texts of each of six domains; the first one places the
// experts, the second one checks that the placing means something. Nothing says beforehand that experts specialise by subject.
module;
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <span>
#include <string>
#include <vector>
export module halo.districts;
import halo.util;
import halo.json;

export namespace halo {

struct Domain { const char *name, *first, *second; };
inline constexpr std::array DOMAINS{
    Domain{"Code",
        "#include <vector>\n#include <algorithm>\n\ntemplate <typename T>\nT median(std::vector<T> values) {\n    if (values.empty()) throw std::invalid_argument(\"empty\");\n    const auto middle = values.begin() + values.size() / 2;\n    std::nth_element(values.begin(), middle, values.end());\n    return *middle;\n}\n\nint main() {\n    std::vector<int> v{5, 3, 8, 1, 9, 2};\n    for (std::size_t i = 0; i < v.size(); ++i) v[i] *= 2;\n    std::printf(\"%d\\n\", median(v));\n    return 0;\n}\n",
        "import json\nfrom pathlib import Path\n\nclass Cache:\n    def __init__(self, folder: str, limit: int = 128):\n        self.folder = Path(folder)\n        self.limit = limit\n        self.items = {}\n\n    def get(self, key, default=None):\n        if key in self.items:\n            return self.items[key]\n        path = self.folder / f\"{key}.json\"\n        if not path.exists():\n            return default\n        with path.open() as f:\n            self.items[key] = json.load(f)\n        return self.items[key]\n\n    def clear(self):\n        self.items.clear()\n"},
    Domain{"Mathematics",
        "Let f be a continuous function on the closed interval [a, b] and differentiable on (a, b). By the mean value theorem there exists c in (a, b) such that f(b) - f(a) = f'(c)(b - a). In particular, if f'(x) = 0 for every x, then f is constant. Consider now the quadratic equation x^2 - 5x + 6 = 0. Its discriminant is 25 - 24 = 1, hence the roots are x = 2 and x = 3. The sum of the first n integers equals n(n + 1)/2, which is proved by induction: the formula holds for n = 1, and adding n + 1 to both sides gives (n + 1)(n + 2)/2.",
        "Suppose that the square root of 2 is rational. Then there are coprime integers p and q with p^2 = 2q^2, so p is even. Writing p = 2k gives 4k^2 = 2q^2, hence q^2 = 2k^2 and q is even too, a contradiction. A matrix A is invertible if and only if its determinant is nonzero. For the matrix with rows (2, 1) and (5, 3), the determinant is 6 - 5 = 1, and the inverse has rows (3, -1) and (-5, 2). The integral of x^2 from 0 to 3 is 27/3 = 9. The series 1 + 1/2 + 1/4 + ... converges to 2."},
    Domain{"Law",
        "This Agreement is entered into by and between the Lessor and the Lessee. The Lessee shall pay the rent on the first day of each calendar month, without any deduction or set-off. In the event of a breach of any obligation hereunder, the non-defaulting party may terminate this Agreement upon thirty days' written notice. Neither party shall be liable for any indirect or consequential damages. Any dispute arising out of or in connection with this Agreement shall be submitted to the exclusive jurisdiction of the competent courts. The invalidity of one provision shall not affect the validity of the remaining provisions.",
        "The Court finds that the defendant owed a duty of care to the plaintiff and that this duty was breached. Pursuant to section 12 of the Act, the burden of proof rests upon the claimant. The appellant contends that the evidence was obtained unlawfully and should have been excluded. We are not persuaded by this argument. The statute is clear and must be applied according to its terms. Accordingly, the judgment of the lower court is affirmed in part and reversed in part, and the case is remanded for further proceedings consistent with this opinion. Costs are awarded to the respondent."},
    Domain{"Poetry",
        "The evening leans upon the silent hill,\nAnd gold runs slowly out of every pane;\nThe river holds its breath, the reeds are still,\nThe swallows write their farewell to the rain.\nO heart, be hushed: the night has much to say,\nIts thousand lamps are lit for you alone;\nWhat burned and broke and hurried through the day\nLies down like dust upon a quiet stone.\nAnd I, who loved the morning and its fire,\nNow love the dark, its patience and its lyre.\n",
        "I walked beside the winter sea,\nThe foam was white, the wind was old;\nIt sang a broken song to me\nOf drowned bells and buried gold.\nThe moon, a pale and patient nurse,\nLeaned over every weary wave,\nAnd wrapped the world in silver verse,\nAnd kissed the names upon the grave.\nO tide that takes, O tide that brings,\nBear softly what I cannot keep:\nThe shadow of forgotten wings,\nThe laughter that has gone to sleep.\n"},
    Domain{"Cooking",
        "Preheat the oven to 180 degrees. Peel the onions and slice them thinly, then cook them gently in butter for twenty minutes until they are soft and golden. Add a spoonful of flour, stir, and pour in the hot stock. Season with salt, pepper and a pinch of nutmeg. Meanwhile, toast the bread and grate the cheese. Pour the soup into bowls, lay a slice of bread on top, cover with cheese and bake for ten minutes. Serve very hot, with a green salad and a glass of dry white wine. Leftovers keep for two days in the fridge.",
        "For the dough, mix the flour, sugar and a pinch of salt, then rub in the cold butter with your fingertips. Add one egg and a little water, form a ball and let it rest for an hour. Roll it out, line a tin and prick the base with a fork. Core the apples, cut them into thin wedges and arrange them in circles. Whisk the cream with two eggs, vanilla and brown sugar, and pour it over the fruit. Bake for forty minutes, until the edges are crisp. Let the tart cool a little, dust with icing sugar and enjoy with whipped cream."},
    Domain{"French",
        "Ce matin-là, le facteur est passé plus tôt que d'habitude. Ma grand-mère était déjà debout, assise près de la fenêtre avec son café. Elle m'a demandé si j'avais bien dormi, puis elle a parlé de son enfance à la campagne, des vaches qu'il fallait rentrer avant la nuit et des longs hivers sans électricité. Je l'écoutais en regardant la pluie tomber sur les toits. Nous n'avions rien d'autre à faire, et c'était très bien ainsi. À midi, mon oncle est arrivé avec du pain frais et des nouvelles du village.",
        "La réunion d'hier soir a duré plus longtemps que prévu. Plusieurs habitants se sont plaints du bruit et de la circulation dans la rue principale. Le maire a promis qu'une solution serait trouvée avant la fin de l'année, mais personne n'y croit vraiment. Une dame a proposé de planter des arbres le long du trottoir, ce qui a fait sourire tout le monde. Ensuite, on a parlé de l'école, dont le toit fuit depuis trois ans. Je suis rentré chez moi vers onze heures, fatigué, mais content d'y être allé."}};

class Districts {
public:
    static constexpr usize EXPERTS = 512, PER = 10, COUNT = DOMAINS.size();
    explicit Districts(usize layers, bool simulated = false) : layers_(layers), simulated_(simulated), use_(2 * COUNT * layers * EXPERTS) {}
    static usize texts() { return COUNT * 2; }
    static std::string text(usize i) { return i < COUNT ? DOMAINS[i].first : DOMAINS[i - COUNT].second; }
    /// Routes of text `i`: [layer][token][10] experts and weights. The first token is left out: it is the same for all.
    void take(usize i, usize tokens, std::span<const u32> experts, std::span<const float> weights) {
        ensure(tokens > 1 && experts.size() == layers_ * tokens * PER && weights.size() == experts.size(), "incomplete routes"); for (usize l = 0; l < layers_; ++l) for (usize t = 1; t < tokens; ++t) for (usize k = 0; k < PER; ++k) { const usize x = (l * tokens + t) * PER + k; use_[(i * layers_ + l) * EXPERTS + experts[x]] += weights[x] / static_cast<float>(tokens - 1); }
    }
    /// An expert belongs to the domain that takes more than half of its use in the first texts. The second texts say whether it stays true.
    void conclude() {
        const usize n = layers_ * EXPERTS; shares_.assign(COUNT * n, 0); double total = 0; for (usize d = 0; d < COUNT; ++d) for (usize e = 0; e < n; ++e) total += use_[d * n + e]; const auto little = static_cast<float>(total / static_cast<double>(n * COUNT)) * .25f; usize special = 0; double same = 0, all = 0; // `little`: an expert hardly used stays near the middle
        for (usize e = 0; e < n; ++e) {
            float s = 0; for (usize d = 0; d < COUNT; ++d) s += use_[d * n + e] + little; usize top = 0; for (usize d = 0; d < COUNT; ++d) { shares_[d * n + e] = (use_[d * n + e] + little) / s; if (shares_[d * n + e] > shares_[top * n + e]) top = d; } if (shares_[top * n + e] <= .5f) continue; ++special; for (usize d = 0; d < COUNT; ++d) { const double u = use_[((COUNT + d) * n) + e]; all += u; if (d == top) same += u; }
        } special_ = static_cast<float>(special) / static_cast<float>(n); holds_ = all > 0 ? static_cast<float>(same / all) : 0;
        // each second text against the six first ones: which one uses the experts most alike?
        named_ = 0; for (usize i = 0; i < COUNT; ++i) { double best = -1; usize who = 0; for (usize d = 0; d < COUNT; ++d) { double ab = 0, aa = 0, bb = 0; for (usize e = 0; e < n; ++e) { const double a = use_[(COUNT + i) * n + e], b = use_[d * n + e]; ab += a * b; aa += a * a; bb += b * b; } if (const double c = ab / std::sqrt(aa * bb + 1e-30); c > best) { best = c; who = d; } } named_ += who == i; }
    }
    /// [domain][layer][expert]: part of the use of an expert that goes to this domain.
    const std::vector<float>& shares() const { return shares_; }
    float special() const { return special_; }
    float holds() const { return holds_; }
    usize named() const { return named_; }
    std::string describe() const {
        const auto f = [](float x) { return Json(std::round(static_cast<double>(x) * 1e4) / 1e4); }; JsonArray names; for (const auto& d : DOMAINS) names.push_back(std::string(d.name)); return dump(JsonObject{{"simulated", simulated_}, {"domains", std::move(names)}, {"layers", static_cast<u64>(layers_)}, {"special", f(special_)}, {"holds", f(holds_)}, {"chance", f(1 / static_cast<float>(COUNT))}, {"named", static_cast<u64>(named_)}});
    }
private:
    usize layers_; bool simulated_; std::vector<float> use_, shares_; float special_ = 0, holds_ = 0; usize named_ = 0;
};

} // namespace halo
