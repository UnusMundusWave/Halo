// Author: UnusMundusWave
//
// halo — chat: a request of the OpenAI interface turned into the prompt of the model.
module;
#include <string>
export module halo.chat;
import halo.util;
import halo.gguf;
import halo.json;
import halo.jinja;
import halo.tokenizer;

export namespace halo {

class Chat {
public:
    Chat(const Gguf& g, const Tokenizer& t) : template_(g.text("tokenizer.chat_template")), bos_(t.text({{t.bos}})), eos_(t.text({{t.eos}})) {}
    std::string render(const Json& b) const { return template_.render(JsonObject{{"messages", b["messages"]}, {"tools", b["tools"]}, {"reasoning_effort", b["reasoning_effort"]}, {"bos_token", bos_}, {"eos_token", eos_}}); }
private:
    Template template_; std::string bos_, eos_;
};

} // namespace halo
