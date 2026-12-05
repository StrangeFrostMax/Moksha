#include "src/tokenizer/eval_corpus.h"

namespace moksha {

void eval_prompt_text(uint32_t p, uint32_t want, std::string* out) {
    static const char* kPrompts[] = {
        "The quick brown fox jumps over the lazy dog",
        "Quantisation of attention weights changes the model",
        "Residency policy determines which expert weights are hot",
        "Perplexity measures how surprised a model is by text",
        "A reference model must differ only in precision",
    };
    out->clear();
    while (out->size() < static_cast<size_t>(want) * 4) {
        *out += kPrompts[p % 5];
        *out += ". ";
    }
}

} // namespace moksha
