// ============================================================================
// BPE trainer -- see bpe_train.cpp for why and how.
// ============================================================================

#ifndef MOKSHA_BPE_TRAIN_H
#define MOKSHA_BPE_TRAIN_H

#include <cstdint>
#include <string>
#include <vector>

namespace moksha {
namespace bpetrain {

struct Merge {
    int32_t left;    // token id
    int32_t right;   // token id
    int32_t merged;  // token id of the result
};

struct BpeModel {
    // tokens[i] is the printable text of token i. Ids [0, 256) are the byte
    // tokens; id 256 + r is the result of merge r.
    std::vector<std::string> tokens;
    std::vector<Merge>       merges;
    uint32_t                 n_bytes = 256;
};

// The printable form of one byte under GPT-2's byte-to-unicode map.
std::string byte_token_text(uint8_t byte);

// Learn up to `target_vocab` tokens from `corpus`.
//
// Deterministic: the same corpus and target always produce the same vocabulary,
// including the tie-breaking, so a perplexity figure stays comparable with the
// last one measured. Returns false with a message rather than producing a partial
// vocabulary.
bool train(const std::vector<std::string>& corpus,
           uint32_t target_vocab,
           BpeModel* out,
           std::string* err);

} // namespace bpetrain
} // namespace moksha

#endif // MOKSHA_BPE_TRAIN_H
