// ============================================================================
// Tokenizer retargeting -- give a model a vocabulary trained on YOUR corpus.
//
// A model's weights are only meaningful for the tokenizer they were trained
// with, but a random-weight fixture has no such history, and a synthetic
// vocabulary trained on this repo's own C++ and Markdown is exactly the claim
// docs/UNIFIED_ARCHITECTURE_V2.md section 6.2 makes: a vocabulary that is a
// genuine vocabulary *for that distribution* and nothing else.
//
// WHY THERE IS NO RESIZING HERE
//
// The trainer emits exactly `target_vocab` ids (see bpetrain::train). Training at
// the model's own vocabulary size therefore produces a token table with the same
// number of rows the embedding already has, so the embedding and output tensors
// need no surgery and no weight is invented. That is the whole reason this
// operation is honest: it changes WHICH SURFACE FORM each id has, not how many
// ids there are. An embedding row that used to mean "tok_511" now means a merged
// unit from the corpus, and nothing else about the file moves.
//
// Train at a different size and this function refuses, rather than padding the
// table with tokens that no merge can produce or truncating a table whose rows
// the model may address.
// ============================================================================

#ifndef MOKSHA_TOKENIZER_RETARGET_H
#define MOKSHA_TOKENIZER_RETARGET_H

#include "src/tokenizer/bpe_train.h"

#include <cstdint>
#include <string>
#include <vector>

namespace moksha {

struct RetargetReport {
    uint32_t n_tokens  = 0;   // rows in the emitted token table
    uint32_t n_merges  = 0;   // merges emitted
    uint32_t n_byte    = 0;   // byte-level ids at the front of the table
    uint64_t n_bytes   = 0;   // size of the written file
    // Longest token length in bytes. Reported because it is the one number that
    // demonstrates the vocabulary was learned rather than declared: a table of
    // placeholders has a maximum token length of a handful of bytes, and a
    // trained vocabulary on real text does not.
    uint32_t longest   = 0;
    uint32_t line_begin_hint = 0;
};

// Rewrite `src_path` to `dst_path`, replacing its tokenizer metadata with
// `vocab`. Every other metadata key and every tensor is copied through
// unchanged -- the result must differ from the source only in the tokenizer.
//
// `vocab.tokens.size()` must equal the source's existing token count.
bool retarget_tokenizer(const char* src_path, const char* dst_path,
                        const bpetrain::BpeModel& vocab,
                        RetargetReport* report, std::string* err);

// Serialise a BPE vocabulary as GGUF metadata values, WITHOUT a source model.
//
// This exists so a gate can check the encoding directly instead of only through
// a file. The two keys the runtime tokenizer needs are
// `tokenizer.ggml.tokens` (strings) and `tokenizer.ggml.merges` (strings of the
// form "<left> <right>", split on the FIRST space -- a token may itself contain
// a space, which is why the format is not space-separated fields).
void encode_token_array(const std::vector<std::string>& tokens, std::vector<uint8_t>* out);
void encode_merge_array(const bpetrain::BpeModel& vocab, std::vector<uint8_t>* out);
void encode_u32_array(const std::vector<uint32_t>& vals, std::vector<uint8_t>* out);
void encode_f32_array(const std::vector<float>& vals, std::vector<uint8_t>* out);

} // namespace moksha

#endif // MOKSHA_TOKENIZER_RETARGET_H
