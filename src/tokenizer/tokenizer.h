#ifndef MOKSHA_TOKENIZER_H
#define MOKSHA_TOKENIZER_H

#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/gguf/gguf_reader.h"

namespace moksha {

enum class TokModelKind : uint8_t {
    GPT2_BPE = 0, // Byte-level BPE (Qwen, Llama-3, DeepSeek, OLMoE)
    SPM_BPE  = 1  // SentencePiece priority-score BPE (Llama-1/2, Mistral, Mixtral, Gemma)
};

class Tokenizer {
public:
    Tokenizer() noexcept = default;

    bool init(const GgufReader& gguf, StaticArena& arena) noexcept;

    uint32_t vocab_size() const noexcept { return n_vocab_; }
    int32_t  bos_id() const noexcept { return bos_id_; }
    int32_t  eos_id() const noexcept { return eos_id_; }

    int32_t encode(const char* text, size_t text_len, bool add_bos,
                   int32_t* out_tokens, uint32_t max_tokens) const noexcept;

    int32_t decode_one(int32_t token_id, char* out_buf, size_t buf_cap) const noexcept;

private:
    struct VocabEntry {
        const char* str;
        uint32_t    len;
        uint8_t     token_type; // 1=normal, 2=unk, 3=control, 4=user_defined, 6=byte
        int16_t     byte_val;   // 0..255 if <0xXX> byte fallback token, -1 otherwise
        float       score;
    };

    struct MergeRule {
        uint64_t pair_key; // (uint64_t(left_id) << 32) | uint32_t(right_id)
        int32_t  merged_id;
        uint32_t rank;
    };

    int32_t find_token(const char* s, size_t len) const noexcept;
    int32_t find_merge(int32_t left_id, int32_t right_id, uint32_t* out_rank) const noexcept;
    int32_t encode_bpe_piece(const char* piece, size_t piece_len, bool prepend_space,
                             int32_t* out, uint32_t cap) const noexcept;
    int32_t encode_segment(const char* seg, size_t seg_len, bool prepend_space,
                           int32_t* out, uint32_t cap) const noexcept;

    TokModelKind kind_             = TokModelKind::GPT2_BPE;
    uint8_t      digit_group_      = 0; // 0 = GPT-2 (\p{N}+), 1 = Qwen/DeepSeek (\p{N}), 3 = Llama-3 (\p{N}{1,3})
    bool         add_space_prefix_ = false;
    uint32_t     n_vocab_          = 0;
    uint32_t     n_merges_      = 0;
    int32_t      bos_id_        = 1;
    int32_t      eos_id_        = 2;
    int32_t      unk_id_        = 0;
    int32_t      byte_ids_[256]{};

    VocabEntry*  vocab_         = nullptr;
    uint32_t*    vocab_ht_      = nullptr;
    uint32_t     vocab_ht_mask_ = 0;

    MergeRule*   merges_ht_     = nullptr;
    uint32_t     merges_ht_mask_= 0;

    uint32_t*    special_ids_   = nullptr;
    uint32_t     n_special_     = 0;

    // GPT-2 byte <-> unicode codepoint mapping tables
    uint16_t     byte_to_cp_[256]{};
    int16_t      cp_to_byte_[512]{};
};

} // namespace moksha

#endif // MOKSHA_TOKENIZER_H
