#include "src/tokenizer/tokenizer.h"
#include <cstdio>
#include <cstring>

namespace moksha {

namespace {

uint32_t pow2_ceil(uint32_t n) noexcept {
    uint32_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

size_t encode_utf8_cp(uint32_t cp, char out[4]) noexcept {
    if (cp <= 0x7Fu) {
        out[0] = static_cast<char>(cp);
        return 1;
    }
    if (cp <= 0x7FFu) {
        out[0] = static_cast<char>(0xC0u | (cp >> 6));
        out[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        out[0] = static_cast<char>(0xE0u | (cp >> 12));
        out[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 3;
    }
    out[0] = static_cast<char>(0xF0u | (cp >> 18));
    out[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
    return 4;
}

size_t decode_utf8_cp(const char* s, size_t len, uint32_t* out_cp) noexcept {
    if (len == 0) return 0;
    const uint8_t b0 = static_cast<uint8_t>(s[0]);
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1;
    }
    if ((b0 & 0xE0u) == 0xC0u && len >= 2) {
        const uint8_t b1 = static_cast<uint8_t>(s[1]);
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp >= 0x80u) {
                *out_cp = cp;
                return 2;
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && len >= 3) {
        const uint8_t b1 = static_cast<uint8_t>(s[1]);
        const uint8_t b2 = static_cast<uint8_t>(s[2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) {
                *out_cp = cp;
                return 3;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && len >= 4) {
        const uint8_t b1 = static_cast<uint8_t>(s[1]);
        const uint8_t b2 = static_cast<uint8_t>(s[2]);
        const uint8_t b3 = static_cast<uint8_t>(s[3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                                ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                *out_cp = cp;
                return 4;
            }
        }
    }
    *out_cp = 0xFFFFFFFFu;
    return 1;
}

enum class CpClass : uint8_t {
    NL     = 0,
    WS     = 1,
    LETTER = 2,
    DIGIT  = 3,
    OTHER  = 4
};

CpClass classify_codepoint(uint32_t cp) noexcept {
    if (cp == 0xFFFFFFFFu) return CpClass::OTHER;
    if (cp == '\n' || cp == '\r') return CpClass::NL;
    if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f' || cp == 0xA0u ||
        (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x3000u) {
        return CpClass::WS;
    }
    if ((cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u)) {
        return CpClass::DIGIT;
    }
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
        return CpClass::LETTER;
    }
    if (cp >= 0xC0u) {
        if (cp <= 0x2AFu && cp != 0xD7u && cp != 0xF7u) return CpClass::LETTER;
        if (cp >= 0x0370u && cp <= 0x1FFFu) return CpClass::LETTER; // Greek, Cyrillic, Semitic, Indic
        if (cp >= 0x3040u && cp <= 0xD7AFu) return CpClass::LETTER; // Hiragana, Katakana, CJK, Hangul
    }
    return CpClass::OTHER;
}

char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

size_t match_contraction_len(const char* s, size_t rem) noexcept {
    if (rem < 2 || s[0] != '\'') return 0;
    const char c1 = ascii_lower(s[1]);
    if (rem >= 3) {
        const char c2 = ascii_lower(s[2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2;
    }
    return 0;
}

// Partition s[0..rem) into GPT-2 / Llama-3 / Qwen pre-token pieces (guaranteed 1 <= len <= 252)
size_t next_gpt2_pretoken_len(const char* s, size_t rem, uint8_t digit_group) noexcept {
    constexpr size_t kMaxPiece = 252;
    if (rem == 0) return 0;

    const size_t clen = match_contraction_len(s, rem);
    if (clen > 0) return clen;

    uint32_t cp0 = 0;
    const size_t n0 = decode_utf8_cp(s, rem, &cp0);
    const CpClass k0 = classify_codepoint(cp0);

    // Optional single ASCII space attached to following Letter / Digit (GPT-2) / Punctuation
    if (s[0] == ' ' && rem > 1) {
        uint32_t cp1 = 0;
        const size_t n1 = decode_utf8_cp(s + 1, rem - 1, &cp1);
        const CpClass k1 = classify_codepoint(cp1);
        if (k1 == CpClass::LETTER || k1 == CpClass::OTHER || (k1 == CpClass::DIGIT && digit_group == 0)) {
            size_t cur = 1 + n1;
            while (cur < rem) {
                uint32_t cpx = 0;
                const size_t nx = decode_utf8_cp(s + cur, rem - cur, &cpx);
                if (classify_codepoint(cpx) != k1 || cur + nx > kMaxPiece) break;
                cur += nx;
            }
            return cur;
        }
    }

    if (k0 == CpClass::LETTER || k0 == CpClass::OTHER) {
        size_t cur = n0;
        while (cur < rem) {
            uint32_t cpx = 0;
            const size_t nx = decode_utf8_cp(s + cur, rem - cur, &cpx);
            if (classify_codepoint(cpx) != k0 || cur + nx > kMaxPiece) break;
            cur += nx;
        }
        return cur;
    }

    if (k0 == CpClass::DIGIT) {
        const size_t max_digits = (digit_group > 0) ? digit_group : kMaxPiece;
        size_t cur = n0;
        size_t cnt = 1;
        while (cur < rem && cnt < max_digits) {
            uint32_t cpx = 0;
            const size_t nx = decode_utf8_cp(s + cur, rem - cur, &cpx);
            if (classify_codepoint(cpx) != CpClass::DIGIT || cur + nx > kMaxPiece) break;
            cur += nx;
            cnt++;
        }
        return cur;
    }

    if (k0 == CpClass::NL) {
        size_t cur = n0;
        while (cur < rem) {
            uint32_t cpx = 0;
            const size_t nx = decode_utf8_cp(s + cur, rem - cur, &cpx);
            if (classify_codepoint(cpx) != CpClass::NL || cur + nx > kMaxPiece) break;
            cur += nx;
        }
        return cur;
    }

    // Non-newline whitespace run: implement GPT-2 \s+(?!\S)|\s+ so the final ' ' attaches to the next word
    size_t cur = n0;
    size_t prev = 0;
    bool last_was_ascii_space = (s[0] == ' ');
    while (cur < rem) {
        uint32_t cpx = 0;
        const size_t nx = decode_utf8_cp(s + cur, rem - cur, &cpx);
        const CpClass kx = classify_codepoint(cpx);
        if (kx != CpClass::WS) {
            if (prev > 0 && last_was_ascii_space &&
                (kx == CpClass::LETTER || kx == CpClass::OTHER ||
                 (kx == CpClass::DIGIT && digit_group == 0))) {
                return prev;
            }
            break;
        }
        if (cur + nx > kMaxPiece) break;
        prev = cur;
        last_was_ascii_space = (nx == 1 && s[cur] == ' ');
        cur += nx;
    }
    return cur;
}

bool sv_contains_ci(GgufStrView sv, const char* needle) noexcept {
    if (!sv.ptr || sv.len == 0 || !needle) return false;
    const size_t nlen = std::strlen(needle);
    if (nlen == 0 || sv.len < nlen) return false;
    for (size_t i = 0; i + nlen <= static_cast<size_t>(sv.len); ++i) {
        bool ok = true;
        for (size_t j = 0; j < nlen; ++j) {
            if (ascii_lower(sv.ptr[i + j]) != ascii_lower(needle[j])) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

} // namespace

bool Tokenizer::init(const GgufReader& gguf, StaticArena& arena) noexcept {
    for (int i = 0; i < 256; ++i) byte_ids_[i] = -1;
    for (int i = 0; i < 512; ++i) cp_to_byte_[i] = -1;

    // Build exact GPT-2 byte <-> unicode bijection
    uint16_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint16_t cp = printable ? static_cast<uint16_t>(b) : extra++;
        byte_to_cp_[b]  = cp;
        cp_to_byte_[cp] = static_cast<int16_t>(b);
    }

    GgufStrView model_sv{};
    if (gguf.get_str("tokenizer.ggml.model", &model_sv)) {
        if (model_sv.len == 5 && std::memcmp(model_sv.ptr, "llama", 5) == 0) {
            kind_             = TokModelKind::SPM_BPE;
            add_space_prefix_ = true;
        } else if ((model_sv.len == 5 && std::memcmp(model_sv.ptr, "gemma", 5) == 0) ||
                   (model_sv.len == 2 && std::memcmp(model_sv.ptr, "t5", 2) == 0)) {
            kind_             = TokModelKind::SPM_BPE;
            add_space_prefix_ = false;
        } else {
            kind_             = TokModelKind::GPT2_BPE;
            add_space_prefix_ = false;
        }
    }
    (void)gguf.get_bool("tokenizer.ggml.add_space_prefix", &add_space_prefix_);

    digit_group_ = 0;
    GgufStrView pre_sv{};
    if (gguf.get_str("tokenizer.ggml.pre", &pre_sv)) {
        if (sv_contains_ci(pre_sv, "qwen") || sv_contains_ci(pre_sv, "deepseek")) {
            digit_group_ = 1;
        } else if (sv_contains_ci(pre_sv, "llama") || sv_contains_ci(pre_sv, "smollm")) {
            digit_group_ = 3;
        }
    }

    (void)gguf.get_i32("tokenizer.ggml.bos_token_id", &bos_id_);
    (void)gguf.get_i32("tokenizer.ggml.eos_token_id", &eos_id_);
    (void)gguf.get_i32("tokenizer.ggml.unknown_token_id", &unk_id_);

    const GgufKvEntry* tok_kv = gguf.find_kv("tokenizer.ggml.tokens");
    if (!tok_kv || tok_kv->type != GgufValType::ARRAY || tok_kv->arr_elem_type != GgufValType::STRING) {
        return false;
    }
    n_vocab_ = static_cast<uint32_t>(tok_kv->arr_count);
    if (n_vocab_ == 0) return false;

    const GgufKvEntry* score_kv = gguf.find_kv("tokenizer.ggml.scores");
    const uint8_t* scores_raw   = (score_kv && score_kv->type == GgufValType::ARRAY &&
                                   score_kv->arr_elem_type == GgufValType::FLOAT32 &&
                                   score_kv->arr_count == n_vocab_)
                                      ? score_kv->val_ptr
                                      : nullptr;

    const GgufKvEntry* ttype_kv = gguf.find_kv("tokenizer.ggml.token_type");
    const uint8_t* ttypes_raw   = (ttype_kv && ttype_kv->type == GgufValType::ARRAY &&
                                   (ttype_kv->arr_elem_type == GgufValType::INT32 ||
                                    ttype_kv->arr_elem_type == GgufValType::UINT32) &&
                                   ttype_kv->arr_count == n_vocab_)
                                      ? ttype_kv->val_ptr
                                      : nullptr;

    const uint32_t ht_cap = pow2_ceil(n_vocab_ * 2 + 32);
    vocab_ht_mask_ = ht_cap - 1;
    vocab_         = arena.alloc_array<VocabEntry>(n_vocab_);
    vocab_ht_      = arena.alloc_array<uint32_t>(ht_cap);
    special_ids_   = arena.alloc_array<uint32_t>(n_vocab_);
    if (!vocab_ || !vocab_ht_ || !special_ids_) return false;
    std::memset(vocab_ht_, 0xFF, ht_cap * sizeof(uint32_t));

    n_special_ = 0;
    const uint8_t* p = tok_kv->val_ptr;
    for (uint32_t i = 0; i < n_vocab_; ++i) {
        uint64_t slen = 0;
        std::memcpy(&slen, p, sizeof(uint64_t));
        p += sizeof(uint64_t);
        if (slen > 0xFFFFFFFFULL) return false;
        const char* sptr = reinterpret_cast<const char*>(p);
        p += static_cast<size_t>(slen);

        int32_t tt = 1;
        if (ttypes_raw) {
            std::memcpy(&tt, ttypes_raw + static_cast<size_t>(i) * sizeof(int32_t), sizeof(int32_t));
        }
        float sc = -static_cast<float>(i);
        if (scores_raw) {
            std::memcpy(&sc, scores_raw + static_cast<size_t>(i) * sizeof(float), sizeof(float));
        }

        vocab_[i].str        = sptr;
        vocab_[i].len        = static_cast<uint32_t>(slen);
        vocab_[i].token_type = static_cast<uint8_t>(tt);
        vocab_[i].score      = sc;
        vocab_[i].byte_val   = -1;

        // Detect <0xXX> byte fallback tokens
        if (slen == 6 && sptr[0] == '<' && sptr[1] == '0' && sptr[2] == 'x' && sptr[5] == '>') {
            int hi = hex_nibble(sptr[3]);
            int lo = hex_nibble(sptr[4]);
            if (hi >= 0 && lo >= 0) {
                const int bv = (hi << 4) | lo;
                vocab_[i].byte_val = static_cast<int16_t>(bv);
                byte_ids_[bv]      = static_cast<int32_t>(i);
            }
        } else if (kind_ == TokModelKind::GPT2_BPE && slen <= 2) {
            uint32_t cp = 0;
            if (decode_utf8_cp(sptr, static_cast<size_t>(slen), &cp) == slen && cp < 512 &&
                cp_to_byte_[cp] >= 0) {
                byte_ids_[cp_to_byte_[cp]] = static_cast<int32_t>(i);
            }
        } else if (slen == 1) {
            const uint8_t bv = static_cast<uint8_t>(sptr[0]);
            if (byte_ids_[bv] < 0) byte_ids_[bv] = static_cast<int32_t>(i);
        }

        if (vocab_[i].token_type == 3 || vocab_[i].token_type == 4) {
            if (slen >= 2) {
                special_ids_[n_special_++] = i;
            }
        }

        const uint64_t h = fnv1a_64(sptr, static_cast<size_t>(slen));
        uint32_t slot = static_cast<uint32_t>(h) & vocab_ht_mask_;
        while (vocab_ht_[slot] != 0xFFFFFFFFu) {
            if (vocab_[vocab_ht_[slot]].len == slen &&
                std::memcmp(vocab_[vocab_ht_[slot]].str, sptr, static_cast<size_t>(slen)) == 0) {
                break; // Keep earliest token ID on exact duplicate
            }
            slot = (slot + 1) & vocab_ht_mask_;
        }
        if (vocab_ht_[slot] == 0xFFFFFFFFu) {
            vocab_ht_[slot] = i;
        }
    }

    // Parse BPE merges table if present
    const GgufKvEntry* merges_kv = gguf.find_kv("tokenizer.ggml.merges");
    if (merges_kv && merges_kv->type == GgufValType::ARRAY &&
        merges_kv->arr_elem_type == GgufValType::STRING && merges_kv->arr_count > 0) {
        n_merges_ = static_cast<uint32_t>(merges_kv->arr_count);
        const uint32_t mcap = pow2_ceil(n_merges_ * 2 + 32);
        merges_ht_mask_ = mcap - 1;
        merges_ht_      = arena.alloc_array<MergeRule>(mcap);
        if (!merges_ht_) return false;
        for (uint32_t s = 0; s < mcap; ++s) {
            merges_ht_[s].pair_key  = 0xFFFFFFFFFFFFFFFFULL;
            merges_ht_[s].merged_id = -1;
            merges_ht_[s].rank      = 0xFFFFFFFFu;
        }

        const uint8_t* mp = merges_kv->val_ptr;
        char concat_buf[512];
        for (uint32_t r = 0; r < n_merges_; ++r) {
            uint64_t mlen = 0;
            std::memcpy(&mlen, mp, sizeof(uint64_t));
            mp += sizeof(uint64_t);
            const char* mstr = reinterpret_cast<const char*>(mp);
            mp += static_cast<size_t>(mlen);

            // Split on first ASCII space
            size_t sp = 0;
            while (sp < mlen && mstr[sp] != ' ') sp++;
            if (sp == 0 || sp + 1 >= mlen || mlen >= sizeof(concat_buf)) continue;

            const size_t l_len = sp;
            const size_t r_len = static_cast<size_t>(mlen) - sp - 1;
            const int32_t lid  = find_token(mstr, l_len);
            const int32_t rid  = find_token(mstr + sp + 1, r_len);
            if (lid < 0 || rid < 0) continue;

            std::memcpy(concat_buf, mstr, l_len);
            std::memcpy(concat_buf + l_len, mstr + sp + 1, r_len);
            const int32_t mid = find_token(concat_buf, l_len + r_len);
            if (mid < 0) continue;

            const uint64_t pkey = (static_cast<uint64_t>(static_cast<uint32_t>(lid)) << 32) |
                                  static_cast<uint32_t>(rid);
            const uint64_t ph = fnv1a_64(&pkey, sizeof(pkey));
            uint32_t slot = static_cast<uint32_t>(ph) & merges_ht_mask_;
            while (merges_ht_[slot].pair_key != 0xFFFFFFFFFFFFFFFFULL &&
                   merges_ht_[slot].pair_key != pkey) {
                slot = (slot + 1) & merges_ht_mask_;
            }
            if (merges_ht_[slot].pair_key == 0xFFFFFFFFFFFFFFFFULL) {
                merges_ht_[slot].pair_key  = pkey;
                merges_ht_[slot].merged_id = mid;
                merges_ht_[slot].rank      = r;
            }
        }
    }

    return true;
}

int32_t Tokenizer::find_token(const char* s, size_t len) const noexcept {
    if (!vocab_ht_ || len == 0) return -1;
    const uint64_t h = fnv1a_64(s, len);
    uint32_t slot = static_cast<uint32_t>(h) & vocab_ht_mask_;
    for (;;) {
        const uint32_t idx = vocab_ht_[slot];
        if (idx == 0xFFFFFFFFu) return -1;
        if (vocab_[idx].len == len && std::memcmp(vocab_[idx].str, s, len) == 0) {
            return static_cast<int32_t>(idx);
        }
        slot = (slot + 1) & vocab_ht_mask_;
    }
}

int32_t Tokenizer::find_merge(int32_t left_id, int32_t right_id, uint32_t* out_rank) const noexcept {
    if (merges_ht_) {
        const uint64_t pkey = (static_cast<uint64_t>(static_cast<uint32_t>(left_id)) << 32) |
                              static_cast<uint32_t>(right_id);
        const uint64_t ph = fnv1a_64(&pkey, sizeof(pkey));
        uint32_t slot = static_cast<uint32_t>(ph) & merges_ht_mask_;
        for (;;) {
            if (merges_ht_[slot].pair_key == 0xFFFFFFFFFFFFFFFFULL) return -1;
            if (merges_ht_[slot].pair_key == pkey) {
                *out_rank = merges_ht_[slot].rank;
                return merges_ht_[slot].merged_id;
            }
            slot = (slot + 1) & merges_ht_mask_;
        }
    }

    // SentencePiece fallback: look up concatenated string and rank by exact IEEE-754 float score
    const VocabEntry& lv = vocab_[left_id];
    const VocabEntry& rv = vocab_[right_id];
    if (static_cast<size_t>(lv.len) + rv.len >= 512) return -1;
    char buf[512];
    std::memcpy(buf, lv.str, lv.len);
    std::memcpy(buf + lv.len, rv.str, rv.len);
    const int32_t mid = find_token(buf, static_cast<size_t>(lv.len) + rv.len);
    if (mid < 0) return -1;
    const float sc = vocab_[mid].score;
    uint32_t bits = 0;
    std::memcpy(&bits, &sc, sizeof(uint32_t));
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    *out_rank = (ordered == 0u) ? 0xFFFFFFFEu : ~ordered;
    return mid;
}

int32_t Tokenizer::encode_bpe_piece(const char* piece, size_t piece_len, bool prepend_space,
                                    int32_t* out, uint32_t cap) const noexcept {
    if (piece_len == 0 || cap == 0) return 0;
    constexpr uint32_t kMaxSyms = 784;
    int32_t  syms[kMaxSyms];
    int32_t  next_idx[kMaxSyms];
    uint32_t n_syms = 0;

    if (kind_ == TokModelKind::GPT2_BPE) {
        for (size_t i = 0; i < piece_len && n_syms < kMaxSyms; ++i) {
            const uint8_t b = static_cast<uint8_t>(piece[i]);
            char u8[4];
            const size_t ulen = encode_utf8_cp(byte_to_cp_[b], u8);
            int32_t tid = find_token(u8, ulen);
            if (tid < 0) tid = (byte_ids_[b] >= 0) ? byte_ids_[b] : unk_id_;
            syms[n_syms++] = tid;
        }
    } else {
        // SentencePiece: optional leading '▁' + map every ASCII space ' ' to UTF-8 '▁' (0xE2 0x96 0x81)
        char escaped[788];
        size_t elen = 0;
        if (prepend_space) {
            escaped[elen++] = static_cast<char>(0xE2);
            escaped[elen++] = static_cast<char>(0x96);
            escaped[elen++] = static_cast<char>(0x81);
        }
        for (size_t i = 0; i < piece_len && elen + 4 <= sizeof(escaped); ++i) {
            if (piece[i] == ' ') {
                escaped[elen++] = static_cast<char>(0xE2);
                escaped[elen++] = static_cast<char>(0x96);
                escaped[elen++] = static_cast<char>(0x81);
            } else {
                escaped[elen++] = piece[i];
            }
        }
        size_t ci = 0;
        while (ci < elen && n_syms < kMaxSyms) {
            uint32_t dummy_cp = 0;
            const size_t cplen = decode_utf8_cp(escaped + ci, elen - ci, &dummy_cp);
            const int32_t tid  = find_token(escaped + ci, cplen);
            if (tid >= 0) {
                syms[n_syms++] = tid;
            } else {
                for (size_t bi = 0; bi < cplen && n_syms < kMaxSyms; ++bi) {
                    const uint8_t bv = static_cast<uint8_t>(escaped[ci + bi]);
                    syms[n_syms++]   = (byte_ids_[bv] >= 0) ? byte_ids_[bv] : unk_id_;
                }
            }
            ci += cplen;
        }
    }

    for (uint32_t i = 0; i < n_syms; ++i) {
        next_idx[i] = (i + 1 < n_syms) ? static_cast<int32_t>(i + 1) : -1;
    }

    // Greedy best-rank BPE merge loop
    while (n_syms > 1) {
        uint32_t best_rank   = 0xFFFFFFFFu;
        int32_t  best_pos    = -1;
        int32_t  best_merged = -1;

        for (int32_t cur = 0; cur >= 0 && next_idx[cur] >= 0; cur = next_idx[cur]) {
            const int32_t nxt = next_idx[cur];
            uint32_t rnk = 0xFFFFFFFFu;
            const int32_t mid = find_merge(syms[cur], syms[nxt], &rnk);
            if (mid >= 0 && rnk < best_rank) {
                best_rank   = rnk;
                best_pos    = cur;
                best_merged = mid;
            }
        }
        if (best_pos < 0) break;
        const int32_t nxt  = next_idx[best_pos];
        syms[best_pos]     = best_merged;
        next_idx[best_pos] = next_idx[nxt];
    }

    uint32_t emitted = 0;
    for (int32_t cur = 0; cur >= 0 && n_syms > 0; cur = next_idx[cur]) {
        if (emitted >= cap) break;
        out[emitted++] = syms[cur];
    }
    return static_cast<int32_t>(emitted);
}

int32_t Tokenizer::encode_segment(const char* seg, size_t seg_len, bool prepend_space,
                                  int32_t* out, uint32_t cap) const noexcept {
    if (seg_len == 0 || cap == 0) return 0;

    uint32_t total_out = 0;
    size_t   pos       = 0;

    if (kind_ == TokModelKind::GPT2_BPE) {
        while (pos < seg_len && total_out < cap) {
            const size_t piece_len = next_gpt2_pretoken_len(seg + pos, seg_len - pos, digit_group_);
            if (piece_len == 0) break;
            const int32_t n = encode_bpe_piece(seg + pos, piece_len, false,
                                               out + total_out, cap - total_out);
            if (n > 0) total_out += static_cast<uint32_t>(n);
            pos += piece_len;
        }
        return static_cast<int32_t>(total_out);
    }

    // SentencePiece BPE: chunk long segments preferentially at ASCII space boundaries (<= 256 bytes)
    while (pos < seg_len && total_out < cap) {
        size_t chunk_len = seg_len - pos;
        if (chunk_len > 252) {
            size_t last_sp = 0;
            for (size_t k = 1; k <= 252; ++k) {
                if (seg[pos + k] == ' ') last_sp = k;
            }
            if (last_sp > 0) {
                chunk_len = last_sp;
            } else {
                chunk_len = 252;
                size_t ext = 0;
                while (ext < 3 && chunk_len < seg_len - pos &&
                       (static_cast<uint8_t>(seg[pos + chunk_len]) & 0xC0u) == 0x80u) {
                    chunk_len++;
                    ext++;
                }
            }
        }

        const int32_t n = encode_bpe_piece(seg + pos, chunk_len, (pos == 0) && prepend_space,
                                           out + total_out, cap - total_out);
        if (n > 0) total_out += static_cast<uint32_t>(n);
        pos += chunk_len;
    }

    return static_cast<int32_t>(total_out);
}

int32_t Tokenizer::encode(const char* text, size_t text_len, bool add_bos,
                          int32_t* out_tokens, uint32_t max_tokens) const noexcept {
    if (!out_tokens || max_tokens == 0) return MOKSHA_ERR_INVALID_ARG;
    uint32_t count = 0;
    if (add_bos && bos_id_ >= 0) {
        out_tokens[count++] = bos_id_;
    }
    if (!text || text_len == 0) return static_cast<int32_t>(count);

    size_t seg_start = 0;
    size_t i = 0;
    while (i < text_len && count < max_tokens) {
        // Check longest-matching special/control token at position i
        int32_t matched_special = -1;
        size_t  matched_len     = 0;
        for (uint32_t s = 0; s < n_special_; ++s) {
            const uint32_t tid = special_ids_[s];
            const size_t slen  = vocab_[tid].len;
            if (slen > matched_len && i + slen <= text_len &&
                std::memcmp(text + i, vocab_[tid].str, slen) == 0) {
                matched_special = static_cast<int32_t>(tid);
                matched_len     = slen;
            }
        }

        if (matched_special >= 0) {
            if (i > seg_start) {
                const bool prep_sp = (seg_start == 0 && kind_ == TokModelKind::SPM_BPE && add_space_prefix_);
                const int32_t n = encode_segment(text + seg_start, i - seg_start, prep_sp,
                                                 out_tokens + count, max_tokens - count);
                if (n > 0) count += static_cast<uint32_t>(n);
            }
            if (count < max_tokens) {
                out_tokens[count++] = matched_special;
            }
            i += matched_len;
            seg_start = i;
        } else {
            ++i;
        }
    }

    if (seg_start < text_len && count < max_tokens) {
        const bool prep_sp = (seg_start == 0 && kind_ == TokModelKind::SPM_BPE && add_space_prefix_);
        const int32_t n = encode_segment(text + seg_start, text_len - seg_start, prep_sp,
                                         out_tokens + count, max_tokens - count);
        if (n > 0) count += static_cast<uint32_t>(n);
    }

    return static_cast<int32_t>(count);
}

int32_t Tokenizer::decode_one(int32_t token_id, char* out_buf, size_t buf_cap) const noexcept {
    if (!out_buf || buf_cap == 0 || token_id < 0 || static_cast<uint32_t>(token_id) >= n_vocab_) {
        return MOKSHA_ERR_INVALID_ARG;
    }
    const VocabEntry& ve = vocab_[token_id];
    if (ve.token_type == 3) {
        out_buf[0] = '\0';
        return 0; // Control tokens render empty unless explicitly requested
    }
    if (ve.byte_val >= 0) {
        out_buf[0] = static_cast<char>(static_cast<uint8_t>(ve.byte_val));
        if (buf_cap > 1) out_buf[1] = '\0';
        return 1;
    }

    size_t out_len = 0;
    if (kind_ == TokModelKind::GPT2_BPE) {
        size_t pos = 0;
        while (pos < ve.len && out_len < buf_cap) {
            uint32_t cp = 0;
            const size_t n = decode_utf8_cp(ve.str + pos, ve.len - pos, &cp);
            if (cp < 512 && cp_to_byte_[cp] >= 0) {
                out_buf[out_len++] = static_cast<char>(static_cast<uint8_t>(cp_to_byte_[cp]));
            } else {
                for (size_t k = 0; k < n && out_len < buf_cap; ++k) {
                    out_buf[out_len++] = ve.str[pos + k];
                }
            }
            pos += n;
        }
    } else {
        size_t pos = 0;
        while (pos < ve.len && out_len < buf_cap) {
            if (pos + 3 <= ve.len && static_cast<uint8_t>(ve.str[pos]) == 0xE2u &&
                static_cast<uint8_t>(ve.str[pos + 1]) == 0x96u &&
                static_cast<uint8_t>(ve.str[pos + 2]) == 0x81u) {
                out_buf[out_len++] = ' ';
                pos += 3;
            } else {
                out_buf[out_len++] = ve.str[pos++];
            }
        }
    }
    if (out_len < buf_cap) out_buf[out_len] = '\0';
    return static_cast<int32_t>(out_len);
}

} // namespace moksha
