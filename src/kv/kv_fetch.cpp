#include "src/kv/kv_fetch.h"

namespace moksha {

bool KvFetchIndex::init(uint32_t n_layers, uint32_t n_kv_heads, uint32_t max_seq_len,
                        StaticArena& arena) noexcept {
    n_layers_    = n_layers;
    n_kv_heads_  = n_kv_heads;
    max_seq_len_ = max_seq_len;
    const size_t total = static_cast<size_t>(n_layers) * n_kv_heads * max_seq_len;
    sketches_ = arena.alloc_array<uint16_t>(total);
    return sketches_ != nullptr;
}

void KvFetchIndex::reset() noexcept {
    if (sketches_) {
        std::memset(sketches_, 0, static_cast<size_t>(n_layers_) * n_kv_heads_ * max_seq_len_ * sizeof(uint16_t));
    }
}

void KvFetchIndex::record_key_sketch(uint32_t layer, uint32_t kv_head, uint32_t pos,
                                     const float* k_rot) noexcept {
    if (!sketches_ || pos >= max_seq_len_) return;
    uint16_t bits = 0;
    for (uint32_t i = 0; i < 16; ++i) {
        if (k_rot[i] >= 0.0f) bits |= static_cast<uint16_t>(1u << i);
    }
    sketches_[(static_cast<size_t>(layer) * n_kv_heads_ + kv_head) * max_seq_len_ + pos] = bits;
}

uint32_t KvFetchIndex::top_matching_positions(uint32_t layer, uint32_t kv_head, uint32_t seq_len,
                                              const float* q_rot, uint32_t top_m,
                                              uint32_t* out_positions) const noexcept {
    if (!sketches_ || seq_len == 0 || !out_positions) return 0;
    if (seq_len > max_seq_len_) seq_len = max_seq_len_;
    if (top_m > seq_len) top_m = seq_len;

    uint16_t qbits = 0;
    for (uint32_t i = 0; i < 16; ++i) {
        if (q_rot[i] >= 0.0f) qbits |= static_cast<uint16_t>(1u << i);
    }

    const uint16_t* row = sketches_ + (static_cast<size_t>(layer) * n_kv_heads_ + kv_head) * max_seq_len_;
    uint8_t best_scores[64] = {};
    if (top_m > 64) top_m = 64;

    uint32_t filled = 0;
    for (uint32_t p = 0; p < seq_len; ++p) {
        const uint16_t match_bits = static_cast<uint16_t>(~(qbits ^ row[p]));
#if defined(__GNUC__) || defined(__clang__)
        const uint8_t score = static_cast<uint8_t>(__builtin_popcount(match_bits));
#else
        uint8_t score = 0;
        for (int b = 0; b < 16; ++b) score += (match_bits >> b) & 1u;
#endif
        if (filled < top_m) {
            out_positions[filled] = p;
            best_scores[filled]   = score;
            filled++;
        } else {
            uint32_t min_i = 0;
            for (uint32_t i = 1; i < filled; ++i) {
                if (best_scores[i] < best_scores[min_i]) min_i = i;
            }
            if (score > best_scores[min_i]) {
                out_positions[min_i] = p;
                best_scores[min_i]   = score;
            }
        }
    }
    return filled;
}

} // namespace moksha
