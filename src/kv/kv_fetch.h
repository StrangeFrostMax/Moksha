#ifndef MOKSHA_KV_FETCH_H
#define MOKSHA_KV_FETCH_H

#include "src/core/arena.h"

namespace moksha {

// ============================================================================
// KVFetch Compact 4-Bit Positional Key-Sketch Index (arXiv:2610.08811)
// Stores a 16-dim 1-bit/4-bit sign sketch of rotated keys (2 bytes/pos/head)
// for rapid top-M verbatim-copy position recall in ultra-long contexts.
// ============================================================================
class KvFetchIndex {
public:
    KvFetchIndex() noexcept = default;

    bool init(uint32_t n_layers, uint32_t n_kv_heads, uint32_t max_seq_len,
              StaticArena& arena) noexcept;
    void reset() noexcept;

    void record_key_sketch(uint32_t layer, uint32_t kv_head, uint32_t pos,
                           const float* k_rot) noexcept;

    // Score Hamming/sign agreement between q_rot[0..15] and stored key sketches in [0..seq_len)
    uint32_t top_matching_positions(uint32_t layer, uint32_t kv_head, uint32_t seq_len,
                                    const float* q_rot, uint32_t top_m,
                                    uint32_t* out_positions) const noexcept;

private:
    uint32_t  n_layers_    = 0;
    uint32_t  n_kv_heads_  = 0;
    uint32_t  max_seq_len_ = 0;
    uint16_t* sketches_    = nullptr; // 16 sign bits per (layer, kv_head, pos)
};

} // namespace moksha

#endif // MOKSHA_KV_FETCH_H
