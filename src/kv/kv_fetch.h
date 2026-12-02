#ifndef MOKSHA_KV_FETCH_H
#define MOKSHA_KV_FETCH_H

#include "src/core/arena.h"

namespace moksha {

// ============================================================================
// KVFetch 64-Bit Rotated Hyperplane Sign-Sketch Recall Index (arXiv:2610.08811)
// Stores a 64-bit sign sketch of FWHT-rotated keys (8 bytes/pos/head) for
// sub-linear POPCNT O(N log M) min-heap semantic position recall in long-context
// attention, paired with StreamingLLM initial sink tokens + recent local window.
// Skips allocation on non-attention (Gated DeltaNet) layers and bounds SWA rings.
// ============================================================================
class KvFetchIndex {
public:
    // Maximum sparse-recall budget M (MaxRecall). 1024 positions is ~0.1% of a 1M-token
    // context and keeps the per-head scratch (uint8 scores + uint32 positions) at 5 KiB.
    static constexpr uint32_t kMaxRecallM = 1024;

    KvFetchIndex() noexcept = default;

    bool init(uint32_t n_layers, uint32_t n_kv_heads, uint32_t max_seq_len,
              StaticArena& arena) noexcept;
    bool init_per_layer(uint32_t n_layers, uint32_t n_kv_heads, const uint32_t* layer_caps,
                        StaticArena& arena) noexcept;
    void reset() noexcept;

    size_t footprint_bytes() const noexcept {
        return total_pos_slots_ * static_cast<size_t>(n_kv_heads_) * sizeof(uint64_t);
    }

    void record_key_sketch(uint32_t layer, uint32_t kv_head, uint32_t pos,
                           const float* k_rot, uint32_t head_dim) noexcept;

    uint32_t select_sparse_positions(uint32_t layer, uint32_t kv_head,
                                     uint32_t start_t, uint32_t seq_pos,
                                     const float* q_rot, uint32_t head_dim,
                                     uint32_t top_m, uint32_t* out_positions) const noexcept;

    uint32_t top_matching_positions(uint32_t layer, uint32_t kv_head, uint32_t seq_len,
                                    const float* q_rot, uint32_t head_dim, uint32_t top_m,
                                    uint32_t* out_positions) const noexcept;

private:
    static uint64_t pack_sign_sketch64(const float* v_rot, uint32_t dim) noexcept;

    uint32_t  n_layers_        = 0;
    uint32_t  n_kv_heads_      = 0;
    size_t    total_pos_slots_ = 0;
    uint32_t* layer_caps_      = nullptr;
    size_t*   layer_offsets_   = nullptr; // Base position offset per layer (multiplied by n_kv_heads_)
    uint64_t* sketches_        = nullptr; // 64 sign bits per (layer_head_offset + pos)
};

} // namespace moksha

#endif // MOKSHA_KV_FETCH_H
