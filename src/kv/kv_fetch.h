#ifndef MOKSHA_KV_FETCH_H
#define MOKSHA_KV_FETCH_H

#include "src/core/arena.h"

namespace moksha {

// ============================================================================
// KVFetch 64-Bit Rotated Hyperplane Sign-Sketch Recall Index (arXiv:2610.08811)
// Stores a 64-bit sign sketch of FWHT-rotated keys (8 bytes/pos/head) for
// sub-linear POPCNT top-M semantic position recall in long-context attention,
// paired with StreamingLLM initial sink tokens + recent local causal window.
// ============================================================================
class KvFetchIndex {
public:
    static constexpr uint32_t kMaxRecallM = 512;

    KvFetchIndex() noexcept = default;

    bool init(uint32_t n_layers, uint32_t n_kv_heads, uint32_t max_seq_len,
              StaticArena& arena) noexcept;
    void reset() noexcept;

    size_t footprint_bytes() const noexcept {
        return static_cast<size_t>(n_layers_) * n_kv_heads_ * max_seq_len_ * sizeof(uint64_t);
    }

    void record_key_sketch(uint32_t layer, uint32_t kv_head, uint32_t pos,
                           const float* k_rot, uint32_t head_dim) noexcept;

    // Select up to top_m positions in [start_t .. seq_pos] combining:
    //   1. Attention sinks [start_t .. start_t + sink_n - 1]
    //   2. Top POPCNT-matching distant positions in [mid_begin .. mid_end)
    //   3. Recent local window [seq_pos - local_n + 1 .. seq_pos]
    // Output positions in out_positions[0 .. returned_count - 1] are sorted ascending!
    uint32_t select_sparse_positions(uint32_t layer, uint32_t kv_head,
                                     uint32_t start_t, uint32_t seq_pos,
                                     const float* q_rot, uint32_t head_dim,
                                     uint32_t top_m, uint32_t* out_positions) const noexcept;

    // Legacy helper over [0 .. seq_len)
    uint32_t top_matching_positions(uint32_t layer, uint32_t kv_head, uint32_t seq_len,
                                    const float* q_rot, uint32_t head_dim, uint32_t top_m,
                                    uint32_t* out_positions) const noexcept;

private:
    static uint64_t pack_sign_sketch64(const float* v_rot, uint32_t dim) noexcept;

    uint32_t  n_layers_    = 0;
    uint32_t  n_kv_heads_  = 0;
    uint32_t  max_seq_len_ = 0;
    uint64_t* sketches_    = nullptr; // 64 sign bits per (layer, kv_head, pos)
};

} // namespace moksha

#endif // MOKSHA_KV_FETCH_H
