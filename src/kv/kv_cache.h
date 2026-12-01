#ifndef MOKSHA_KV_CACHE_H
#define MOKSHA_KV_CACHE_H

#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/core/threadpool.h"
#include "src/gguf/arch_registry.h"
#include "src/kernels/dispatch.h"
#include "src/kv/kv_fetch.h"
#include "src/kv/turbo_roto_kv.h"

namespace moksha {

// ============================================================================
// Multi-Resolution Hybrid Context Memory (KvCache)
//   - Rotated-domain SIMD TurboQuant / Roto4 / Roto3 / FP16 KV storage
//   - Sliding Window Attention (SWA) circular ring buffer when swa_window > 0
//   - Gated DeltaNet (GDN) linear recurrent state [d_k x d_v] with transactional
//     speculative checkpoint/rollback ring (DRAFTER_REFRESH_SPEC.md §9.4!)
//   - KVFetch 16-bit positional recall index
// ============================================================================
class KvCache {
public:
    static constexpr uint32_t kMaxSpecSnapshots = 16;

    KvCache() noexcept = default;

    bool init(const ModelHParams& hp, uint32_t max_seq_len, moksha_kv_mode_t mode,
              StaticArena& arena) noexcept;
    void reset() noexcept;

    uint32_t         seq_len() const noexcept { return cur_pos_; }
    uint32_t         max_seq_len() const noexcept { return max_seq_len_; }
    moksha_kv_mode_t mode() const noexcept { return mode_; }
    size_t           footprint_bytes() const noexcept { return kv_bytes_total_; }
    const KvFetchIndex& fetch_index() const noexcept { return fetch_idx_; }

    // Transactional rollback to target_pos (truncates KV cursor and restores GDN recurrent state
    // if checkpointed)
    bool checkpoint_state(uint32_t slot_id) noexcept;
    bool rollback_to(uint32_t target_pos, int32_t restore_gdn_slot = -1) noexcept;

    // Store (K, V) at seq_pos for layer (rotates & quantizes via TurboQuant / Roto4!)
    void store_kv(uint32_t layer, uint32_t seq_pos, const float* k_heads, const float* v_heads) noexcept;

    // Online-Softmax GQA / SWA Flash-Decode (computes all n_heads in parallel, rotated domain!)
    void attention_decode(uint32_t layer, uint32_t seq_pos, const KernelTable& kernels,
                          ThreadPool& pool, const float* q_heads, float* attn_out) noexcept;

    // Gated DeltaNet linear recurrent step for hybrid layers: S <- decay * S + k * (v - S^T k)^T
    void gdn_step_and_query(uint32_t layer, const float* q_heads, const float* k_heads,
                            const float* v_heads, float decay_beta, float* attn_out) noexcept;

    void advance_pos(uint32_t delta = 1) noexcept { cur_pos_ += delta; }

private:
    uint8_t* key_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) noexcept {
        return k_pool_ + ((static_cast<size_t>(layer) * ring_cap_ + ring_pos) * hp_.n_kv_heads + kv_head) * vec_bytes_;
    }
    const uint8_t* key_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) const noexcept {
        return k_pool_ + ((static_cast<size_t>(layer) * ring_cap_ + ring_pos) * hp_.n_kv_heads + kv_head) * vec_bytes_;
    }
    uint8_t* val_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) noexcept {
        return v_pool_ + ((static_cast<size_t>(layer) * ring_cap_ + ring_pos) * hp_.n_kv_heads + kv_head) * vec_bytes_;
    }
    const uint8_t* val_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) const noexcept {
        return v_pool_ + ((static_cast<size_t>(layer) * ring_cap_ + ring_pos) * hp_.n_kv_heads + kv_head) * vec_bytes_;
    }

    ModelHParams     hp_{};
    moksha_kv_mode_t mode_           = MOKSHA_KV_ROTO4;
    uint32_t         max_seq_len_    = 0;
    uint32_t         ring_cap_       = 0; // Equal to swa_window if SWA active, else max_seq_len
    uint32_t         cur_pos_        = 0;
    size_t           vec_bytes_      = 0;
    size_t           kv_bytes_total_ = 0;

    uint8_t*         k_pool_         = nullptr;
    uint8_t*         v_pool_         = nullptr;

    // Optional Gated DeltaNet recurrent state + speculative checkpoint slots
    float*           gdn_state_      = nullptr; // [n_gdn_layers * n_kv_heads * head_dim * head_dim]
    float*           gdn_snapshots_  = nullptr; // [kMaxSpecSnapshots * gdn_total_floats]
    size_t           gdn_floats_     = 0;
    uint32_t         snap_pos_[kMaxSpecSnapshots]{};

    KvFetchIndex     fetch_idx_;
};

} // namespace moksha

#endif // MOKSHA_KV_CACHE_H
