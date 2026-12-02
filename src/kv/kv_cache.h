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
//   - Lossless FP16 Protected Attention Sinks [0..3] + 16-token Local Window
//     (backed by a 32-slot rollback-safe ring) + SIMD Rotated-Domain Roto4 /
//     Roto3 / Asymmetric Turbo3 (+QJL Key residual) long-range KV storage!
//   - Zero KV / Sketch allocation on Gated DeltaNet recurrent layers; exact
//     sliding-window ring sizing on hybrid SWA layers (Gemma-4, Llama-4 iRoPE)
//   - Compacted GDN S_t + causal conv1d state with transactional rollback
// ============================================================================
class KvCache {
public:
    static constexpr uint32_t kMaxSpecSnapshots = 8;
    static constexpr uint32_t kMaxHeadDim       = 1024;
    static constexpr uint32_t kExactSinkSlots   = 4;
    static constexpr uint32_t kExactLocalWindow = 16;
    static constexpr uint32_t kExactLocalRing   = 32; // >= kExactLocalWindow + kMaxSpecSnapshots -> rollback-safe!
    static constexpr uint32_t kExactSlotsPerLayer = kExactSinkSlots + kExactLocalRing;

    static size_t estimate_arena_bytes(const ModelHParams& hp, uint32_t max_seq_len,
                                       moksha_kv_mode_t mode) noexcept;

    KvCache() noexcept = default;

    bool init(const ModelHParams& hp, uint32_t max_seq_len, moksha_kv_mode_t mode,
              StaticArena& arena, uint32_t sparse_top_m = 0) noexcept;
    void reset() noexcept;
    // Clamps to KvFetchIndex::kMaxRecallM (1024): a budget above the cap would otherwise be
    // silently truncated deep inside the recall index, so it is normalised once at open time.
    void set_sparse_top_m(uint32_t top_m) noexcept {
        sparse_top_m_ = (top_m > KvFetchIndex::kMaxRecallM) ? KvFetchIndex::kMaxRecallM : top_m;
    }
    uint32_t sparse_top_m() const noexcept { return sparse_top_m_; }
    static constexpr uint32_t kMaxRecall() noexcept { return KvFetchIndex::kMaxRecallM; }

    uint32_t            seq_len() const noexcept { return cur_pos_; }
    uint32_t            max_seq_len() const noexcept { return max_seq_len_; }
    moksha_kv_mode_t    mode() const noexcept { return requested_mode_; }
    size_t              footprint_bytes() const noexcept { return kv_bytes_total_; }
    const KvFetchIndex& fetch_index() const noexcept { return fetch_idx_; }

    bool checkpoint_state(uint32_t slot_id) noexcept;
    bool rollback_to(uint32_t target_pos, int32_t restore_gdn_slot = -1) noexcept;

    void store_kv(uint32_t layer, uint32_t seq_pos, const float* k_heads, const float* v_heads) noexcept;

    void attention_decode(uint32_t layer, uint32_t seq_pos, const KernelTable& kernels,
                          ThreadPool& pool, const float* q_heads, float* attn_out) noexcept;

    void gdn_conv1d_silu_inplace(uint32_t layer, float* x_inout, uint32_t conv_channels,
                                 const float* conv_weight, const float* conv_bias) noexcept;

    void gdn_step_and_query(uint32_t layer, const float* q_heads, const float* k_heads,
                            const float* v_heads, const float* alpha_per_head,
                            const float* beta_per_head, float default_decay,
                            const float* z_gate, const float* ssm_norm_f32,
                            bool l2_norm_q, float* attn_out,
                            ThreadPool* pool = nullptr) noexcept;

    void advance_pos(uint32_t delta = 1) noexcept { cur_pos_ += delta; }

private:
    uint8_t* key_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) noexcept {
        return k_pool_ + ((layer_pos_offsets_[layer] + ring_pos) * hp_.n_kv_heads + kv_head) * k_vec_bytes_;
    }
    const uint8_t* key_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) const noexcept {
        return k_pool_ + ((layer_pos_offsets_[layer] + ring_pos) * hp_.n_kv_heads + kv_head) * k_vec_bytes_;
    }
    uint8_t* val_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) noexcept {
        return v_pool_ + ((layer_pos_offsets_[layer] + ring_pos) * hp_.n_kv_heads + kv_head) * v_vec_bytes_;
    }
    const uint8_t* val_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) const noexcept {
        return v_pool_ + ((layer_pos_offsets_[layer] + ring_pos) * hp_.n_kv_heads + kv_head) * v_vec_bytes_;
    }

    uint16_t* exact_k_ptr(uint32_t attn_idx, uint32_t slot, uint32_t kv_head) noexcept {
        return exact_k_fp16_ +
               ((static_cast<size_t>(attn_idx) * kExactSlotsPerLayer + slot) * hp_.n_kv_heads + kv_head) *
                   hp_.head_dim;
    }
    const uint16_t* exact_k_ptr(uint32_t attn_idx, uint32_t slot, uint32_t kv_head) const noexcept {
        return exact_k_fp16_ +
               ((static_cast<size_t>(attn_idx) * kExactSlotsPerLayer + slot) * hp_.n_kv_heads + kv_head) *
                   hp_.head_dim;
    }
    uint16_t* exact_v_ptr(uint32_t attn_idx, uint32_t slot, uint32_t kv_head) noexcept {
        const uint32_t vd = hp_.eff_v_head_dim();
        return exact_v_fp16_ +
               ((static_cast<size_t>(attn_idx) * kExactSlotsPerLayer + slot) * hp_.n_kv_heads + kv_head) * vd;
    }
    const uint16_t* exact_v_ptr(uint32_t attn_idx, uint32_t slot, uint32_t kv_head) const noexcept {
        const uint32_t vd = hp_.eff_v_head_dim();
        return exact_v_fp16_ +
               ((static_cast<size_t>(attn_idx) * kExactSlotsPerLayer + slot) * hp_.n_kv_heads + kv_head) * vd;
    }

    ModelHParams     hp_{};
    moksha_kv_mode_t requested_mode_    = MOKSHA_KV_ROTO4;
    moksha_kv_mode_t k_mode_            = MOKSHA_KV_ROTO4;
    moksha_kv_mode_t v_mode_            = MOKSHA_KV_ROTO4;
    bool             use_exact_islands_ = false;
    uint32_t         n_kv_layers_       = 0;
    uint32_t         n_attn_layers_     = 0;
    uint32_t         n_gdn_layers_      = 0;
    uint32_t         max_seq_len_       = 0;
    uint32_t         cur_pos_           = 0;
    uint32_t         sparse_top_m_      = 0;
    size_t           k_vec_bytes_       = 0;
    size_t           v_vec_bytes_       = 0;
    size_t           total_pos_slots_   = 0;
    size_t           kv_bytes_total_    = 0;

    uint32_t*        layer_caps_        = nullptr; // 0 for GDN, swa_win for SWA, max_seq_len for Global/NextN
    size_t*          layer_pos_offsets_ = nullptr; // Prefix sum of layer_caps_
    int32_t*         attn_layer_slot_   = nullptr; // Compacted index [0..n_attn_layers_-1] or -1
    int32_t*         gdn_layer_slot_    = nullptr; // Compacted index [0..n_gdn_layers_-1] or -1

    uint8_t*         k_pool_            = nullptr;
    uint8_t*         v_pool_            = nullptr;
    uint16_t*        exact_k_fp16_      = nullptr; // Exact FP16 Sinks [0..3] + Local Ring [4..35]
    uint16_t*        exact_v_fp16_      = nullptr;

    // Compacted Gated DeltaNet recurrent matrix S_t + causal conv1d ring + speculative snapshots
    float*           gdn_state_         = nullptr;
    float*           gdn_snapshots_     = nullptr;
    size_t           gdn_mat_floats_    = 0;
    size_t           gdn_conv_floats_   = 0;
    size_t           gdn_tot_floats_    = 0;
    uint32_t         conv_max_ch_       = 0;
    uint32_t         snap_pos_[kMaxSpecSnapshots]{};

    KvFetchIndex     fetch_idx_;
};

} // namespace moksha

#endif // MOKSHA_KV_CACHE_H
