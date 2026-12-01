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
//   - Asymmetric K vs V head dimensions (DeepSeek V4 MLA: d_qk = 192, d_v = 128)
//   - Per-layer Sliding Window Attention (SWA) & iRoPE hybrid ring support
//   - Qwen 3.8 Flash Gated DeltaNet (GDN) recurrent matrix S_t [d_k x d_v] +
//     causal depthwise conv1d state with transactional speculative rollback!
//   - KVFetch 16-bit positional recall index
// ============================================================================
class KvCache {
public:
    static constexpr uint32_t kMaxSpecSnapshots = 8;
    static constexpr uint32_t kMaxHeadDim       = 1024;

    KvCache() noexcept = default;

    bool init(const ModelHParams& hp, uint32_t max_seq_len, moksha_kv_mode_t mode,
              StaticArena& arena, uint32_t sparse_top_m = 0) noexcept;
    void reset() noexcept;
    void set_sparse_top_m(uint32_t top_m) noexcept { sparse_top_m_ = top_m; }
    uint32_t sparse_top_m() const noexcept { return sparse_top_m_; }

    uint32_t            seq_len() const noexcept { return cur_pos_; }
    uint32_t            max_seq_len() const noexcept { return max_seq_len_; }
    moksha_kv_mode_t    mode() const noexcept { return k_mode_; }
    size_t              footprint_bytes() const noexcept { return kv_bytes_total_; }
    const KvFetchIndex& fetch_index() const noexcept { return fetch_idx_; }

    // Transactional checkpoint & rollback (restores KV cursor + GDN S_t + conv1d history!)
    bool checkpoint_state(uint32_t slot_id) noexcept;
    bool rollback_to(uint32_t target_pos, int32_t restore_gdn_slot = -1) noexcept;

    // Store (K[n_kv_heads * head_dim], V[n_kv_heads * v_head_dim]) at seq_pos for layer
    void store_kv(uint32_t layer, uint32_t seq_pos, const float* k_heads, const float* v_heads) noexcept;

    // Online-Softmax GQA / MLA / SWA Flash-Decode (outputs n_heads * v_head_dim floats!)
    void attention_decode(uint32_t layer, uint32_t seq_pos, const KernelTable& kernels,
                          ThreadPool& pool, const float* q_heads, float* attn_out) noexcept;

    // Causal depthwise short conv1d + SiLU step for Qwen 3.8 Flash / Qwen3-Next Gated DeltaNet
    // x_inout has length conv_channels; conv_weight has shape [conv_channels, conv_kernel] (or nullptr)
    void gdn_conv1d_silu_inplace(uint32_t layer, float* x_inout, uint32_t conv_channels,
                                 const float* conv_weight, const float* conv_bias) noexcept;

    // Full Gated DeltaNet linear recurrent step:
    //   S_t = alpha_h * S_{t-1} + beta_h * k_hat * (v - (alpha_h * S_{t-1})^T k_hat)^T
    //   o_t = RMSNorm(S_t^T q_hat, ssm_norm_f32) * SiLU(z_gate)
    void gdn_step_and_query(uint32_t layer, const float* q_heads, const float* k_heads,
                            const float* v_heads, const float* alpha_per_head,
                            const float* beta_per_head, float default_decay,
                            const float* z_gate, const float* ssm_norm_f32,
                            bool l2_norm_q, float* attn_out) noexcept;

    void advance_pos(uint32_t delta = 1) noexcept { cur_pos_ += delta; }

private:
    uint8_t* key_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) noexcept {
        return k_pool_ + ((static_cast<size_t>(layer) * ring_cap_ + ring_pos) * hp_.n_kv_heads + kv_head) * k_vec_bytes_;
    }
    const uint8_t* key_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) const noexcept {
        return k_pool_ + ((static_cast<size_t>(layer) * ring_cap_ + ring_pos) * hp_.n_kv_heads + kv_head) * k_vec_bytes_;
    }
    uint8_t* val_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) noexcept {
        return v_pool_ + ((static_cast<size_t>(layer) * ring_cap_ + ring_pos) * hp_.n_kv_heads + kv_head) * v_vec_bytes_;
    }
    const uint8_t* val_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) const noexcept {
        return v_pool_ + ((static_cast<size_t>(layer) * ring_cap_ + ring_pos) * hp_.n_kv_heads + kv_head) * v_vec_bytes_;
    }

    ModelHParams     hp_{};
    moksha_kv_mode_t k_mode_         = MOKSHA_KV_ROTO4;
    moksha_kv_mode_t v_mode_         = MOKSHA_KV_ROTO4;
    uint32_t         n_kv_layers_    = 0;
    uint32_t         max_seq_len_    = 0;
    uint32_t         ring_cap_       = 0;
    uint32_t         cur_pos_        = 0;
    uint32_t         sparse_top_m_   = 0;
    size_t           k_vec_bytes_    = 0;
    size_t           v_vec_bytes_    = 0;
    size_t           kv_bytes_total_ = 0;

    uint8_t*         k_pool_         = nullptr;
    uint8_t*         v_pool_         = nullptr;

    // Gated DeltaNet recurrent matrix S_t + causal conv1d ring + speculative snapshots
    float*           gdn_state_      = nullptr; // [gdn_matrix_floats_ + gdn_conv_floats_]
    float*           gdn_snapshots_  = nullptr; // [kMaxSpecSnapshots * gdn_total_floats_]
    size_t           gdn_mat_floats_ = 0;
    size_t           gdn_conv_floats_= 0;
    size_t           gdn_tot_floats_ = 0;
    uint32_t         conv_max_ch_    = 0;
    uint32_t         snap_pos_[kMaxSpecSnapshots]{};

    KvFetchIndex     fetch_idx_;
};

} // namespace moksha

#endif // MOKSHA_KV_CACHE_H
