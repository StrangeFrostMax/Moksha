#ifndef MOKSHA_MOE_LOGICAL_CACHE_H
#define MOKSHA_MOE_LOGICAL_CACHE_H

#include "src/core/arena.h"
#include "src/gguf/arch_registry.h"

namespace moksha {

inline constexpr uint32_t kNullExpertId = 0xFFFFFFFFu;

struct SelectedExpert {
    uint32_t expert_id; // Real expert [0 .. n_experts-1], or kNullExpertId if skipped (FLINT adaptive-K!)
    float    weight;
};

// ============================================================================
// Normative Prefetch-Steered Routing (PSR) + Intelligent MoE Logical Cache L
//   - INV-1: L is a pure mathematical function of (weights, token_ids, n_logical, beta).
//   - INV-2: L NEVER inspects PhysicalStore P, RAM capacity, or async I/O state!
//   - INV-7: Active real experts are returned sorted ascending by expert_id for
//            canonical deterministic FP32 reduction.
//   - Supports DeepSeek V3/V4/V4.1 & Kimi-K2 Aux-Loss-Free Bias + Group-Limited
//     Top-K routing, Llama-4 Sigmoid routing, and FLINT MoE Null-Expert /
//     Confidence-Threshold / Nucleus Top-P variable-K routing!
//   - Supports O(1) transactional checkpoint/rollback for batched speculative verify!
// ============================================================================
class LogicalCache {
public:
    static constexpr uint32_t kMaxTopK    = 32;
    static constexpr uint32_t kMaxExperts = 1024;
    static constexpr uint32_t kMaxGroups  = 64;

    LogicalCache() noexcept = default;

    bool init(const ModelHParams& hp, uint32_t n_logical_per_layer, float beta,
              StaticArena& arena) noexcept;
    void reset() noexcept;

    uint32_t n_logical() const noexcept { return n_logical_; }
    float    beta() const noexcept { return beta_; }

    bool is_in_logical(uint32_t layer, uint32_t expert_id) const noexcept;

    // Transactional snapshot/restore for batched speculative decoding rollback
    void save_snapshot() noexcept;
    void restore_snapshot() noexcept;

    // Select up to top_k routed experts at (layer, seq_pos).
    // Returns actual count of active real experts in [0 .. top_k] (trailing entries in
    // out_selected[actual_k .. top_k-1] are padded with {kNullExpertId, 0.0f}).
    uint32_t route_and_update(uint32_t layer, uint32_t seq_pos, uint32_t gen_step,
                              const float* raw_gate_logits, const float* router_bias,
                              SelectedExpert* out_selected,
                              bool freeze_state, uint64_t* io_logical_hits,
                              uint64_t* io_logical_lookups) noexcept;

    void admit_lookahead(uint32_t target_layer, const uint32_t* pred_experts, uint32_t count) noexcept;

private:
    void touch_or_insert(uint32_t layer, uint32_t expert_id) noexcept;

    uint32_t   n_layers_        = 0;
    uint32_t   n_experts_       = 0;
    uint32_t   n_null_experts_  = 0;
    uint32_t   top_k_           = 0;
    uint32_t   n_logical_       = 0;
    uint32_t   n_groups_        = 1;
    uint32_t   topk_group_      = 1;
    float      beta_            = 0.0f;
    float      weight_scale_    = 1.0f;
    float      prob_threshold_  = 0.0f;
    float      top_p_           = 1.0f;
    bool       norm_topk_       = true;
    RouterFunc router_func_     = RouterFunc::SOFTMAX;

    uint16_t*  res_ids_         = nullptr; // [n_layers * n_logical]
    uint64_t*  res_stamp_       = nullptr; // [n_layers * n_logical]
    uint16_t*  snap_ids_        = nullptr; // Speculative checkpoint copy
    uint64_t*  snap_stamp_      = nullptr; // Speculative checkpoint copy
    uint64_t   logical_tick_    = 1;
    uint64_t   snap_tick_       = 1;
};

} // namespace moksha

#endif // MOKSHA_MOE_LOGICAL_CACHE_H
