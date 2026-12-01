#ifndef MOKSHA_MOE_LOGICAL_CACHE_H
#define MOKSHA_MOE_LOGICAL_CACHE_H

#include "src/core/arena.h"
#include "src/gguf/arch_registry.h"

namespace moksha {

struct SelectedExpert {
    uint32_t expert_id;
    float    weight;
};

// ============================================================================
// Normative Prefetch-Steered Routing (PSR) Logical Cache L
// INV-1: L is a pure mathematical function of (weights, token_ids, n_logical, beta).
// INV-2: L NEVER inspects PhysicalStore P, RAM capacity, or async I/O state!
// INV-7: Selected experts are returned sorted ascending by expert_id for
//        canonical deterministic FP32 reduction.
// ============================================================================
class LogicalCache {
public:
    static constexpr uint32_t kMaxTopK = 32;

    LogicalCache() noexcept = default;

    bool init(const ModelHParams& hp, uint32_t n_logical_per_layer, float beta,
              StaticArena& arena) noexcept;
    void reset() noexcept;

    uint32_t n_logical() const noexcept { return n_logical_; }
    float    beta() const noexcept { return beta_; }

    bool is_in_logical(uint32_t layer, uint32_t expert_id) const noexcept;

    // Select top_k routed experts at (layer, pos); updates L deterministically
    // unless freeze_state == true (used during prefill vote-freeze!).
    void route_and_update(uint32_t layer, uint32_t seq_pos, uint32_t gen_step,
                          const float* raw_gate_logits, SelectedExpert* out_selected,
                          bool freeze_state, uint64_t* io_logical_hits,
                          uint64_t* io_logical_lookups) noexcept;

    // Deterministic Fate lookahead admission into L for upcoming layer
    void admit_lookahead(uint32_t target_layer, const uint32_t* pred_experts, uint32_t count) noexcept;

private:
    void touch_or_insert(uint32_t layer, uint32_t expert_id) noexcept;

    uint32_t   n_layers_            = 0;
    uint32_t   n_experts_           = 0;
    uint32_t   top_k_               = 0;
    uint32_t   n_logical_           = 0;
    float      beta_                = 0.0f;
    float      weight_scale_        = 1.0f;
    bool       norm_topk_           = true;
    RouterFunc router_func_         = RouterFunc::SOFTMAX;

    uint16_t*  res_ids_             = nullptr; // [n_layers * n_logical]
    uint64_t*  res_stamp_           = nullptr; // [n_layers * n_logical] deterministic logical clock
    uint64_t   logical_tick_        = 1;
};

} // namespace moksha

#endif // MOKSHA_MOE_LOGICAL_CACHE_H
