#ifndef MOKSHA_MOE_PREDICTOR_H
#define MOKSHA_MOE_PREDICTOR_H

#include "src/gguf/arch_registry.h"
#include "src/kernels/dispatch.h"

namespace moksha {

// ============================================================================
// Fate Adjacent-Layer Gate Predictor (arXiv:2502.12224)
// Evaluates current residual h against pinned future-layer router gates
// (l + 1 and l + 2) in ~2 us to drive deterministic L lookahead and async P
// STAGE ring DMA prefetching while layer l executes.
// ============================================================================
struct FatePredictor {
    // Predict top_n most probable real experts for future_layer given current hidden state h_cur
    static uint32_t predict_layer_experts(const ModelHParams& hp, const KernelTable& kernels,
                                          GgmlType router_type, const void* future_router_weights,
                                          const float* future_ffn_norm_weights,
                                          const float* h_cur, uint32_t top_n,
                                          uint32_t* out_expert_ids,
                                          bool router_hadamard_fwd = false,
                                          const float* router_bias_f32 = nullptr) noexcept;
};

} // namespace moksha

#endif // MOKSHA_MOE_PREDICTOR_H
