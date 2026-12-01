#include "src/moe/predictor.h"

namespace moksha {

uint32_t FatePredictor::predict_layer_experts(const ModelHParams& hp, const KernelTable& kernels,
                                              GgmlType router_type, const void* future_router_weights,
                                              const float* future_ffn_norm_weights,
                                              const float* h_cur, uint32_t top_n,
                                              uint32_t* out_expert_ids) noexcept {
    if (!future_router_weights || !h_cur || !out_expert_ids || hp.n_experts == 0 || top_n == 0) {
        return 0;
    }
    if (hp.d_model > 8192 || hp.n_experts > 1024) return 0;

    MOKSHA_ALIGN64 float h_norm[8192];
    MOKSHA_ALIGN64 block_q8_K h_q8k[32];
    MOKSHA_ALIGN64 block_q8_0 h_q80[256];
    float logits[1024];

    kernels.rmsnorm(h_norm, h_cur, future_ffn_norm_weights, hp.d_model, hp.rms_eps);
    if (hp.d_model % QK_K == 0) {
        kernels.quantize_q8_K(h_norm, h_q8k, hp.d_model, nullptr, nullptr);
    }
    if (hp.d_model % QK8_0 == 0) {
        kernels.quantize_q8_0(h_norm, h_q80, hp.d_model, nullptr);
    }

    kernels.gemv_rows(router_type, future_router_weights, h_norm, h_q8k, h_q80,
                      logits, hp.n_experts, hp.d_model, 0ULL, false);

    if (top_n > hp.n_experts) top_n = hp.n_experts;
    bool used[1024] = {};
    for (uint32_t k = 0; k < top_n; ++k) {
        uint32_t best_e = 0;
        float    best_v = -1e30f;
        for (uint32_t e = 0; e < hp.n_experts; ++e) {
            if (!used[e] && logits[e] > best_v) {
                best_v = logits[e];
                best_e = e;
            }
        }
        used[best_e]      = true;
        out_expert_ids[k] = best_e;
    }
    return top_n;
}

} // namespace moksha
