#include "src/moe/predictor.h"

namespace moksha {

uint32_t FatePredictor::predict_layer_experts(const ModelHParams& hp, const KernelTable& kernels,
                                              GgmlType router_type, const void* future_router_weights,
                                              const float* future_ffn_norm_weights,
                                              const float* h_cur, uint32_t top_n,
                                              uint32_t* out_expert_ids,
                                              bool router_hadamard_fwd,
                                              const float* router_bias_f32) noexcept {
    if (!future_router_weights || !h_cur || !out_expert_ids || hp.n_experts == 0 || top_n == 0) {
        return 0;
    }
    if (hp.d_model > 16384 || hp.n_experts > 1024) return 0;

    MOKSHA_ALIGN64 float h_norm[16384];
    MOKSHA_ALIGN64 float h_rot[16384];
    MOKSHA_ALIGN64 block_q8_K h_q8k[64];
    MOKSHA_ALIGN64 block_q8_0 h_q80[512];
    float logits[1024];

    kernels.rmsnorm(h_norm, h_cur, future_ffn_norm_weights, hp.d_model, hp.rms_eps);
    const float* x_rt = h_norm;
    if (router_hadamard_fwd && hp.hadamard.enabled) {
        prism_fwht_forward(h_norm, h_rot, hp.d_model, hp.hadamard.block_size,
                           hp.hadamard.find_signs(hp.d_model));
        x_rt = h_rot;
    }

    if (hp.d_model % QK_K == 0 && ggml_uses_q8_K(router_type)) {
        kernels.quantize_q8_K(x_rt, h_q8k, hp.d_model, nullptr, nullptr);
    }
    if (hp.d_model % QK8_0 == 0 && ggml_uses_q8_0(router_type)) {
        kernels.quantize_q8_0(x_rt, h_q80, hp.d_model, nullptr);
    }

    // Only score real experts [0 .. hp.n_experts - 1] (null experts have no disk weights!)
    kernels.gemv_rows(router_type, future_router_weights, x_rt, h_q8k, h_q80,
                      logits, hp.n_experts, hp.d_model, 0ULL, false);

    if (router_bias_f32) {
        for (uint32_t e = 0; e < hp.n_experts; ++e) {
            logits[e] += router_bias_f32[e];
        }
    }

    if (top_n > hp.n_experts) top_n = hp.n_experts;
    bool used[1024] = {};
    for (uint32_t k = 0; k < top_n; ++k) {
        uint32_t best_e = 0;
        float    best_v = -1e30f;
        for (uint32_t e = 0; e < hp.n_experts; ++e) {
            if (!used[e] && (logits[e] > best_v || (logits[e] == best_v && e < best_e))) {
                best_v = logits[e];
                best_e = e;
            }
        }
        used[best_e]      = true;
        out_expert_ids[k] = best_e;
    }
    return top_n;
}


// ============================================================================
// TransitionPredictor
//
// A bounded first-order Markov table. The bounds matter more than the algorithm: the
// table is walked on every expert selection, so it must stay small enough to sit in L2
// and it must never allocate. `counts_` saturates instead of growing without limit, so
// an hours-long sequence cannot turn a uint16 into a wrong ordering.
// ============================================================================

bool TransitionPredictor::init(uint32_t n_layers, uint32_t n_experts,
                               StaticArena& arena) noexcept {
    if (n_layers == 0 || n_experts == 0) return false;
    // 64 layers x 256 experts x 8 successors: ~160 KiB of counters. Nothing here is
    // per-token, so it is allocated once at open.
    if (static_cast<uint64_t>(n_layers) * n_experts * kMaxPredicted > (1u << 22)) return false;
    n_layers_  = n_layers;
    n_experts_ = n_experts;
    const size_t cells = static_cast<size_t>(n_layers) * n_experts;
    counts_      = arena.alloc_array<uint16_t>(cells * kMaxPredicted);
    n_filled_    = arena.alloc_array<uint8_t>(cells);
    slot_expert_ = arena.alloc_array<uint8_t>(cells * kMaxPredicted);
    prev_expert_ = arena.alloc_array<uint32_t>(n_layers);
    has_prev_l_  = arena.alloc_array<bool>(n_layers);
    if (!counts_ || !n_filled_ || !slot_expert_ || !prev_expert_ || !has_prev_l_) return false;
    reset();
    return true;
}

void TransitionPredictor::reset() noexcept {
    if (!counts_) return;
    const size_t cells = static_cast<size_t>(n_layers_) * n_experts_;
    for (size_t i = 0; i < cells * kMaxPredicted; ++i) counts_[i] = 0;
    for (size_t i = 0; i < cells; ++i) { n_filled_[i] = 0; slot_expert_[i] = 0; }
    for (uint32_t l = 0; l < n_layers_; ++l) { prev_expert_[l] = 0; has_prev_l_[l] = false; }
    has_prev_ = false;
    n_observations_ = 0;
    epoch_          = 0;
}

void TransitionPredictor::observe(uint32_t layer, uint32_t prev, uint32_t expert) noexcept {
    if (!counts_ || layer >= n_layers_ || prev >= n_experts_ || expert >= n_experts_) return;
    const size_t cell = static_cast<size_t>(layer) * n_experts_ + prev;
    uint16_t* c       = counts_ + cell * kMaxPredicted;
    uint8_t&  nf      = n_filled_[cell];
    uint8_t*  se      = slot_expert_ + cell * kMaxPredicted;

    for (uint32_t i = 0; i < nf; ++i) {
        if (se[i] == expert) {
            // Saturate: a saturated counter stops moving the ordering but never wraps to
            // zero, which would silently invert the predictor after ~65k observations.
            if (c[i] < 0xFFFFu) c[i] = static_cast<uint16_t>(c[i] + 1u);
            n_observations_++;
            return;
        }
    }
    uint32_t slot = kMaxPredicted;
    if (nf < kMaxPredicted) {
        slot = nf++;
    } else {
        // Full: replace the weakest successor. Losing the least-supported transition is
        // what keeps the table bounded without a rehash or a second allocation.
        uint32_t weakest = 0;
        for (uint32_t i = 1; i < kMaxPredicted; ++i) {
            if (c[i] < c[weakest] || (c[i] == c[weakest] && se[i] > se[weakest])) weakest = i;
        }
        slot = weakest;
    }
    se[slot] = static_cast<uint8_t>(expert);
    c[slot]  = 1;
    n_observations_++;
}

uint32_t TransitionPredictor::predict(uint32_t layer, uint32_t prev, uint32_t k,
                                      uint32_t* out) const noexcept {
    if (!counts_ || !out || layer >= n_layers_ || prev >= n_experts_ || k == 0) return 0;
    const size_t cell = static_cast<size_t>(layer) * n_experts_ + prev;
    const uint16_t* c = counts_ + cell * kMaxPredicted;
    const uint8_t*  se = slot_expert_ + cell * kMaxPredicted;
    const uint32_t nf = n_filled_[cell];
    if (nf == 0) return 0;

    // Selection sort over <= 8 entries: no scratch, no allocation, deterministic.
    bool used[kMaxPredicted] = {};
    uint32_t got = 0;
    while (got < k && got < nf) {
        uint32_t best = kMaxPredicted;
        for (uint32_t i = 0; i < nf; ++i) {
            if (used[i]) continue;
            if (best == kMaxPredicted) { best = i; continue; }
            if (c[i] > c[best] || (c[i] == c[best] && se[i] < se[best])) best = i;
        }
        if (best == kMaxPredicted) break;
        used[best]   = true;
        out[got++]   = se[best];
    }
    return got;
}

void TransitionPredictor::observe_decision(uint32_t layer, const uint32_t* experts,
                                           uint32_t count) noexcept {
    if (!counts_ || !experts || layer >= n_layers_) return;
    // Every selected expert was "next" for the previous decision's experts. With a single
    // predecessor we keep the last one, which is the first-order approximation the paper
    // uses; a full set-to-set update would need a much larger table for a second-order
    // effect this fixture cannot measure anyway.
    const bool had = has_prev_l_[layer];
    const uint32_t prev = prev_expert_[layer];
    if (had) {
        for (uint32_t i = 0; i < count; ++i) observe(layer, prev, experts[i]);
    }
    if (count > 0) {
        prev_expert_[layer] = experts[count - 1];
        has_prev_l_[layer]  = true;
        has_prev_           = true;
    }
}

} // namespace moksha
