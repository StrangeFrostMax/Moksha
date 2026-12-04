#ifndef MOKSHA_MOE_PREDICTOR_H
#define MOKSHA_MOE_PREDICTOR_H

#include "src/gguf/arch_registry.h"
#include "src/core/arena.h"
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


// ============================================================================
// Sequence-Transition Expert Predictor (MoE-Infinity, arXiv:2401.14361)
//
// WHAT THE PAPER DOES. For batch-size-1 inference the *set* of experts a layer will
// activate on the next token is highly correlated with the set it activated on the
// previous token(s). MoE-Infinity records the observed activation sequence, picks a
// representative trace, and drives both replacement and prefetch from it -- reporting
// 3.1-16.7x latency over vLLM/Ollama/DeepSpeed/BrainStorm.
//
// WHAT WAS ALREADY HERE. `FatePredictor` predicts *spatially*: it evaluates the current
// residual against the router gates of layers l+1 and l+2. That is a different signal.
// It cannot predict the next TOKEN at the same layer, which is exactly what a
// autoregressive decode loop needs, and it costs a GEMV against a future router.
//
// WHAT THIS ADDS. A training-free first-order Markov counter over observed transitions,
// `(layer, expert_prev) -> counts[expert_next]`. Memory is
// n_layers * n_experts * kMaxPredicted * (2 + 1) bytes of counters; at 64 layers x 256
// experts with kMaxPredicted = 8 that is ~160 KiB and it is allocated once at open.
// No gradients, no extra forward pass, no weights.
//
// HONEST BOUND. On uniformly-random routers the transition matrix is flat, so the
// prediction carries no more information than picking any expert: the counters will be
// statistically indistinguishable from chance. That is a property of the fixture, not a
// defect in the predictor, and it is why Gate W asserts the COUNTER MACHINERY (the table
// fills, the top-k is ordered, the epochs roll over) rather than a hit rate. A hit rate
// needs a trained checkpoint with concentrated routing; none is available to this
// repository, and a number fabricated on random weights would be worse than none.
// ============================================================================
class TransitionPredictor {
public:
    // Distinct successors remembered per (layer, previous expert). The paper's traces
    // store a small ranked set, not the full distribution: the top few successors carry
    // almost all of the mass and the table has to stay cache-resident.
    static constexpr uint32_t kMaxPredicted = 8;

    bool init(uint32_t n_layers, uint32_t n_experts, StaticArena& arena) noexcept;
    void reset() noexcept;

    // Record that `expert` was actually selected at `layer`, given `prev` was selected at
    // the same layer on the previous token. Increments one counter.
    void observe(uint32_t layer, uint32_t prev, uint32_t expert) noexcept;

    // Top-`k` successors for `prev` at `layer`, highest count first. Ties break on the
    // lower expert id so the order is deterministic -- a predictor that returns a
    // different set on identical training data cannot be gated.
    uint32_t predict(uint32_t layer, uint32_t prev, uint32_t k, uint32_t* out) const noexcept;

    uint64_t observations() const noexcept { return n_observations_; }
    uint64_t epoch() const noexcept { return epoch_; }
    // Start a new sequence: the transition history is per-token, so a new prompt must not
    // inherit the previous prompt's last expert as its predecessor.
    void new_sequence() noexcept {
        has_prev_ = false;
        // The per-layer flags are what `observe_decision` actually consults. Clearing only
        // the global one left the first decision of a new prompt recording a transition
        // from the PREVIOUS prompt's last expert -- Gate W6c caught exactly that.
        if (has_prev_l_) {
            for (uint32_t l = 0; l < n_layers_; ++l) has_prev_l_[l] = false;
        }
    }
    // Observe a whole routing decision and remember its last expert as the predecessor.
    void observe_decision(uint32_t layer, const uint32_t* experts, uint32_t count) noexcept;

private:
    uint16_t* counts_      = nullptr;  // [layer][expert_prev][kMaxPredicted], saturating
    uint8_t*  n_filled_    = nullptr;  // [layer][expert_prev] successors currently stored
    uint8_t*  slot_expert_ = nullptr;  // [layer][expert_prev][kMaxPredicted]
    uint32_t* prev_expert_ = nullptr;  // [layer] last expert seen on this sequence
    bool*     has_prev_l_  = nullptr;  // [layer]
    uint32_t  n_layers_    = 0;
    uint32_t  n_experts_   = 0;
    bool      has_prev_    = false;
    uint64_t  n_observations_ = 0;
    uint64_t  epoch_          = 0;
};

} // namespace moksha

#endif // MOKSHA_MOE_PREDICTOR_H
