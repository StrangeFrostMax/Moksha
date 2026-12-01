#ifndef MOKSHA_SAMPLER_H
#define MOKSHA_SAMPLER_H

#include "include/moksha.h"
#include "src/core/types.h"

namespace moksha {

struct CandToken {
    int32_t id;
    float   val; // Logit or normalized probability
};

// Zero-allocation deterministic sampler (uses pre-allocated scratch CandToken[n_vocab])
int32_t sample_logits(const float* logits, uint32_t n_vocab, const moksha_sample_params_t& sp,
                      SplitMix64& rng, const int32_t* recent_tokens, uint32_t n_recent,
                      CandToken* scratch_cands) noexcept;

// Fast deterministic greedy argmax with canonical lowest-ID tie breaking
MOKSHA_FORCE_INLINE int32_t sample_greedy_argmax(const float* logits, uint32_t n_vocab) noexcept {
    int32_t best_id  = 0;
    float   best_val = logits[0];
    for (uint32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id  = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

} // namespace moksha

#endif // MOKSHA_SAMPLER_H
