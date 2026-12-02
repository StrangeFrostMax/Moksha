#ifndef MOKSHA_KV_DUAL_BAND_H
#define MOKSHA_KV_DUAL_BAND_H

#include "src/core/arena.h"

namespace moksha {

// ============================================================================
// Dual-Band Attention Band Planner (v1.6)
//
// Dual-Band Attention observes that softmax mass in real checkpoints is not
// smoothly spread over the context: it concentrates in a narrow *near band*
// (the local window, where attention is dense and high-rank) and a sparse
// *far band* (retrieved positions, where attention is sparse and low-rank).
// The two bands want different treatment.
//
// Moksha already has the two mechanisms: an exact FP16 islands ring for the near
// band and the 64-bit POPCNT sign-sketch (KvFetchIndex) for far recall. What it
// did not have is a *planner* that measures where the mass actually is and sizes
// the bands accordingly. This header is that planner.
//
// It is a pure, offline, deterministic estimator. It observes the attention
// scores of a calibration pass, and produces:
//   * near_window : how many trailing positions capture `near_mass_target` of the
//                   total attention mass (capped at the configured local window),
//   * far_budget  : how many far positions are needed to capture the remaining
//                   `far_mass_target`, and
//   * the block-sparsity ratio of the far band, which is the statistic that says
//     whether sparse recall is worth its index bytes at all.
//
// Nothing here runs on the decode hot path: `observe` is only called from a
// calibration pass, so the planner costs nothing per generated token. The engine
// consumes its output as a bounded recall budget.
//
// This is deliberately NOT a claim of implementing Dual-Band Attention's training
// objective. It is the measurement + band sizing half, which is what an inference
// engine can honestly own.
// ============================================================================

class DualBandPlanner {
public:
    static constexpr uint32_t kMaxPositions = 4096;

    DualBandPlanner() noexcept = default;

    void init(StaticArena& arena) noexcept;

    // Reset accumulations for a new calibration pass.
    void reset() noexcept;

    // Record one head's attention scores for the current query position.
    // `scores` must hold `n_positions` values, indexed oldest-to-newest
    // (scores[n_positions - 1] is the newest / current token).
    void observe(const float* scores, uint32_t n_positions) noexcept;

    uint32_t observed_queries() const noexcept { return queries_; }
    float    mass_total() const noexcept { return mass_total_; }

    // Fraction of attention mass that falls in the trailing `w` positions.
    float near_mass_fraction(uint32_t w) const noexcept;

    // Smallest trailing window capturing `target` of the mass, capped at `cap`.
    uint32_t suggest_near_window(float target, uint32_t cap) const noexcept;

    // Smallest number of far positions (outside the `near_window`) capturing
    // `target` of the *far-band* mass. Positions are ranked by bucket mass, so the
    // answer is the count a retrieval index would have to keep to preserve that
    // fraction of non-local attention.
    uint32_t suggest_far_budget(float target, uint32_t near_window, uint32_t cap) const noexcept;

    // Block sparsity at `block`: fraction of blocks whose share of the total mass
    // is below `epsilon`. Higher means sparse recall pays for itself.
    float far_block_sparsity(uint32_t block, float epsilon) const noexcept;

    // How deep into the context you must read from the newest position to
    // accumulate `target` of the total mass. This is a *span*, not a count: a
    // model whose mass lives in a near window plus sparse far spikes needs a
    // large span but only a few positions.
    uint32_t mass_span(float target) const noexcept;

private:
    // Per trailing-window cumulative mass histogram: mass_hist_[w] = total mass
    // in the newest w positions. Far-band mass is per-position.
    double*  pos_mass_  = nullptr; // [kMaxPositions] mass per absolute offset from the end
    double   mass_total_ = 0.0;
    uint32_t queries_    = 0;
    uint32_t max_seen_   = 0;
};

} // namespace moksha

#endif // MOKSHA_KV_DUAL_BAND_H
