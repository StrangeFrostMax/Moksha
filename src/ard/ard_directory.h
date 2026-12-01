#ifndef MOKSHA_ARD_DIRECTORY_H
#define MOKSHA_ARD_DIRECTORY_H

#include "include/moksha.h"
#include "src/ard/ard_sketch.h"
#include "src/core/arena.h"

namespace moksha {

// ============================================================================
// Activation Relevance Directory (ARD v0.2)
// Implements staged Tracks A -> B -> C strictly per docs/ARD_V0_2_SPEC.md:
//   - Track A (MOKSHA_ARD_EXACT_ZERO): Exact-zero 256-dim superblock mask
//   - Track B (MOKSHA_ARD_CERT_FROBENIUS): Cumulative norm-certificate budget
//   - Track B (MOKSHA_ARD_STATELESS_GATE): Stateless gate-magnitude screen
//   - Track C (MOKSHA_ARD_STATEFUL_UCB): 8-byte UCB directory + deterministic
//     SplitMix64 1-of-M dormant audit (squared-space estimator, zero sqrt bias)
// ============================================================================
#pragma pack(push, 1)
struct ArdRegionEntry {        // Exact 8 bytes (64 bits) -> 64 panels = 512 B (8 cache lines!)
    uint16_t gain_kappa_fp16;  // Sketch-to-observed gain calibration
    uint16_t ucb_rad_fp16;     // Empirical-Bernstein residual radius
    uint16_t last_rho_fp16;    // Last observed residual-normalized contribution
    uint8_t  staleness;        // Tokens since panel was last observed
    uint8_t  state_flags;      // [1:0] state, [7:2] consecutive dormant streak
};
static_assert(sizeof(ArdRegionEntry) == 8, "ArdRegionEntry must be exactly 8 bytes");
#pragma pack(pop)

struct MOKSHA_ALIGN64 ArdLayerState {
    ArdRegionEntry entries[64];
    float          tau_sq;         // Squared distortion budget for Track C
    float          prev_x_proj[16];
    bool           has_prev_x;
};

class ArdController {
public:
    ArdController() noexcept = default;

    bool init(uint32_t n_layers, moksha_ard_mode_t mode, float eps_budget,
              StaticArena& arena) noexcept;
    void reset() noexcept;
    void save_snapshot() noexcept;
    void restore_snapshot() noexcept;

    moksha_ard_mode_t mode() const noexcept { return mode_; }
    float             eps_budget() const noexcept { return eps_budget_; }

    // Track C pre-FFN screen: returns 64-bit active_mask (bit p == 1 => compute panel p)
    uint64_t screen_panels_pre_ffn(uint32_t layer, uint32_t seq_pos, uint32_t gen_step,
                                   const KernelTable& kernels, const ArdLayerWeightsMeta& meta,
                                   const float* x_norm, const block_q8_0* x_q80,
                                   float h_mid_l2_norm, uint32_t* out_audited_panel,
                                   float* out_audit_prob, float* out_raw_rho) noexcept;

    // Track B post-activation certificate screen: zeroes panels in mid_buf whose cumulative
    // Frobenius upper bound sum_{i in D} ||W_down[:,i]||_F ||a_i||_2 <= eps_l * ||h_mid||_2!
    uint64_t apply_frobenius_certificate(const ArdLayerWeightsMeta& meta, float* mid_buf,
                                         float h_mid_l2_norm, uint64_t* io_panels_total,
                                         uint64_t* io_panels_omitted) const noexcept;

    // Track C post-FFN directory update from observed panels + squared-space HT audit feedback
    void update_post_ffn(uint32_t layer, const ArdLayerWeightsMeta& meta,
                         uint64_t active_mask, uint32_t audited_panel, float audit_prob,
                         const float* raw_rho, const float* mid_buf, float h_mid_l2_norm) noexcept;

private:
    moksha_ard_mode_t mode_       = MOKSHA_ARD_EXACT_ZERO;
    uint32_t          n_layers_   = 0;
    float             eps_budget_ = 0.015f;
    ArdLayerState*    states_     = nullptr;
    ArdLayerState*    snap_states_= nullptr;
};

} // namespace moksha

#endif // MOKSHA_ARD_DIRECTORY_H
