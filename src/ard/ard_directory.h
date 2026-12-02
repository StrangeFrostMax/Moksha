#ifndef MOKSHA_ARD_DIRECTORY_H
#define MOKSHA_ARD_DIRECTORY_H

#include "include/moksha.h"
#include "src/ard/ard_sketch.h"
#include "src/core/arena.h"
#include "src/core/threadpool.h"

namespace moksha {

// ============================================================================
// Activation Relevance Directory (ARD v0.2)
// Supports up to kMaxArdPanels = 320 panels (n_ff <= 81,920) across:
//   - Track A (MOKSHA_ARD_EXACT_ZERO): Exact-zero 256-dim superblock mask
//   - Track B (MOKSHA_ARD_CERT_FROBENIUS): Cumulative norm-certificate budget
//   - Track B (MOKSHA_ARD_STATELESS_GATE): Cumulative gate-norm screen
//   - Track C (MOKSHA_ARD_STATEFUL_UCB): 8-byte UCB directory + 6-bit dormant
//     streak hibernation + parallel rank-4 sketch + SplitMix64 1-of-M HT audit
// ============================================================================
inline constexpr uint32_t kMaxArdPanels = 320;
inline constexpr uint32_t kArdMaskWords = (kMaxArdPanels + 63u) / 64u; // 5 x 64-bit = 320 bits

struct ArdPanelMask {
    uint64_t words[kArdMaskWords]{};

    static ArdPanelMask all_active(uint32_t n_panels) noexcept {
        ArdPanelMask m{};
        const uint32_t capped = (n_panels > kMaxArdPanels) ? kMaxArdPanels : n_panels;
        for (uint32_t w = 0; w < kArdMaskWords; ++w) {
            const uint32_t base = w * 64u;
            if (capped <= base) {
                m.words[w] = 0ULL;
            } else if (capped - base >= 64u) {
                m.words[w] = ~0ULL;
            } else {
                m.words[w] = (1ULL << (capped - base)) - 1ULL;
            }
        }
        return m;
    }

    bool test(uint32_t p) const noexcept {
        return (p < kMaxArdPanels) && (((words[p >> 6] >> (p & 63u)) & 1ULL) != 0ULL);
    }

    void set(uint32_t p) noexcept {
        if (p < kMaxArdPanels) words[p >> 6] |= (1ULL << (p & 63u));
    }

    void clear(uint32_t p) noexcept {
        if (p < kMaxArdPanels) words[p >> 6] &= ~(1ULL << (p & 63u));
    }

    uint64_t low64() const noexcept { return words[0]; }
};

#pragma pack(push, 1)
struct ArdRegionEntry {        // Exact 8 bytes (64 bits)
    uint16_t gain_kappa_fp16;  // Sketch-to-observed gain calibration
    uint16_t ucb_rad_fp16;     // Empirical-Bernstein residual radius
    uint16_t last_rho_fp16;    // Last observed residual-normalized contribution
    uint8_t  staleness;        // Tokens since panel was last observed
    uint8_t  state_flags;      // [1:0] state (0=ACTIVE,1=DORMANT,2=UNCERTAIN,3=HIBERNATING), [7:2] streak
};
static_assert(sizeof(ArdRegionEntry) == 8, "ArdRegionEntry must be exactly 8 bytes");
#pragma pack(pop)

struct MOKSHA_ALIGN64 ArdLayerState {
    ArdRegionEntry entries[kMaxArdPanels];
    float          tau_sq;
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

    // Track C pre-FFN screen: returns ArdPanelMask (bit p == 1 => compute panel p)
    ArdPanelMask screen_panels_pre_ffn(uint32_t layer, uint32_t seq_pos, uint32_t gen_step,
                                       const KernelTable& kernels, const ArdLayerWeightsMeta& meta,
                                       const float* x_norm, const block_q8_0* x_q80,
                                       float h_mid_l2_norm, uint32_t* out_audited_panel,
                                       float* out_audit_prob, float* out_raw_rho,
                                       ThreadPool* pool = nullptr) noexcept;

    // Legacy 64-panel wrapper
    uint64_t screen_panels_pre_ffn_u64(uint32_t layer, uint32_t seq_pos, uint32_t gen_step,
                                       const KernelTable& kernels, const ArdLayerWeightsMeta& meta,
                                       const float* x_norm, const block_q8_0* x_q80,
                                       float h_mid_l2_norm, uint32_t* out_audited_panel,
                                       float* out_audit_prob, float* out_raw_rho,
                                       ThreadPool* pool = nullptr) noexcept {
        return screen_panels_pre_ffn(layer, seq_pos, gen_step, kernels, meta, x_norm, x_q80,
                                     h_mid_l2_norm, out_audited_panel, out_audit_prob, out_raw_rho, pool).low64();
    }

    // Track B stateless gate screen (post-gate GEMV, pre-up GEMV): cumulative mass-preserving budget!
    ArdPanelMask apply_stateless_gate(const ArdLayerWeightsMeta& meta, ActKind act, float swiglu_limit,
                                      const float* gate_buf, float h_mid_l2_norm,
                                      uint64_t* io_panels_total, uint64_t* io_panels_omitted) const noexcept;

    // Track B post-activation certificate screen: zeroes panels in mid_buf whose cumulative
    // Frobenius upper bound sum_{i in D} ||W_down[:,i]||_F ||a_i||_2 <= eps_l * ||h_mid||_2!
    ArdPanelMask apply_frobenius_certificate(const ArdLayerWeightsMeta& meta, float* mid_buf,
                                             float h_mid_l2_norm, uint64_t* io_panels_total,
                                             uint64_t* io_panels_omitted) const noexcept;

    // Track C post-FFN directory update from observed panels + squared-space HT audit feedback
    void update_post_ffn(uint32_t layer, const ArdLayerWeightsMeta& meta,
                         const ArdPanelMask& active_mask, uint32_t audited_panel, float audit_prob,
                         const float* raw_rho, const float* mid_buf, float h_mid_l2_norm) noexcept;

private:
    moksha_ard_mode_t mode_        = MOKSHA_ARD_EXACT_ZERO;
    uint32_t          n_layers_    = 0;
    float             eps_budget_  = 0.015f;
    ArdLayerState*    states_      = nullptr;
    ArdLayerState*    snap_states_ = nullptr;
};

} // namespace moksha

#endif // MOKSHA_ARD_DIRECTORY_H
