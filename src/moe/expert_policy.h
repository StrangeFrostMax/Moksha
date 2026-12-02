#ifndef MOKSHA_MOE_EXPERT_POLICY_H
#define MOKSHA_MOE_EXPERT_POLICY_H

#include "src/core/types.h"

namespace moksha {

// ============================================================================
// Activity-Aware Expert Policy P (v1.6)
//
// The Logical Cache L stays a pure mathematical function of (weights, tokens).
// This module only decides *where in the physical arena* an expert should live
// and *how long* it may stay there. It never changes routing, never changes the
// arithmetic, and never touches logits: when it changes a decision it changes
// only which slot pointer the SIMD kernels read from. Gate B (0-byte
// determinism between RESIDENT and PAGED_ASYNC) must remain bit-exact with the
// policy fully enabled -- see tests/test_gateJ_adaptive_policy.cpp.
//
// Three literature mechanisms are implemented here, each as a *decision rule*
// with a counter, so the effect is measurable instead of asserted:
//
//  1. ACTIVATION-RANK BALANCING (C)
//     Activation-aware CPU/GPU expert balancing observes that expert *heat* is
//     a property of the activation distribution, not of the weight bytes. We
//     therefore rank experts per layer by an EMA of the router probability mass
//     actually delivered to them, and let that rank -- not the raw read age --
//     order slot victims inside the HOT region. An expert that is cheap to read
//     but cold is evicted before an expensive one that keeps receiving mass.
//
//  2. TEMPORAL / RECURRENCE-AWARE RESIDENCY (B)
//     Temporal expert caching for MoE says reuse is temporally correlated: the
//     expert set a layer used at position t predicts position t+k. The existing
//     Fate predictor extrapolates *spatially* (adjacent layers). We add the
//     temporal axis -- per-layer recency of the current sequence -- and give
//     repeat experts a residency lease extension. This is what stops the
//     "turn 2 re-reads everything" pathology on prompts that repeat structure.
//
//  3. CACHE-AWARE ADMISSION CONTROL (D)
//     CCAMoE/CECAR-class work is about *admission*: which miss is worth paying
//     for now, given the damage its victim causes. We implement an admission
//     veto: a cold miss whose predicted reuse distance exceeds the slot budget
//     is streamed transiently (bypass, never allocated) instead of evicting a
//     slot that has live activation mass. Counters make the trade explicit.
//
// Everything is O(n_experts) per layer per token with a 64-bit packed state, no
// allocation after init, and zero floating point on the decision path beyond
// the EMA update.
// ============================================================================

// Packed per-(layer, expert) policy state. 16 bytes so a 1024-expert layer is
// exactly 16 KiB -- it stays inside L1D/L2 next to the uint16_t slot table.
struct ExpertPolicyState {
    uint32_t heat;        // Q16.16 EMA of normalized router weight (activation mass)
    uint32_t lease_until; // Tick through which residency is guaranteed (0 = none)
    uint16_t last_seen;   // Tick of the most recent selection (or 0 = never)
    uint16_t reuse_dist;  // EMA of (ticks since this expert was last selected)
    uint16_t hits;        // Lifetime selection count (saturating)
    uint16_t flags;       // bit0 resident, bit1 bypassed, bit2 admitted, bit3 pinned
};

enum : uint16_t {
    kPolicyFlagResident = 1u << 0,
    kPolicyFlagBypass   = 1u << 1,
    kPolicyFlagAdmitted = 1u << 2,
    kPolicyFlagPinned   = 1u << 3
};

struct ExpertPolicyConfig {
    bool     enable_temporal   = true;  // (B) recurrence-aware lease extension
    bool     enable_balancing  = true;  // (C) activation-ranked victim ordering
    bool     enable_admission  = true;  // (D) cold-miss admission veto
    uint32_t lease_steps       = 8;     // residency granted to a hot expert, in steps
    float    heat_alpha        = 0.25f; // EMA weight for new activation mass
    float    admission_floor   = 0.02f; // normalized mass below which a miss may bypass
    float    hot_quantile      = 0.75f; // fraction of experts considered "hot" per layer
    uint32_t pinned_experts    = 0;     // >0: pin the K hottest experts per layer (never evicted)
};

struct ExpertPolicyStats {
    uint64_t temporally_reused;   // (B) hits on an expert still inside its lease
    uint64_t leases_extended;     // (B) residency extended instead of re-fetched
    uint64_t balanced_picks;      // (C) victim chosen by activation rank, not by read age
    uint64_t admission_bypass;    // (D) cold miss streamed transiently, no eviction
    uint64_t admission_admit;     // (D) cold miss admitted, evicting a colder slot
    uint64_t victim_scan_evals;   // (C) slot comparisons spent ordering victims
};

class ExpertPolicy {
public:
    ExpertPolicy() noexcept = default;

    // n_layers x n_experts states, allocated once from the static arena.
    bool init(uint32_t n_layers, uint32_t n_experts, const ExpertPolicyConfig& cfg,
              class StaticArena& arena) noexcept;
    void reset() noexcept;

    bool enabled() const noexcept { return states_ != nullptr; }
    bool temporal_enabled() const noexcept { return cfg_.enable_temporal; }
    bool balancing_enabled() const noexcept { return cfg_.enable_balancing; }
    bool admission_enabled() const noexcept { return cfg_.enable_admission; }
    uint32_t lease_steps() const noexcept { return cfg_.lease_steps; }

    const ExpertPolicyStats& stats() const noexcept { return stats_; }

    // Called once per routed expert, after L has produced the canonical selection.
    // `norm_weight` is the expert's combination weight (already normalized), used
    // purely as an activation-mass observation -- it never feeds back into L.
    // Returns true when this expert was still inside a valid residency lease, i.e.
    // the observation is a *temporal reuse* (the same expert came back before its
    // lease expired) rather than a fresh fetch.
    bool observe(uint32_t layer, uint32_t expert_id, float norm_weight, uint32_t gen_step) noexcept;

    // (B) True when this expert still holds a valid residency lease for the
    // current step, i.e. it was selected recently enough that keeping it costs
    // less than re-reading it. Purely a residency hint.
    bool lease_active(uint32_t layer, uint32_t expert_id, uint32_t gen_step) const noexcept;

    // (C) Victim ordering cost. Lower cost = more evictable. Combines activation
    // heat (dominant) with a recency tiebreak, so the store can pick a victim
    // that is *cold in activation space* rather than merely old in read space.
    uint64_t victim_cost(uint32_t layer, uint32_t expert_id, uint64_t read_tick) const noexcept;

    // (D) Admission verdict for a cold miss. Returns true when the miss should be
    // streamed transiently instead of evicting a resident expert. A pinned or
    // very hot expert is never bypassed; an expert with no observed mass and a
    // reuse distance beyond the lease horizon is a good bypass candidate.
    bool should_bypass_admission(uint32_t layer, uint32_t expert_id) const noexcept;

    // (C) Pinning: the `pinned_experts` highest-heat experts of each layer become
    // non-evictable. Thresholds are recomputed every 64 ticks from a bounded
    // partial selection pass -- O(n_experts) per layer, once per 64 tokens.
    void refresh_pins(uint32_t tick) noexcept;
    // Pins eat evictable slots. Bound them to what the pool can afford, otherwise a
    // small P-arena ends up with almost nothing evictable and the fallback path
    // starts discarding hot experts -- measured as a *regression* before this cap.
    void clamp_pins(uint32_t max_pins) noexcept;
    bool is_pinned(uint32_t layer, uint32_t expert_id) const noexcept;
    uint32_t pinned_count(uint32_t layer) const noexcept;
    uint32_t last_pin_tick() const noexcept { return last_pin_tick_; }

    void note_bypass(uint32_t layer, uint32_t expert_id) noexcept;
    void note_admit(uint32_t layer, uint32_t expert_id) noexcept;
    void note_balanced_pick() noexcept { stats_.balanced_picks++; }
    void note_victim_scan(uint32_t count) noexcept { stats_.victim_scan_evals += count; }

    // Diagnostics: are these two (layer, expert) pairs ordered consistently?
    float heat_of(uint32_t layer, uint32_t expert_id) const noexcept;

private:
    ExpertPolicyState* slot(uint32_t layer, uint32_t expert_id) noexcept {
        return states_ + static_cast<size_t>(layer) * n_experts_ + expert_id;
    }
    const ExpertPolicyState* slot(uint32_t layer, uint32_t expert_id) const noexcept {
        return states_ + static_cast<size_t>(layer) * n_experts_ + expert_id;
    }

    ExpertPolicyState* states_  = nullptr;
    uint32_t*          pin_thresh_ = nullptr; // [n_layers] heat threshold for pinning
    uint32_t           last_pin_tick_ = 0;
    uint32_t           n_layers_ = 0;
    uint32_t           n_experts_ = 0;
    ExpertPolicyConfig cfg_{};
    ExpertPolicyStats  stats_{};
};

} // namespace moksha

#endif // MOKSHA_MOE_EXPERT_POLICY_H
