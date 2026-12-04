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
    bool     band_heat_under_age = false; // (M1b) victim key: age above heat, not heat above age
    uint32_t lease_steps       = 8;     // residency granted to a hot expert, in steps
    float    heat_alpha        = 0.25f; // EMA weight for new activation mass
    float    admission_floor   = 0.02f; // normalized mass below which a miss may bypass
    float    hot_quantile      = 0.75f; // fraction of experts considered "hot" per layer
    uint32_t pinned_experts    = 0;     // >0: pin the K hottest experts per layer (never evicted)

    // (E) RESIDENT SUBSTITUTION (BuddyMoE / SMoE)
    //
    // The other three rules decide *which slot a miss may take*. This decides
    // whether the miss should be paid for at all: when a cold expert is missing and a
    // functionally similar expert is already resident, read nothing and use the
    // resident one instead.
    //
    // Correctness: this is an ALGORITHMIC ACCURACY CHANGE. It substitutes weights, so
    // logits move. It is therefore off by default, gated on an explicit threshold, and
    // counted. The engine refuses to combine it with the RESIDENT regime, where there
    // is no miss to substitute for.
    //
    // `similarity_floor` is the minimum cosine similarity between an expert's centered
    // weight signature and a resident candidate's. 0 disables substitution.
    bool     enable_substitution = false;
    float    similarity_floor    = 0.90f; // ~25 degrees; see docs/EXPERT_SUBSTITUTION.md
    uint32_t substitution_min_hits = 0;   // candidate must have been seen this often

    // IMPORTANCE GATE (the half of SMoE this design was missing on the first pass).
    //
    // Substituting a top-weight expert is not a small approximation: its output is
    // multiplied by a large router weight, so a substituted weight error is amplified.
    // Substituting an expert that carries 2% of the token's gate mass bounds the damage
    // by that 2%. So substitution is allowed only for experts whose router weight is at
    // most `substitution_max_weight_ratio` of the largest weight in the same routing
    // decision. 0 disables all substitution (same as enable_substitution = false).
    float    substitution_max_weight_ratio = 0.15f;
};

struct ExpertPolicyStats {
    uint64_t temporally_reused;   // (B) hits on an expert still inside its lease
    uint64_t leases_extended;     // (B) residency extended instead of re-fetched
    uint64_t balanced_picks;      // (C) victim chosen by activation rank, not by read age
    uint64_t admission_bypass;    // (D) cold miss streamed transiently, no eviction
    uint64_t admission_admit;     // (D) cold miss admitted, evicting a colder slot
    uint64_t victim_scan_evals;   // (C) slot comparisons spent ordering victims
    // (E) resident substitution
    uint64_t substitution_hits;   // cold miss served by a resident similar expert
    uint64_t substitution_checked;// misses that ran the similarity scan
    uint64_t substitution_rejects;// misses whose best candidate was below the floor

    // ------------------------------------------------------------------
    // OPPORTUNITY COUNTERS (v1.7 audit, finding T3)
    //
    // The counters above only record a rule *succeeding*. That makes "enabled but
    // structurally unable to fire" indistinguishable from "enabled, simply had no
    // occasion" -- both read zero. Three rules in this engine were dead in exactly
    // that way and each was found only by manually reasoning about the code:
    //   * the admission veto keyed on policy_votes, which the executor hardcoded true;
    //   * enable_substitution was missing from the init condition;
    //   * the prefill path passed a self-referential importance reference.
    // In every case the success counter was zero and nothing noticed.
    //
    // These count the rule being *asked* to decide. A gate that is enabled, was
    // asked at least once, and never decided is provably dead, and Gate O fails on it
    // without anyone having to read the code.
    // ------------------------------------------------------------------
    uint64_t temporal_asked;      // (B) times the lease rule evaluated an expert
    uint64_t temporal_denied;     // (B) of those, times heat was below admission_floor
    uint64_t balancing_asked;     // (C) victim selections run under activation ranking
    uint64_t balancing_no_victim; // (C) of those, scans that found no evictable slot
    uint64_t admission_asked;     // (D) misses that reached the admission veto
    uint64_t admission_vetoed;    // (D) of those, vetoed (incoming heat < victim heat)
    uint64_t substitution_asked;  // (E) cold misses that reached the substitution rule
    uint64_t pins_asked;          //   pin checks performed (policy with pins enabled)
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

    // Opportunity counters (finding T3). Each records that a rule was *asked* to
    // decide, independently of what it decided. See the comment on ExpertPolicyStats.
    void note_balancing_asked() noexcept { stats_.balancing_asked++; }
    void note_balancing_no_victim() noexcept { stats_.balancing_no_victim++; }
    void note_admission_asked() noexcept { stats_.admission_asked++; }
    void note_admission_vetoed() noexcept { stats_.admission_vetoed++; }
    void note_substitution_asked() noexcept { stats_.substitution_asked++; }
    void note_pin_asked() noexcept { stats_.pins_asked++; }

    // (E) Resident substitution ------------------------------------------------
    //
    // Builds a per-layer expert similarity table from weight signatures, once, at
    // init. An expert's signature is the mean of its gate/up/down rows: the direction
    // its router-visible function points in. Two experts with near-parallel signatures
    // compute nearly the same function, which is exactly what makes substituting one
    // for the other a small error rather than a random one.
    //
    // `signatures` is [n_experts * dim] floats per layer, layer-major, already
    // centroid-subtracted by the caller if a centered cosine is wanted.
    bool init_similarity(uint32_t sim_dim, StaticArena& arena) noexcept;
    bool similarity_ready() const noexcept { return sim_ != nullptr; }
    // Bind layer `layer`'s signature block. Called once per layer at open.
    void set_layer_signatures(uint32_t layer, const float* sigs) noexcept;

    // (E) Should this cold miss be served by a resident expert instead?
    // `is_resident(layer, expert_id)` is the caller's slot table, so the policy never
    // needs to own residency state. Returns the substitute expert id, or
    // kNoSubstitute when nothing qualifies.
    static constexpr uint32_t kNoSubstitute = 0xFFFFFFFFu;
    // `weight` is this expert's router weight and `max_weight` the largest weight in the
    // same routing decision; together they gate on importance before similarity is even
    // considered, so an unimportant expert that has no similar resident neighbour costs
    // only one multiply.
    uint32_t substitute_for(uint32_t layer, uint32_t expert_id,
                            float weight, float max_weight,
                            bool (*is_resident)(void* ctx, uint32_t layer, uint32_t expert),
                            void* ctx) noexcept;

    void note_substitution(bool accepted) noexcept {
        if (accepted) stats_.substitution_hits++;
        else          stats_.substitution_rejects++;
    }
    void note_substitution_scan() noexcept { stats_.substitution_checked++; }

    // Diagnostics: similarity of two experts in a layer, in [-1, 1].
    float similarity(uint32_t layer, uint32_t a, uint32_t b) const noexcept;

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
    // (E) per-layer L2-normalized signatures, [n_layers_ * n_experts_ * sim_dim_]
    float*             sim_        = nullptr;
    uint32_t           sim_dim_    = 0;
    uint32_t*          pin_thresh_ = nullptr; // [n_layers] heat threshold for pinning
    uint32_t           last_pin_tick_ = 0;
    uint32_t           n_layers_ = 0;
    uint32_t           n_experts_ = 0;
    ExpertPolicyConfig cfg_{};
    ExpertPolicyStats  stats_{};
};

} // namespace moksha

#endif // MOKSHA_MOE_EXPERT_POLICY_H
