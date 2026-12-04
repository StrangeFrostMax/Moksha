#include "src/moe/expert_policy.h"
#include "src/core/arena.h"

#include <cmath>

namespace moksha {

namespace {

constexpr float kInvQ16 = 1.0f / 65536.0f;
constexpr float kQ16     = 65536.0f;

inline uint32_t to_q16(float v) noexcept {
    if (v <= 0.0f) return 0u;
    if (v >= 1.0f) return 65535u;
    return static_cast<uint32_t>(v * kQ16);
}

inline float from_q16(uint32_t v) noexcept { return static_cast<float>(v) * kInvQ16; }

// Wrap-safe "tick a is at or before tick b" for 32-bit monotone counters.
inline bool tick_le(uint32_t a, uint32_t b) noexcept {
    return static_cast<int32_t>(a - b) <= 0;
}

} // namespace

bool ExpertPolicy::init(uint32_t n_layers, uint32_t n_experts, const ExpertPolicyConfig& cfg,
                        StaticArena& arena) noexcept {
    if (n_layers == 0 || n_experts == 0) return true;
    n_layers_  = n_layers;
    n_experts_ = n_experts;
    cfg_       = cfg;
    states_    = arena.alloc_array<ExpertPolicyState>(
        static_cast<size_t>(n_layers) * n_experts, kCacheLine);
    pin_thresh_ = arena.alloc_array<uint32_t>(n_layers);
    if (!states_ || !pin_thresh_) return false;
    reset();
    return true;
}

void ExpertPolicy::reset() noexcept {
    if (!states_) return;
    const size_t total = static_cast<size_t>(n_layers_) * n_experts_;
    for (size_t i = 0; i < total; ++i) {
        states_[i].heat        = 0;
        states_[i].lease_until = 0;
        states_[i].last_seen   = 0;
        states_[i].reuse_dist  = 0;
        states_[i].hits        = 0;
        states_[i].flags       = 0;
    }
    for (uint32_t l = 0; l < n_layers_; ++l) pin_thresh_[l] = 0xFFFFFFFFu;
    last_pin_tick_ = 0;
    stats_ = ExpertPolicyStats{};
}

void ExpertPolicy::refresh_pins(uint32_t tick) noexcept {
    if (!states_ || !pin_thresh_ || cfg_.pinned_experts == 0) return;
    if (cfg_.pinned_experts >= n_experts_) {
        for (uint32_t l = 0; l < n_layers_; ++l) pin_thresh_[l] = 0; // everything pinned
        return;
    }
    // Selection of the K-th largest heat per layer, without sorting the layer:
    // climb from a low threshold until at most K experts are above it.
    for (uint32_t l = 0; l < n_layers_; ++l) {
        uint32_t lo = 0, hi = 65535u;
        while (lo < hi) {
            const uint32_t mid = (lo + hi + 1u) >> 1;
            uint32_t cnt = 0;
            const ExpertPolicyState* row = states_ + static_cast<size_t>(l) * n_experts_;
            for (uint32_t e = 0; e < n_experts_; ++e) {
                if (row[e].heat >= mid) cnt++;
            }
            if (cnt >= cfg_.pinned_experts) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        pin_thresh_[l] = lo;
    }
    last_pin_tick_ = tick;
}

void ExpertPolicy::clamp_pins(uint32_t max_pins) noexcept {
    if (cfg_.pinned_experts > max_pins) cfg_.pinned_experts = max_pins;
    if (cfg_.pinned_experts == 0 && pin_thresh_) {
        for (uint32_t l = 0; l < n_layers_; ++l) pin_thresh_[l] = 0xFFFFFFFFu;
    }
}

bool ExpertPolicy::is_pinned(uint32_t layer, uint32_t expert_id) const noexcept {
    if (!states_ || !pin_thresh_ || cfg_.pinned_experts == 0) return false;
    if (layer >= n_layers_ || expert_id >= n_experts_) return false;
    const ExpertPolicyState* s = slot(layer, expert_id);
    if (s->heat == 0) return false;
    return s->heat >= pin_thresh_[layer];
}

uint32_t ExpertPolicy::pinned_count(uint32_t layer) const noexcept {
    if (!states_ || !pin_thresh_ || cfg_.pinned_experts == 0 || layer >= n_layers_) return 0;
    uint32_t cnt = 0;
    const ExpertPolicyState* row = states_ + static_cast<size_t>(layer) * n_experts_;
    for (uint32_t e = 0; e < n_experts_; ++e) {
        if (row[e].heat != 0 && row[e].heat >= pin_thresh_[layer]) cnt++;
    }
    return cnt;
}

bool ExpertPolicy::observe(uint32_t layer, uint32_t expert_id, float norm_weight,
                           uint32_t tick) noexcept {
    if (!states_ || layer >= n_layers_ || expert_id >= n_experts_) return false;
    ExpertPolicyState* s = slot(layer, expert_id);
    const bool was_leased =
        cfg_.enable_temporal && s->lease_until != 0 &&
        tick_le(static_cast<uint32_t>(s->last_seen), /*lease still valid at old tick*/ s->lease_until);
    if (was_leased) stats_.temporally_reused++;

    // (1) Activation-mass EMA. This is the quantity the CPU/GPU balancing work
    //     actually keys on: how much of the router's probability mass this expert
    //     continues to receive, not how many times it happened to be read.
    const float prev  = from_q16(s->heat);
    const float w     = (norm_weight > 0.0f) ? norm_weight : 0.0f;
    float       next  = prev + cfg_.heat_alpha * (w - prev);
    if (next < 0.0f) next = 0.0f;
    if (next > 1.0f) next = 1.0f;
    s->heat = to_q16(next);

    // (2) Temporal reuse distance. "Steps since this expert was last selected"
    //     is the recurrence signal the temporal-caching work relies on; it is
    //     EMA-smoothed so a single long gap does not destroy the estimate.
    if (s->hits > 0) {
        const uint16_t delta = static_cast<uint16_t>(static_cast<uint16_t>(tick) - s->last_seen);
        const uint32_t blended =
            (3u * static_cast<uint32_t>(s->reuse_dist) + static_cast<uint32_t>(delta)) / 4u;
        s->reuse_dist = static_cast<uint16_t>(blended > 0xFFFFu ? 0xFFFFu : blended);
    }
    s->last_seen = static_cast<uint16_t>(tick);
    if (s->hits < 0xFFFFu) s->hits++;

    // (3) Residency lease: a hot expert that was just used is kept resident for
    //     `lease_steps` further ticks. This is the concrete form of temporal
    //     caching -- it is what stops a repeated-prompt turn from re-reading the
    //     whole expert set that the previous turn already had in RAM.
    if (cfg_.enable_temporal && cfg_.lease_steps > 0) {
        const bool held = s->lease_until != 0 && tick_le(tick, s->lease_until);
        const bool worth = next >= cfg_.admission_floor;
        stats_.temporal_asked++;
        if (!worth) stats_.temporal_denied++;
        if (worth) {
            const uint32_t until = tick + cfg_.lease_steps;
            if (!held || static_cast<int32_t>(until - s->lease_until) > 0) {
                if (held) stats_.leases_extended++;
                s->lease_until = until;
            }
        }
    }

    s->flags |= kPolicyFlagResident;
    return was_leased;
}

bool ExpertPolicy::lease_active(uint32_t layer, uint32_t expert_id, uint32_t tick) const noexcept {
    if (!states_ || !cfg_.enable_temporal || layer >= n_layers_ || expert_id >= n_experts_) {
        return false;
    }
    const ExpertPolicyState* s = slot(layer, expert_id);
    if (s->lease_until == 0) return false;
    return tick_le(tick, s->lease_until);
}

uint64_t ExpertPolicy::victim_cost(uint32_t layer, uint32_t expert_id, uint64_t read_tick) const noexcept {
    // Lowest cost is evicted first. With balancing enabled the dominant term is
    // activation heat, so a slot that is merely old but still receiving router
    // mass outlives one that is recent but activation-dead.
    const uint64_t age = (read_tick & 0xFFFFFFFFFFULL);
    if (!states_ || layer >= n_layers_ || expert_id >= n_experts_) return age;
    if (!cfg_.enable_balancing) return age;
    const ExpertPolicyState* s = slot(layer, expert_id);
    // Leased slots are *expensive*, not immortal. Excluding them entirely looked
    // attractive but starved the candidate set on small P-arenas and made things
    // worse than either mechanism alone (measured: lease 425 -> lease+rank 510
    // misses when leases were a hard exclusion). A penalty keeps every slot a
    // legal victim while still preferring to spend the eviction elsewhere.
    // Bit layout: [56..40] heat, [39] armed lease, [31..0] read age.
    // The lease is a *tie-break inside a heat rank*, not an override: giving it its
    // own high bit made it dominate heat and measurably regressed eviction quality
    // (411 -> 443 misses at 15% slots). Heat is an EMA of router mass, which already
    // encodes how often an expert is reused; the lease only decides between slots
    // that heat cannot separate.
    const bool armed = cfg_.enable_temporal && s->lease_until != 0 &&
                       tick_le(static_cast<uint32_t>(s->last_seen), s->lease_until);
    if (cfg_.band_heat_under_age) {
        // Alternative key, opt-in via policy bit 4. Measured (docs/ARXIV_DEEP_DIVE.md §7):
        // with heat in bits [56..40] the order is lexicographic by heat FIRST, so a small
        // difference in a slow EMA outranks a large difference in read age. On `moe-large`
        // that lost to plain LFU|LRU on every seed at 20-35% residency. This key puts read
        // age on top and heat underneath as a tie-break, quantised to 8 bits so AGE ALWAYS
        // WINS within its own scale -- which is why it is a separate mode rather than a
        // replacement: it deliberately cannot protect a hot-but-ancient expert, and Gate J
        // (J2) asserts exactly that protection for the default key. Both are kept; which is
        // better depends on the routing distribution, and the numbers are in the doc.
        constexpr uint32_t kBandingBits = 8;
        const uint64_t heat_band = static_cast<uint64_t>(s->heat) >> (16 - kBandingBits);
        return (age << (kBandingBits + 1)) | (armed ? (1ULL << kBandingBits) : 0ULL) |
               (heat_band & ((1ULL << kBandingBits) - 1ULL));
    }
    return (static_cast<uint64_t>(s->heat) << 40) | (armed ? (1ULL << 39) : 0ULL) |
           (age & 0xFFFFFFFFULL);
}

bool ExpertPolicy::should_bypass_admission(uint32_t layer, uint32_t expert_id) const noexcept {
    if (!states_ || !cfg_.enable_admission || layer >= n_layers_ || expert_id >= n_experts_) {
        return false;
    }
    const ExpertPolicyState* s = slot(layer, expert_id);
    if (s->flags & kPolicyFlagPinned) return false;
    // An expert we have literally never seen carry mass, and whose observed reuse
    // distance already exceeds the residency horizon, is a poor trade for evicting
    // a slot that does carry mass. Stream it transiently instead.
    if (s->hits == 0) return true;
    const bool cold = from_q16(s->heat) < cfg_.admission_floor;
    const uint32_t horizon = (cfg_.lease_steps > 0) ? (cfg_.lease_steps * 4u) : 32u;
    return cold && s->reuse_dist >= horizon;
}

void ExpertPolicy::note_bypass(uint32_t layer, uint32_t expert_id) noexcept {
    stats_.admission_bypass++;
    if (states_ && layer < n_layers_ && expert_id < n_experts_) {
        slot(layer, expert_id)->flags |= kPolicyFlagBypass;
    }
}

void ExpertPolicy::note_admit(uint32_t layer, uint32_t expert_id) noexcept {
    stats_.admission_admit++;
    if (states_ && layer < n_layers_ && expert_id < n_experts_) {
        slot(layer, expert_id)->flags |= kPolicyFlagAdmitted;
    }
}

float ExpertPolicy::heat_of(uint32_t layer, uint32_t expert_id) const noexcept {
    if (!states_ || layer >= n_layers_ || expert_id >= n_experts_) return 0.0f;
    return from_q16(slot(layer, expert_id)->heat);
}

// ============================================================================
// (E) Resident substitution
// ============================================================================

bool ExpertPolicy::init_similarity(uint32_t sim_dim, StaticArena& arena) noexcept {
    if (!states_ || sim_dim == 0) return false;
    sim_dim_ = sim_dim;
    const size_t n = static_cast<size_t>(n_layers_) * n_experts_ * sim_dim_;
    if (!sim_) {
        sim_ = arena.alloc_array<float>(n, kCacheLine);
        if (!sim_) { sim_dim_ = 0; return false; }
    }
    for (size_t i = 0; i < n; ++i) sim_[i] = 0.0f;
    return true;
}

void ExpertPolicy::set_layer_signatures(uint32_t layer, const float* sigs) noexcept {
    if (!sim_ || !sigs || layer >= n_layers_ || sim_dim_ == 0) return;
    float* dst = sim_ + static_cast<size_t>(layer) * n_experts_ * sim_dim_;
    for (uint32_t e = 0; e < n_experts_; ++e) {
        float* row = dst + static_cast<size_t>(e) * sim_dim_;
        const float* src = sigs + static_cast<size_t>(e) * sim_dim_;
        // Store L2-normalized so the scan below is a plain dot product. A zero
        // signature (degenerate expert) stays zero and can never match anything.
        double ss = 0.0;
        for (uint32_t d = 0; d < sim_dim_; ++d) ss += static_cast<double>(src[d]) * src[d];
        const float inv = (ss > 1e-30) ? static_cast<float>(1.0 / std::sqrt(ss)) : 0.0f;
        for (uint32_t d = 0; d < sim_dim_; ++d) row[d] = src[d] * inv;
    }
}

float ExpertPolicy::similarity(uint32_t layer, uint32_t a, uint32_t b) const noexcept {
    if (!sim_ || sim_dim_ == 0 || layer >= n_layers_ || a >= n_experts_ || b >= n_experts_) {
        return 0.0f;
    }
    const float* base = sim_ + static_cast<size_t>(layer) * n_experts_ * sim_dim_;
    const float* ra = base + static_cast<size_t>(a) * sim_dim_;
    const float* rb = base + static_cast<size_t>(b) * sim_dim_;
    double dot = 0.0;
    for (uint32_t d = 0; d < sim_dim_; ++d) dot += static_cast<double>(ra[d]) * rb[d];
    return static_cast<float>(dot);
}

uint32_t ExpertPolicy::substitute_for(uint32_t layer, uint32_t expert_id,
                                      float weight, float max_weight,
                                      bool (*is_resident)(void*, uint32_t, uint32_t),
                                      void* ctx) noexcept {
    if (!sim_ || !cfg_.enable_substitution || !is_resident) return kNoSubstitute;
    if (layer >= n_layers_ || expert_id >= n_experts_ || sim_dim_ == 0) return kNoSubstitute;

    // Importance gate first. This is the cheap test and it is the one that bounds the
    // error: a substituted expert contributes weight * (wrong activation), so the
    // approximation is only defensible for experts that barely contribute.
    if (cfg_.substitution_max_weight_ratio <= 0.0f) return kNoSubstitute;
    if (max_weight <= 0.0f) return kNoSubstitute;
    if (weight > cfg_.substitution_max_weight_ratio * max_weight) return kNoSubstitute;

    stats_.substitution_checked++;

    const float* base = sim_ + static_cast<size_t>(layer) * n_experts_ * sim_dim_;
    const float* want = base + static_cast<size_t>(expert_id) * sim_dim_;

    // A degenerate signature has no direction to match against.
    double self = 0.0;
    for (uint32_t d = 0; d < sim_dim_; ++d) self += static_cast<double>(want[d]) * want[d];
    if (self < 1e-12) { stats_.substitution_rejects++; return kNoSubstitute; }

    // Linear scan over the layer's experts. O(n_experts * sim_dim) per *miss*, which
    // sounds worse than it is: a miss already costs a disk read, and this runs once per
    // missing expert rather than once per token. It is also the only place in the policy
    // that is not O(n_experts).
    float    best_sim = -2.0f;
    uint32_t best     = kNoSubstitute;
    for (uint32_t e = 0; e < n_experts_; ++e) {
        if (e == expert_id) continue;
        if (!is_resident(ctx, layer, e)) continue;
        if (cfg_.substitution_min_hits > 0) {
            const ExpertPolicyState* st = slot(layer, e);
            if (st->hits < cfg_.substitution_min_hits) continue;
        }
        const float* cand = base + static_cast<size_t>(e) * sim_dim_;
        double dot = 0.0;
        for (uint32_t d = 0; d < sim_dim_; ++d) dot += static_cast<double>(want[d]) * cand[d];
        if (static_cast<float>(dot) > best_sim) {
            best_sim = static_cast<float>(dot);
            best     = e;
        }
    }

    if (best == kNoSubstitute || best_sim < cfg_.similarity_floor) {
        stats_.substitution_rejects++;
        return kNoSubstitute;
    }
    return best;
}

} // namespace moksha

