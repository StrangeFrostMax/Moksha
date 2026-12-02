#include "src/kv/dual_band.h"

namespace moksha {

void DualBandPlanner::init(StaticArena& arena) noexcept {
    pos_mass_ = arena.alloc_array<double>(kMaxPositions, kCacheLine);
    reset();
}

void DualBandPlanner::reset() noexcept {
    if (!pos_mass_) return;
    for (uint32_t i = 0; i < kMaxPositions; ++i) pos_mass_[i] = 0.0;
    mass_total_ = 0.0;
    queries_    = 0;
    max_seen_   = 0;
}

void DualBandPlanner::observe(const float* scores, uint32_t n_positions) noexcept {
    if (!pos_mass_ || !scores || n_positions == 0) return;
    if (n_positions > kMaxPositions) {
        // Keep the most recent positions; the far tail is what we are sizing.
        scores     += (n_positions - kMaxPositions);
        n_positions = kMaxPositions;
    }

    double sum = 0.0;
    for (uint32_t i = 0; i < n_positions; ++i) {
        const float s = scores[i];
        if (s > 0.0f) sum += static_cast<double>(s);
    }
    if (sum <= 0.0) return;

    // Normalize to a probability and accumulate into "distance from the end".
    const double inv = 1.0 / sum;
    for (uint32_t i = 0; i < n_positions; ++i) {
        const float  s   = scores[i];
        if (s <= 0.0f) continue;
        const uint32_t from_end = n_positions - 1u - i; // 0 = newest position
        pos_mass_[from_end] += static_cast<double>(s) * inv;
    }
    mass_total_ += 1.0; // one normalized distribution per observed query
    queries_++;
    if (n_positions > max_seen_) max_seen_ = n_positions;
}

float DualBandPlanner::near_mass_fraction(uint32_t w) const noexcept {
    if (!pos_mass_ || mass_total_ <= 0.0 || w == 0) return 0.0f;
    if (w > max_seen_) w = max_seen_;
    double m = 0.0;
    for (uint32_t i = 0; i < w; ++i) m += pos_mass_[i];
    return static_cast<float>(m / mass_total_);
}

uint32_t DualBandPlanner::suggest_near_window(float target, uint32_t cap) const noexcept {
    if (!pos_mass_ || mass_total_ <= 0.0) return 0;
    if (target <= 0.0f) return 0;
    if (target > 1.0f) target = 1.0f;
    if (cap == 0 || cap > max_seen_) cap = max_seen_;

    double acc = 0.0;
    for (uint32_t w = 1; w <= cap; ++w) {
        acc += pos_mass_[w - 1];
        if (acc / mass_total_ >= static_cast<double>(target)) return w;
    }
    return cap;
}

uint32_t DualBandPlanner::suggest_far_budget(float target, uint32_t near_window,
                                             uint32_t cap) const noexcept {
    if (!pos_mass_ || mass_total_ <= 0.0) return 0;
    if (target <= 0.0f) return 0;
    if (target > 1.0f) target = 1.0f;
    if (cap == 0 || cap > kMaxPositions) cap = (max_seen_ < kMaxPositions) ? max_seen_ : kMaxPositions;
    if (near_window >= cap) return 0;

    // Far band = strictly outside the near window. Mass inside the near window is
    // handled by the exact FP16 islands ring; it must not inflate this budget.
    //
    // Everything below is expressed PER QUERY (mass_total_ counts queries, not
    // positions). A recall index is consulted once per query, so a budget
    // aggregated over a whole calibration pass would over-state the index by the
    // number of queries observed -- a bug worth not shipping.
    double far_mass = 0.0;
    double max_pos  = 0.0;
    for (uint32_t i = near_window; i < cap; ++i) {
        far_mass += pos_mass_[i];
        if (pos_mass_[i] > max_pos) max_pos = pos_mass_[i];
    }
    if (far_mass <= 0.0 || max_pos <= 0.0 || queries_ == 0) return 0;
    const double nq          = static_cast<double>(queries_);
    const double far_per_q   = far_mass / nq;
    const double max_per_q   = max_pos / nq;

    // Bucket far positions by mass on a log2 scale relative to the heaviest one:
    // bucket 0 holds everything within a factor of 2 of the maximum, bucket b
    // holds a factor 2^-b down. Sweeping buckets from 0 upward ranks positions by
    // importance without an O(n log n) sort -- bounded, branch-light, no allocation.
    constexpr uint32_t kBuckets = 32;
    double   bucket_mass[kBuckets] = {};
    uint32_t bucket_cnt[kBuckets]  = {};
    for (uint32_t i = near_window; i < cap; ++i) {
        const double m = pos_mass_[i];
        if (m <= 0.0) continue;
        double       rel = m / max_per_q;
        uint32_t     b   = 0;
        while (b + 1 < kBuckets && rel < 0.5) {
            rel *= 2.0;
            b++;
        }
        bucket_mass[b] += m / nq;
        bucket_cnt[b]++;  // total spike-count across queries; divided by nq on use
    }
    (void)far_mass;

    const double need = static_cast<double>(target) * far_per_q;
    double   acc      = 0.0;
    uint32_t positions = 0;
    for (uint32_t b = 0; b < kBuckets; ++b) {
        if (bucket_cnt[b] == 0) continue;
        const double avg_pl_b = static_cast<double>(bucket_cnt[b]) / nq;
        if (acc + bucket_mass[b] <= need) {
            acc += bucket_mass[b];
            positions += static_cast<uint32_t>(avg_pl_b + 0.5);
            continue;
        }
        // Partial bucket: take the proportional share of its per-query positions.
        const double frac   = (need - acc) / bucket_mass[b];
        const double avg_pl = static_cast<double>(bucket_cnt[b]) / nq;
        positions += static_cast<uint32_t>(frac * avg_pl + 0.5);
        acc = need;
        break;
    }
    if (positions == 0) positions = 1;
    return (positions > cap - near_window) ? (cap - near_window) : positions;
}

float DualBandPlanner::far_block_sparsity(uint32_t block, float epsilon) const noexcept {
    if (!pos_mass_ || mass_total_ <= 0.0 || block == 0) return 0.0f;
    const uint32_t n = max_seen_;
    if (n < block) return 0.0f;

    const double total = mass_total_;
    const double thr   = static_cast<double>(epsilon) / static_cast<double>(n / block);

    uint32_t sparse_blocks = 0;
    uint32_t blocks        = 0;
    for (uint32_t base = 0; base + block <= n; base += block) {
        double m = 0.0;
        for (uint32_t i = 0; i < block; ++i) m += pos_mass_[base + i];
        if (m / total < thr) sparse_blocks++;
        blocks++;
    }
    if (blocks == 0) return 0.0f;
    return static_cast<float>(sparse_blocks) / static_cast<float>(blocks);
}

uint32_t DualBandPlanner::mass_span(float target) const noexcept {
    if (!pos_mass_ || mass_total_ <= 0.0) return 0;
    if (target <= 0.0f) return 0;
    if (target > 1.0f) target = 1.0f;
    // Walk offsets newest-first: how far back you must read to reach `target`.
    double acc = 0.0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < max_seen_; ++i) {
        acc += pos_mass_[i];
        n++;
        if (acc / mass_total_ >= static_cast<double>(target)) break;
    }
    return n;
}

} // namespace moksha
