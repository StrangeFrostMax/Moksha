#include "src/kv/kv_fetch.h"
#include <cstring>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace moksha {

namespace {

inline uint8_t popcnt64_fast(uint64_t x) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    return static_cast<uint8_t>(__popcnt64(x));
#elif defined(_MSC_VER)
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return static_cast<uint8_t>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#else
    return static_cast<uint8_t>(__builtin_popcountll(x));
#endif
}

} // namespace

uint64_t KvFetchIndex::pack_sign_sketch64(const float* v_rot, uint32_t dim) noexcept {
    uint64_t bits = 0;
    const uint32_t n = (dim < 64u) ? dim : 64u;
    // Stride across rotated head dimensions when dim > 64 so every FWHT block contributes!
    const uint32_t step = (dim >= 128u) ? (dim / 64u) : 1u;
    for (uint32_t i = 0; i < n; ++i) {
        if (v_rot[i * step] >= 0.0f) {
            bits |= (1ULL << i);
        }
    }
    return bits;
}

bool KvFetchIndex::init(uint32_t n_layers, uint32_t n_kv_heads, uint32_t max_seq_len,
                        StaticArena& arena) noexcept {
    n_layers_    = n_layers;
    n_kv_heads_  = n_kv_heads;
    max_seq_len_ = max_seq_len;
    const size_t total = static_cast<size_t>(n_layers) * n_kv_heads * max_seq_len;
    sketches_ = arena.alloc_array<uint64_t>(total);
    return sketches_ != nullptr;
}

void KvFetchIndex::reset() noexcept {
    if (sketches_) {
        std::memset(sketches_, 0,
                    static_cast<size_t>(n_layers_) * n_kv_heads_ * max_seq_len_ * sizeof(uint64_t));
    }
}

void KvFetchIndex::record_key_sketch(uint32_t layer, uint32_t kv_head, uint32_t pos,
                                     const float* k_rot, uint32_t head_dim) noexcept {
    if (!sketches_ || layer >= n_layers_ || kv_head >= n_kv_heads_ || pos >= max_seq_len_) return;
    sketches_[(static_cast<size_t>(layer) * n_kv_heads_ + kv_head) * max_seq_len_ + pos] =
        pack_sign_sketch64(k_rot, head_dim);
}

uint32_t KvFetchIndex::top_matching_positions(uint32_t layer, uint32_t kv_head, uint32_t seq_len,
                                              const float* q_rot, uint32_t head_dim, uint32_t top_m,
                                              uint32_t* out_positions) const noexcept {
    if (!sketches_ || seq_len == 0 || !out_positions || top_m == 0) return 0;
    if (seq_len > max_seq_len_) seq_len = max_seq_len_;
    if (top_m > kMaxRecallM) top_m = kMaxRecallM;
    if (top_m > seq_len) top_m = seq_len;

    const uint64_t qbits = pack_sign_sketch64(q_rot, head_dim);
    const uint64_t* row  = sketches_ + (static_cast<size_t>(layer) * n_kv_heads_ + kv_head) * max_seq_len_;

    uint8_t best_scores[kMaxRecallM];
    uint32_t filled  = 0;
    uint32_t min_idx = 0;

    for (uint32_t p = 0; p < seq_len; ++p) {
        const uint64_t match_bits = ~(qbits ^ row[p]);
        const uint8_t  score      = popcnt64_fast(match_bits);
        if (filled < top_m) {
            out_positions[filled] = p;
            best_scores[filled]   = score;
            if (filled == 0 || score < best_scores[min_idx]) min_idx = filled;
            filled++;
            if (filled == top_m) {
                min_idx = 0;
                for (uint32_t i = 1; i < filled; ++i) {
                    if (best_scores[i] < best_scores[min_idx]) min_idx = i;
                }
            }
        } else if (score > best_scores[min_idx]) {
            out_positions[min_idx] = p;
            best_scores[min_idx]   = score;
            min_idx = 0;
            for (uint32_t i = 1; i < filled; ++i) {
                if (best_scores[i] < best_scores[min_idx]) min_idx = i;
            }
        }
    }

    // Insertion-sort selected positions into canonical ascending order
    for (uint32_t i = 1; i < filled; ++i) {
        const uint32_t key = out_positions[i];
        int32_t j = static_cast<int32_t>(i) - 1;
        while (j >= 0 && out_positions[j] > key) {
            out_positions[j + 1] = out_positions[j];
            --j;
        }
        out_positions[j + 1] = key;
    }
    return filled;
}

uint32_t KvFetchIndex::select_sparse_positions(uint32_t layer, uint32_t kv_head,
                                               uint32_t start_t, uint32_t seq_pos,
                                               const float* q_rot, uint32_t head_dim,
                                               uint32_t top_m, uint32_t* out_positions) const noexcept {
    if (!sketches_ || !out_positions || seq_pos < start_t) return 0;
    if (top_m > kMaxRecallM) top_m = kMaxRecallM;

    const uint32_t span = seq_pos - start_t + 1;
    if (top_m == 0 || span <= top_m) {
        for (uint32_t i = 0; i < span; ++i) out_positions[i] = start_t + i;
        return span;
    }

    // Partition budget M into:
    //   - sink_n:  up to 4 initial attention sink tokens
    //   - local_n: 25% of M (clamped to [8, 64]) recent local causal tokens
    //   - mid_m:   remaining budget (>70% of M) for 64-bit POPCNT semantic needle recall!
    const uint32_t sink_n  = (top_m >= 16u) ? 4u : 1u;
    uint32_t       local_n = top_m / 4u;
    if (local_n < 8u && top_m >= 24u) local_n = 8u;
    if (local_n > 64u) local_n = 64u;
    if (sink_n + local_n >= top_m) {
        local_n = (top_m > sink_n + 1u) ? (top_m - sink_n - 1u) : 0u;
    }
    const uint32_t mid_m = top_m - sink_n - local_n;

    uint32_t out_n = 0;
    for (uint32_t i = 0; i < sink_n; ++i) {
        out_positions[out_n++] = start_t + i;
    }

    const uint32_t mid_begin = start_t + sink_n;
    const uint32_t mid_end   = seq_pos + 1 - local_n;

    if (mid_m > 0 && mid_end > mid_begin) {
        const uint64_t qbits = pack_sign_sketch64(q_rot, head_dim);
        const uint64_t* row  = sketches_ + (static_cast<size_t>(layer) * n_kv_heads_ + kv_head) * max_seq_len_;

        uint32_t* mid_pos = out_positions + out_n;
        uint8_t   best_scores[kMaxRecallM];
        uint32_t  filled  = 0;
        uint32_t  min_idx = 0;

        for (uint32_t p = mid_begin; p < mid_end; ++p) {
            const uint32_t rpos  = p % max_seq_len_;
            const uint8_t  score = popcnt64_fast(~(qbits ^ row[rpos]));
            if (filled < mid_m) {
                mid_pos[filled]     = p;
                best_scores[filled] = score;
                if (filled == 0 || score < best_scores[min_idx]) min_idx = filled;
                filled++;
                if (filled == mid_m) {
                    min_idx = 0;
                    for (uint32_t i = 1; i < filled; ++i) {
                        if (best_scores[i] < best_scores[min_idx]) min_idx = i;
                    }
                }
            } else if (score > best_scores[min_idx]) {
                mid_pos[min_idx]     = p;
                best_scores[min_idx] = score;
                min_idx = 0;
                for (uint32_t i = 1; i < filled; ++i) {
                    if (best_scores[i] < best_scores[min_idx]) min_idx = i;
                }
            }
        }

        // Sort recalled middle positions ascending so Online-Softmax proceeds monotonically
        for (uint32_t i = 1; i < filled; ++i) {
            const uint32_t key = mid_pos[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && mid_pos[j] > key) {
                mid_pos[j + 1] = mid_pos[j];
                --j;
            }
            mid_pos[j + 1] = key;
        }
        out_n += filled;
    }

    for (uint32_t i = 0; i < local_n; ++i) {
        out_positions[out_n++] = mid_end + i;
    }
    return out_n;
}

} // namespace moksha
