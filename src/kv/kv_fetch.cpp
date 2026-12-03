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

// Maintain a binary min-heap on (scores[], pos[]) so the lowest-scoring entry sits at index 0.
// Tie-break: prefer MORE RECENT position (higher pos => better), so older pos sits higher in min-heap!
inline bool heap_less(uint8_t sc_a, uint32_t pos_a, uint8_t sc_b, uint32_t pos_b) noexcept {
    return (sc_a != sc_b) ? (sc_a < sc_b) : (pos_a < pos_b);
}

inline void min_heap_sift_up(uint8_t* scores, uint32_t* pos, uint32_t idx) noexcept {
    while (idx > 0) {
        const uint32_t parent = (idx - 1u) >> 1;
        if (!heap_less(scores[idx], pos[idx], scores[parent], pos[parent])) break;
        const uint8_t  ts = scores[parent];
        const uint32_t tp = pos[parent];
        scores[parent]    = scores[idx];
        pos[parent]       = pos[idx];
        scores[idx]       = ts;
        pos[idx]          = tp;
        idx               = parent;
    }
}

inline void min_heap_sift_down(uint8_t* scores, uint32_t* pos, uint32_t n, uint32_t idx) noexcept {
    for (;;) {
        const uint32_t l = (idx << 1) + 1u;
        const uint32_t r = l + 1u;
        uint32_t smallest = idx;
        if (l < n && heap_less(scores[l], pos[l], scores[smallest], pos[smallest])) smallest = l;
        if (r < n && heap_less(scores[r], pos[r], scores[smallest], pos[smallest])) smallest = r;
        if (smallest == idx) break;
        const uint8_t  ts = scores[idx];
        const uint32_t tp = pos[idx];
        scores[idx]       = scores[smallest];
        pos[idx]          = pos[smallest];
        scores[smallest]  = ts;
        pos[smallest]     = tp;
        idx               = smallest;
    }
}

inline void sort_positions_asc(uint32_t* arr, uint32_t n) noexcept {
    // Shellsort (Ciura sequence 2048, 861, 359, 155, 57, 23, 10, 4, 1):
    // O(M log M) up to kMaxRecallM = 1024, zero recursion, zero extra memory
    static constexpr uint32_t kGaps[9] = {2048, 861, 359, 155, 57, 23, 10, 4, 1};
    for (uint32_t g = 0; g < 9; ++g) {
        const uint32_t gap = kGaps[g];
        for (uint32_t i = gap; i < n; ++i) {
            const uint32_t tmp = arr[i];
            uint32_t j = i;
            while (j >= gap && arr[j - gap] > tmp) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = tmp;
        }
    }
}

} // namespace

uint64_t KvFetchIndex::pack_sign_sketch64(const float* v_rot, uint32_t dim) noexcept {
    if (dim == 0) return 0;
    uint64_t bits = 0;
    const uint32_t n = (dim < 64u) ? dim : 64u;
    // Proportional stride across ALL dim channels so non-power-of-two dims (e.g. 96, 192, 576)
    // sample every FWHT sub-block uniformly without ignoring trailing coordinates!
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t idx = (i * dim) / n;
        if (v_rot[idx] >= 0.0f) {
            bits |= (1ULL << i);
        }
    }
    return bits;
}

bool KvFetchIndex::init(uint32_t n_layers, uint32_t n_kv_heads, uint32_t max_seq_len,
                        StaticArena& arena) noexcept {
    if (n_layers == 0 || n_kv_heads == 0 || max_seq_len == 0) return false;
    uint32_t* caps = arena.alloc_array<uint32_t>(n_layers);
    if (!caps) return false;
    for (uint32_t l = 0; l < n_layers; ++l) caps[l] = max_seq_len;
    return init_per_layer(n_layers, n_kv_heads, caps, arena);
}

bool KvFetchIndex::init_per_layer(uint32_t n_layers, uint32_t n_kv_heads, const uint32_t* layer_caps,
                                  StaticArena& arena) noexcept {
    n_layers_        = n_layers;
    n_kv_heads_      = n_kv_heads;
    total_pos_slots_ = 0;
    if (n_layers == 0 || n_kv_heads == 0 || !layer_caps) return true;

    layer_caps_    = arena.alloc_array<uint32_t>(n_layers);
    layer_offsets_ = arena.alloc_array<size_t>(n_layers);
    if (!layer_caps_ || !layer_offsets_) return false;

    size_t cur = 0;
    for (uint32_t l = 0; l < n_layers; ++l) {
        layer_caps_[l]    = layer_caps[l];
        layer_offsets_[l] = cur;
        cur += static_cast<size_t>(layer_caps[l]);
    }
    total_pos_slots_ = cur;
    if (total_pos_slots_ == 0) {
        sketches_ = nullptr;
        return true;
    }
    sketches_ = arena.alloc_array<uint64_t>(total_pos_slots_ * static_cast<size_t>(n_kv_heads));
    return sketches_ != nullptr;
}

void KvFetchIndex::reset() noexcept {
    if (sketches_ && total_pos_slots_ > 0) {
        std::memset(sketches_, 0,
                    total_pos_slots_ * static_cast<size_t>(n_kv_heads_) * sizeof(uint64_t));
    }
}

void KvFetchIndex::record_key_sketch(uint32_t layer, uint32_t kv_head, uint32_t pos,
                                     const float* k_rot, uint32_t head_dim) noexcept {
    if (!sketches_ || layer >= n_layers_ || kv_head >= n_kv_heads_) return;
    const uint32_t cap = layer_caps_[layer];
    if (cap == 0) return;
    // `pos` is a per-sequence position and `cap` is that slot's window, so a sequence
    // never indexes outside the directory no matter how many slots share the model.
    const uint32_t rpos = pos % cap;
    const size_t   base = (layer_offsets_[layer] + static_cast<size_t>(rpos)) * n_kv_heads_ + kv_head;
    sketches_[base]     = pack_sign_sketch64(k_rot, head_dim);
}

uint32_t KvFetchIndex::top_matching_positions(uint32_t layer, uint32_t kv_head, uint32_t seq_len,
                                              const float* q_rot, uint32_t head_dim, uint32_t top_m,
                                              uint32_t* out_positions) const noexcept {
    if (!sketches_ || seq_len == 0 || !out_positions || top_m == 0 ||
        layer >= n_layers_ || kv_head >= n_kv_heads_) {
        return 0;
    }
    const uint32_t cap = layer_caps_[layer];
    if (cap == 0) return 0;
    if (seq_len > cap) seq_len = cap;
    if (top_m > kMaxRecallM) top_m = kMaxRecallM;
    if (top_m > seq_len) top_m = seq_len;

    const uint64_t qbits = pack_sign_sketch64(q_rot, head_dim);
    const size_t   lbase = layer_offsets_[layer] * n_kv_heads_ + kv_head;

    uint8_t  heap_scores[kMaxRecallM];
    uint32_t filled = 0;

    for (uint32_t p = 0; p < seq_len; ++p) {
        const uint64_t sketch = sketches_[lbase + static_cast<size_t>(p) * n_kv_heads_];
        const uint8_t  score  = popcnt64_fast(~(qbits ^ sketch));
        if (filled < top_m) {
            heap_scores[filled]   = score;
            out_positions[filled] = p;
            min_heap_sift_up(heap_scores, out_positions, filled);
            filled++;
        } else if (heap_less(heap_scores[0], out_positions[0], score, p)) {
            heap_scores[0]   = score;
            out_positions[0] = p;
            min_heap_sift_down(heap_scores, out_positions, filled, 0);
        }
    }

    sort_positions_asc(out_positions, filled);
    return filled;
}

uint32_t KvFetchIndex::select_sparse_positions(uint32_t layer, uint32_t kv_head,
                                               uint32_t start_t, uint32_t seq_pos,
                                               const float* q_rot, uint32_t head_dim,
                                               uint32_t top_m, uint32_t* out_positions) const noexcept {
    if (!sketches_ || !out_positions || seq_pos < start_t ||
        layer >= n_layers_ || kv_head >= n_kv_heads_) {
        return 0;
    }
    const uint32_t cap = layer_caps_[layer];
    if (cap == 0) return 0;
    if (top_m > kMaxRecallM) top_m = kMaxRecallM;

    const uint32_t span = seq_pos - start_t + 1;
    if (top_m == 0 || span <= top_m) {
        for (uint32_t i = 0; i < span; ++i) out_positions[i] = start_t + i;
        return span;
    }

    const uint32_t sink_n = (top_m >= 16u) ? 4u : 1u;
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
        const size_t   lbase = layer_offsets_[layer] * n_kv_heads_ + kv_head;

        uint32_t* mid_pos = out_positions + out_n;
        uint8_t   heap_scores[kMaxRecallM];
        uint32_t  filled = 0;

        for (uint32_t p = mid_begin; p < mid_end; ++p) {
            const uint32_t rpos   = p % cap;
            const uint64_t sketch = sketches_[lbase + static_cast<size_t>(rpos) * n_kv_heads_];
            const uint8_t  score  = popcnt64_fast(~(qbits ^ sketch));
            if (filled < mid_m) {
                heap_scores[filled] = score;
                mid_pos[filled]     = p;
                min_heap_sift_up(heap_scores, mid_pos, filled);
                filled++;
            } else if (heap_less(heap_scores[0], mid_pos[0], score, p)) {
                heap_scores[0] = score;
                mid_pos[0]     = p;
                min_heap_sift_down(heap_scores, mid_pos, filled, 0);
            }
        }

        sort_positions_asc(mid_pos, filled);
        out_n += filled;
    }

    for (uint32_t i = 0; i < local_n; ++i) {
        out_positions[out_n++] = mid_end + i;
    }
    return out_n;
}

} // namespace moksha
