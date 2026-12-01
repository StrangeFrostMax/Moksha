#ifndef MOKSHA_MOE_PHYSICAL_STORE_H
#define MOKSHA_MOE_PHYSICAL_STORE_H

#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/moe/expert_index.h"
#include "src/pal/pal.h"

namespace moksha {

struct ExpertPtrs {
    const void* gate;
    const void* up;
    const void* down;
    GgmlType    gate_type;
    GgmlType    up_type;
    GgmlType    down_type;
    bool        is_cold_transient; // Signals AVX-VNNI NTA cache-bypass load
};

// ============================================================================
// Dual-Regime Physical Store P (Zero Impact on Deterministic Logical Cache L!)
//   - Regime A (RESIDENT): Zero-copy views directly into mapped GGUF + WILLNEED
//   - Regime B (PAGED_ASYNC): 1-expert-per-slot HOT + STAGE arena, L1-resident
//     uint16_t slot_table[L*E], LFU-with-aging, prefill vote-freeze, async
//     QD=32 DMA ring, and mzCache memory-pressure page discard!
// ============================================================================
class PhysicalStore {
public:
    static constexpr uint16_t kInvalidSlot = 0xFFFFu;

    PhysicalStore() noexcept = default;
    ~PhysicalStore() noexcept { shutdown(); }

    PhysicalStore(const PhysicalStore&) = delete;
    PhysicalStore& operator=(const PhysicalStore&) = delete;

    bool init(const GgufReader& gguf, const ModelHParams& hp, const ExpertIndex& index,
              moksha_io_regime_t regime, float slot_fraction, uint32_t io_threads,
              StaticArena& arena) noexcept;
    void shutdown() noexcept;

    bool is_zero_copy_resident() const noexcept { return zero_copy_; }
    uint32_t total_slots() const noexcept { return n_slots_; }
    uint32_t active_slots() const noexcept { return n_active_slots_; }
    bool uses_kernel_io_ring() const noexcept {
        return io_q_ ? pal::io_queue_uses_kernel_ring(io_q_) : false;
    }

    // Issue non-blocking async lookahead prefetch into STAGE slots (or madvise WILLNEED)
    void prefetch_experts_async(uint32_t layer, const uint32_t* expert_ids, uint32_t count) noexcept;

    // Acquire resident pointers for all selected experts at layer (waits on in-flight STAGE DMA
    // or loads synchronously on cold miss; policy_votes == false freezes LFU counts during prefill!)
    void acquire_layer_experts(uint32_t layer, const uint32_t* expert_ids, uint32_t count,
                               bool policy_votes, ExpertPtrs* out_ptrs,
                               uint64_t* io_hits, uint64_t* io_misses,
                               uint64_t* io_cold_bytes, double* io_stall_ms) noexcept;

    void release_layer_leases(uint32_t layer, const uint32_t* expert_ids, uint32_t count) noexcept;

    // mzCache mobile/OS memory-pressure elasticity: discards physical RAM pages of cold slots
    // while strictly preserving active >= top_k slots and NEVER touching Logical Cache L!
    uint64_t trim_memory(uint64_t target_free_bytes) noexcept;

private:
    enum class SlotState : uint8_t {
        FREE     = 0,
        INFLIGHT = 1,
        READY    = 2,
        DISCARDED= 3
    };

    struct SlotMeta {
        uint16_t  layer;
        uint16_t  expert_id;
        uint16_t  freq_count;    // LFU-with-periodic-aging counter
        uint8_t   lease_count;   // Pin while in-use by current layer
        uint8_t   pending_reads; // Exact count of in-flight async slice reads (0 => READY!)
        uint8_t   flags;         // bit 0: pinned_layer0; bit 1: stage_slot
        SlotState state;
        uint64_t  last_touch;
    };

    void     drain_completed_io(bool wait_at_least_one) noexcept;
    uint16_t alloc_victim_slot(bool for_stage_prefetch) noexcept;
    void     evict_slot(uint16_t s) noexcept;

    const GgufReader*  gguf_           = nullptr;
    const ExpertIndex* index_          = nullptr;
    pal::AsyncIoQueue* io_q_           = nullptr;

    bool               zero_copy_      = false;
    uint32_t           n_layers_       = 0;
    uint32_t           n_experts_      = 0;
    uint32_t           min_keep_slots_ = 0;
    uint32_t           n_slots_        = 0;
    uint32_t           n_hot_slots_    = 0;
    uint32_t           n_active_slots_ = 0;
    size_t             slot_bytes_     = 0;

    uint8_t*           slot_arena_     = nullptr;
    uint16_t*          slot_table_     = nullptr; // L1-resident [n_layers * n_experts] -> slot_idx
    SlotMeta*          slots_          = nullptr;
    uint64_t           access_tick_    = 1;
    uint32_t           stage_cursor_   = 0;
};

} // namespace moksha

#endif // MOKSHA_MOE_PHYSICAL_STORE_H
