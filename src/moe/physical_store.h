#ifndef MOKSHA_MOE_PHYSICAL_STORE_H
#define MOKSHA_MOE_PHYSICAL_STORE_H

#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/moe/expert_index.h"
#include "src/moe/logical_cache.h"
#include "src/moe/expert_policy.h"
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
//     QD=32 DMA ring (from GGUF OR 1-extent .moksha.bp sidecar!), and mzCache!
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
              StaticArena& arena, float bitplane_tail_threshold = 0.0f,
              const ExpertPolicyConfig* policy = nullptr) noexcept;

    // v1.7 GPU half: attach an expert-mirror owner. When set, every expert lease
    // whose id is in the affinity's hot set is dequantized into its F32 mirror at
    // acquire time -- the one moment the weights are already resident, so the copy
    // needs no second disk read. Null (the default) leaves behaviour byte-identical.
    //
    // Forward-declared here so physical_store does not depend on the Vulkan headers.
    void set_expert_mirror(class VulkanExpertAffinity* aff) noexcept { expert_mirror_ = aff; }

    // Observation hook from the engine's routing step (activation heat + leases).
    void observe_route(uint32_t layer, const SelectedExpert* sel, uint32_t k,
                       uint32_t tick) noexcept;
    const ExpertPolicy& policy() const noexcept { return policy_; }
    uint32_t policy_tick() const noexcept { return policy_tick_; }
    uint32_t policy_pins() const noexcept { return policy_pins_; }
    void advance_policy_tick() noexcept { policy_tick_++; }
    void reset_policy() noexcept { policy_.reset(); policy_tick_ = 1; }
    void shutdown() noexcept;

    uint64_t plane0_reads() const noexcept { return plane0_reads_; }
    uint64_t plane1_upgrades() const noexcept { return plane1_upgrades_; }

    bool is_zero_copy_resident() const noexcept { return zero_copy_; }
public:
    // True when experts are read from a mapped file and no slot cache exists. Substitution
    // is meaningless in that regime (there is no miss to substitute for), and building its
    // signatures would cost a full extra read pass for nothing.
    bool resident_regime() const noexcept { return zero_copy_; }
    uint32_t total_slots() const noexcept { return n_slots_; }
    uint32_t active_slots() const noexcept { return n_active_slots_; }
    bool uses_kernel_io_ring() const noexcept {
        return io_q_ ? pal::io_queue_uses_kernel_ring(io_q_) : false;
    }
    bool consume_io_error() noexcept {
        if (io_q_ && pal::io_queue_consume_error(io_q_)) {
            io_error_ = true;
        }
        const bool e = io_error_;
        io_error_    = false;
        return e;
    }

    void prefetch_experts_async(uint32_t layer, const uint32_t* expert_ids, uint32_t count) noexcept;

    // M5 -- forward (next-use) victim selection.
    //
    // `victim_cost` is purely backward-looking: heat, lease and read age. Belady-style
    // eviction wants the slot whose NEXT use is furthest away, and this engine already
    // knows the near future: `issue_fate_lookahead` predicts the experts of layers
    // cur+1..cur+2 from the current residual and hands them to
    // `prefetch_experts_async`. Until now that information only admitted and prefetched;
    // it never voted on what to throw away, so a slot holding a predicted expert could
    // be evicted moments before it was needed.
    //
    // `record_prediction` stamps each predicted (layer, expert) with the tick at which
    // the prediction was made. During a victim scan a slot whose stamp is within
    // `kPredictionHorizonTicks` is skipped: the router is expected to ask for it again
    // within the horizon, so it is a worse victim than any slot with no prediction at
    // all. This changes residency only -- routing, arithmetic and logits are untouched,
    // so it cannot move a token. Whether it reduces cold misses is measured, not assumed.
    //
    // Off unless MOKSHA_POLICY_FORWARD_VICTIM is in the policy mask AND a caller supplies
    // predictions, so the v1.6 heat-ranked path remains bit-identical when unused.
    void enable_forward_victim(uint32_t horizon_ticks) noexcept;

    uint64_t forward_victim_protected() const noexcept { return m5_protected_; }
    uint64_t forward_victim_scanned()   const noexcept { return m5_scanned_; }

    void record_prediction(uint32_t layer, const uint32_t* expert_ids, uint32_t count,
                           uint32_t tick) noexcept;

    // `gate_reference_weight`, when non-null, is the strongest router weight in the
    // ROUTING DECISION this acquisition belongs to, and it is the reference the
    // substitution importance gate compares against. It must be supplied by callers whose
    // acquisition covers a subset of one decision (the prefill path acquires one expert at
    // a time); when null, the maximum of `expert_weights` is used, which is only correct
    // when the whole decision is passed in one call. Getting this wrong silently disables
    // the gate.
    //
    // `effective_ids`, when non-null, receives the expert id each output pointer
    // actually refers to. Normally that equals expert_ids[i]; under resident
    // substitution it can differ, and the executor MUST weight and accumulate with the
    // substituted id's slot rather than the requested one.
    void acquire_layer_experts(uint32_t layer, const uint32_t* expert_ids, uint32_t count,
                               bool policy_votes, ExpertPtrs* out_ptrs,
                               uint64_t* io_hits, uint64_t* io_misses,
                               uint64_t* io_cold_bytes, double* io_stall_ms,
                               const float* expert_weights = nullptr,
                               uint32_t* effective_ids = nullptr,
                               const float* gate_reference_weight = nullptr) noexcept;

    void release_layer_leases(uint32_t layer, const uint32_t* expert_ids, uint32_t count) noexcept;

    // INV-2 Zero-I/O Drafter Peek: returns true ONLY if expert is already resident & unpacked in RAM!
    // Never issues disk I/O, never evicts, and never mutates freq_count or last_touch!
    bool try_peek_resident_expert(uint32_t layer, uint32_t expert_id,
                                  ExpertPtrs* out_ptrs) const noexcept;

    uint64_t trim_memory(uint64_t target_free_bytes) noexcept;

private:
    enum class SlotState : uint8_t {
        FREE      = 0,
        INFLIGHT  = 1,
        READY     = 2,
        DISCARDED = 3
    };

    struct SlotMeta {
        uint16_t  layer;
        uint16_t  expert_id;
        uint16_t  freq_count;
        uint8_t   lease_count;
        uint8_t   pending_reads;
        uint8_t   flags;         // b0: pinned; b1: stage; b2: full_unpack; b3: p0_unpack; b4: is_p0_only
        SlotState state;
        uint64_t  last_touch;
    };

    void     unpack_sidecar_slot_if_needed(uint8_t* slot, const ExpertEntry& ent,
                                          bool p0_only) noexcept;
    void     upgrade_slot_plane1_sync(uint16_t s, uint64_t* io_cold_bytes, double* io_stall_ms) noexcept;
    void     drain_completed_io(bool wait_at_least_one) noexcept;
    uint16_t alloc_victim_slot(bool for_stage_prefetch) noexcept;

public:
    // Residency predicate for the substitution policy: true when this (layer, expert)
    // currently occupies a READY or INFLIGHT slot. Const and side-effect free so the
    // policy may call it once per candidate during a miss scan.
    bool is_resident_expert(uint32_t layer, uint32_t expert_id) const noexcept {
        if (!slot_table_ || layer >= n_layers_ || expert_id >= n_experts_) return false;
        const uint16_t s = slot_table_[static_cast<size_t>(layer) * n_experts_ + expert_id];
        return s != kInvalidSlot;
    }
private:
    // Smallest activation heat among currently evictable HOT slots (bound = +inf
    // when nothing is evictable). Drives the admission comparison.
    uint32_t min_evictable_heat() const noexcept;
    bool     has_free_hot_slot() const noexcept;
    void     evict_slot(uint16_t s) noexcept;

    const GgufReader*  gguf_           = nullptr;
    const ExpertIndex* index_          = nullptr;
    pal::AsyncIoQueue* io_q_           = nullptr;

    bool               zero_copy_      = false;
    bool               io_error_       = false;
    uint32_t           n_layers_       = 0;
    uint32_t           n_experts_      = 0;

    // M5 prediction stamps: tick at which (layer, expert) was last predicted by the
    // router lookahead. 0 = never predicted. Allocated only when the forward-victim
    // policy is requested, so the default path pays nothing.
    // Kept so lazily-created tables (the forward-victim prediction table) can be
    // arena-backed instead of heap-allocated. init() already receives the arena;
    // it just was not retained, which is why enable_forward_victim() had no choice
    // but calloc.
    StaticArena*       arena_           = nullptr;
    uint32_t*          pred_tick_       = nullptr;
    uint32_t           pred_horizon_    = 0;   // ticks a prediction stays authoritative
    uint64_t           m5_scanned_      = 0;   // victim-scan steps with a forward filter active
    uint64_t           m5_protected_    = 0;   // slots skipped *because* they were predicted
    uint32_t           min_keep_slots_ = 0;
    uint32_t           n_slots_        = 0;
    uint32_t           n_hot_slots_    = 0;
    uint32_t           n_active_slots_ = 0;
    size_t             slot_bytes_     = 0;

    uint8_t*           slot_arena_     = nullptr;
    uint8_t*           bp_scratch_     = nullptr; // 4096B-aligned scratch for sidecar unpack
    uint8_t*           bypass_buf_     = nullptr; // v1.6 admission-veto transient stream target
    bool               plane0_only_active_ = false;
    uint16_t*          slot_table_     = nullptr;
    SlotMeta*          slots_          = nullptr;
    uint64_t           access_tick_    = 1;
    uint32_t           stage_cursor_   = 0;
    float              bp_tail_thresh_ = 0.0f;
    class VulkanExpertAffinity* expert_mirror_ = nullptr;
    uint64_t           plane0_reads_   = 0;
    uint64_t           plane1_upgrades_= 0;
    ExpertPolicy       policy_{};
    uint32_t           policy_tick_    = 1;
    uint32_t           policy_pins_    = 0;
};

} // namespace moksha

#endif // MOKSHA_MOE_PHYSICAL_STORE_H
