#ifndef MOKSHA_MOE_DENSE_PINGPONG_STORE_H
#define MOKSHA_MOE_DENSE_PINGPONG_STORE_H

#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "src/pal/pal.h"

namespace moksha {

// ============================================================================
// DensePingPongStore — Regime B (PAGED_ASYNC) Streaming Engine for Dense FFNs
//   - Pins k_pin Dense FFN layers in StaticArena (Prefix + Strided Anchors) so
//     RAM-Spine speculative drafting runs at 0 cold SSD bytes!
//   - Streams all remaining (n_dense - k_pin) Dense FFN layers asynchronously
//     through a 2-slot 4096B-aligned Ping-Pong DMA arena via pal::AsyncIoQueue
//     (Linux io_uring / Win32 IoRing / pread pool), handling arbitrary 32B/4096B
//     GGUF tensor offsets via 4096B-aligned envelope reads + exact lead_pad!
//   - Overlaps layer N+1 FFN DMA with layer N FFN compute + layer N+1 Attention,
//     plus Cross-Step Keep-Busy prefetch across LM_head + sampling + drafting!
// ============================================================================
class DensePingPongStore {
public:
    static constexpr uint32_t kMaxLayers = 256;
    // Prefetch ring depth. 2 = classic ping-pong (one layer ahead). Deeper rings issue
    // more concurrent DMA so the device queue never runs dry between layers, which is
    // what turns per-layer stalls into a stream. Measured: see docs/DENSE_SIDECAR_RESEARCH.md.
    static constexpr uint32_t kMaxSlots = 6;
    static constexpr uint32_t default_slot_count() noexcept { return 2u; }
    static uint32_t slot_count_from_env() noexcept;  // MOKSHA_PREFETCH_SLOTS, clamped [2, kMaxSlots]
    // Depth that `bytes` can afford: floor(bytes / slot_stride), clamped [2, kMaxSlots].
    static uint32_t slot_count_for_bytes(size_t bytes, size_t slot_stride) noexcept;
    uint32_t slot_count() const noexcept { return n_slots_; }  // ring depth actually allocated

    struct Plan {
        bool     active                = false;
        uint32_t n_dense_layers        = 0;
        uint32_t n_pinned              = 0;
        uint32_t n_streamed            = 0;
        size_t   total_dense_ffn_bytes = 0;
        size_t   pinned_ffn_bytes      = 0;
        size_t   streamed_ffn_bytes    = 0;
        size_t   slot_stride_bytes     = 0; // Per Ping-Pong slot (n_slots total in arena)
        bool     is_dense_ffn[kMaxLayers]{};
        bool     is_pinned[kMaxLayers]{};
    };

    static Plan compute_plan(const GgufReader& gguf, const ModelHParams& hp,
                             moksha_io_regime_t regime, float slot_fraction,
                             uint64_t ram_budget_bytes, size_t non_dense_fixed_bytes) noexcept;

    DensePingPongStore() noexcept = default;
    ~DensePingPongStore() noexcept { shutdown(); }

    DensePingPongStore(const DensePingPongStore&) = delete;
    DensePingPongStore& operator=(const DensePingPongStore&) = delete;

    // `requested_depth` (0 = decide) is the ring depth the memory plan chose. It exists because
    // the ring was previously sized ONLY by MOKSHA_PREFETCH_SLOTS: an environment variable that
    // knows nothing about the budget or the model. Measured, 8-layer/4096-n_ff streamed fixture:
    // depth 2 = 68.8 ms, depth 6 = 42.1 ms for 16 steps (1.63x) at +4 MiB of RSS. A fixed depth
    // of 2 left that on the table at every budget. The env var still overrides, for testing.
    bool init(const GgufReader& gguf, const ModelHParams& hp, const Plan& plan,
              uint32_t io_threads, StaticArena& arena,
              const char* sidecar_path = nullptr, bool try_direct_io = false,
              float bitplane_tail_threshold = 0.0f, uint32_t requested_depth = 0) noexcept;
    void shutdown() noexcept;

    bool     enabled() const noexcept { return active_; }
    bool     has_sidecar() const noexcept { return bp_active_; }
    uint64_t plane0_reads() const noexcept { return plane0_reads_; }

    // Prefetch usefulness: of the slots this store prefetched ahead of demand, how many
    // were actually reused before being displaced. The ratio is the signal Strata's
    // `gate_capacity()` closes its read-ahead on (STRATA_IO_PF_GATE_USEFUL, default 0.10):
    // read-ahead that is never used costs I/O and cache occupancy for nothing. Here it is
    // MEASURED AND PUBLISHED ONLY -- nothing gates on it yet, because a gate needs a
    // measured crossover on a real model and there is none here. See docs/STRATA_REVIEW.md.
    uint64_t prefetch_slots_issued() const noexcept { return prefetch_issued_; }
    uint64_t prefetch_slots_used()   const noexcept { return prefetch_used_; }
    uint32_t total_dense_layers() const noexcept { return n_dense_layers_; }
    uint32_t pinned_count() const noexcept { return n_pinned_; }
    uint32_t streamed_count() const noexcept { return n_streamed_; }
    // Was `2 *` while the arena allocates `n_slots_ *`. Unused at the time, so it never lied to
    // anyone -- but it was one call site away from under-reporting RSS by 3x at depth 6.
    size_t   pingpong_arena_bytes() const noexcept { return active_ ? (n_slots_ * slot_stride_) : 0; }

    bool is_dense_layer(uint32_t layer) const noexcept {
        return (layer < n_layers_) && is_dense_[layer];
    }
    bool is_pinned(uint32_t layer) const noexcept {
        return (layer < n_layers_) && is_pinned_[layer];
    }
    bool is_streamed(uint32_t layer) const noexcept {
        return active_ && (layer < n_layers_) && (layer_to_ord_[layer] >= 0);
    }

    bool consume_io_error() noexcept {
        if (io_q_ && pal::io_queue_consume_error(io_q_)) {
            io_error_ = true;
        }
        const bool e = io_error_;
        io_error_    = false;
        return e;
    }

    // Ensure streamed layer `layer` is in flight upon entering its Attention/GDN block
    void on_enter_layer_attn(uint32_t layer) noexcept;

    // Cross-Step Keep-Busy: stage stream_schedule_[0] across LM_head + sampling + drafting!
    void prefetch_first_streamed_layer() noexcept;

    // Wait for `layer`'s Ping-Pong slot (if not already READY), expose exact tensor pointers,
    // and immediately dispatch async DMA for the next unpinned layer into the opposite slot!
    bool acquire_layer(uint32_t layer, const void** out_gate, const void** out_up,
                       const void** out_down, uint64_t* io_hits, uint64_t* io_misses,
                       uint64_t* io_cold_bytes, double* io_stall_ms) noexcept;

    void release_layer(uint32_t layer) noexcept;

    uint64_t trim_memory() noexcept;

private:
    struct CompExtent {
        bool     present      = false;
        uint64_t aligned_off  = 0;
        size_t   aligned_len  = 0;
        size_t   raw_bytes    = 0;
        size_t   slot_dst_off = 0;
        uint32_t lead_pad     = 0;
    };

    struct LayerDmaDesc {
        CompExtent comp[3]{}; // 0: gate (optional), 1: up, 2: down
        GgmlType   comp_type[3]{};
        size_t     raw_total_bytes = 0;
        uint64_t   bp_offset       = 0;
        uint32_t   bp_plane0_bytes = 0;
        uint32_t   bp_slot_bytes   = 0;
        bool       bp_two_plane    = false;
    };

    struct PingPongSlot {
        uint8_t* base           = nullptr;
        uint8_t* bp_raw         = nullptr;
        int32_t  loaded_ord     = -1;
        uint32_t pending_reqs   = 0;
        bool     ready          = false;
        bool     leased         = false;
        bool     was_prefetched = false;
        bool     needs_unpack   = false;
        bool     is_plane0_only = false;
        uint32_t epoch          = 0;
    };

    void unpack_slot_if_needed(uint32_t s) noexcept;
    void drain_completions(bool wait_at_least_one) noexcept;
    void dispatch_ord(uint32_t ord, bool is_prefetch) noexcept;

    bool               active_         = false;
    bool               bp_active_      = false;
    bool               bp_plane0_mode_ = false;
    bool               io_error_       = false;
    uint32_t           n_layers_       = 0;
    uint32_t           n_dense_layers_ = 0;
    uint32_t           n_pinned_       = 0;
    uint32_t           n_streamed_     = 0;
    size_t             slot_stride_    = 0;
    size_t             bp_raw_stride_  = 0;
    uint32_t           epoch_counter_  = 1;
    uint64_t           plane0_reads_   = 0;
    uint64_t           prefetch_issued_ = 0;   // slots dispatched with is_prefetch = true
    uint64_t           prefetch_used_   = 0;   // ...that a demand hit then found ready

    const GgufReader*  gguf_           = nullptr;
    pal::FileHandle    bp_file_{};
    pal::AsyncIoQueue* io_q_           = nullptr;
    PingPongSlot       slots_[kMaxSlots]{};
    uint32_t           n_slots_        = 2;

    bool               is_dense_[kMaxLayers]{};
    bool               is_pinned_[kMaxLayers]{};
    int32_t            layer_to_ord_[kMaxLayers]{};
    uint32_t           stream_schedule_[kMaxLayers]{};
    LayerDmaDesc*      descs_          = nullptr;
};

} // namespace moksha

#endif // MOKSHA_MOE_DENSE_PINGPONG_STORE_H
