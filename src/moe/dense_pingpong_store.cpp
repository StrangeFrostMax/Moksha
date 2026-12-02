#include "src/moe/dense_pingpong_store.h"

#include <cstdio>
#include <cstring>

namespace moksha {

namespace {

constexpr size_t kPageAlign = 4096;

size_t align_up_4k(size_t v) noexcept {
    return (v + (kPageAlign - 1)) & ~(kPageAlign - 1);
}

bool layer_has_dense_ffn(const GgufReader& gguf, const ModelHParams& hp, uint32_t l,
                         const GgufTensorInfo** out_gate,
                         const GgufTensorInfo** out_up,
                         const GgufTensorInfo** out_down) noexcept {
    if (l >= hp.n_layers || l >= DensePingPongStore::kMaxLayers) return false;

    char name[128];
    if (hp.layer_is_moe(l)) {
        std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", l);
        if (gguf.find_tensor(name) != nullptr) return false;
    }

    std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
    const GgufTensorInfo* t_up = gguf.find_tensor(name);
    std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
    const GgufTensorInfo* t_dn = gguf.find_tensor(name);
    if (!t_up || !t_dn || t_up->byte_size == 0 || t_dn->byte_size == 0) return false;

    std::snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
    const GgufTensorInfo* t_gt = gguf.find_tensor(name);

    if (out_gate) *out_gate = t_gt;
    if (out_up)   *out_up   = t_up;
    if (out_down) *out_down = t_dn;
    return true;
}

size_t compute_layer_slot_need(const GgufTensorInfo* t_gt,
                               const GgufTensorInfo* t_up,
                               const GgufTensorInfo* t_dn) noexcept {
    const GgufTensorInfo* arr[3] = {t_gt, t_up, t_dn};
    size_t dst_off = 0;
    for (int c = 0; c < 3; ++c) {
        if (!arr[c] || arr[c]->byte_size == 0) continue;
        const uint64_t raw_off     = arr[c]->abs_offset;
        const uint64_t aligned_off = raw_off & ~static_cast<uint64_t>(kPageAlign - 1);
        const size_t   lead_pad    = static_cast<size_t>(raw_off - aligned_off);
        const size_t   env_len     = align_up_4k(lead_pad + static_cast<size_t>(arr[c]->byte_size));
        dst_off += env_len;
    }
    return align_up_4k(dst_off);
}

} // namespace

DensePingPongStore::Plan DensePingPongStore::compute_plan(
    const GgufReader& gguf, const ModelHParams& hp, moksha_io_regime_t regime,
    float slot_fraction, uint64_t ram_budget_bytes, size_t non_dense_fixed_bytes) noexcept {
    Plan p{};
    if (hp.n_layers == 0 || hp.n_layers > kMaxLayers) return p;

    uint32_t dense_list[kMaxLayers]{};
    size_t   layer_raw[kMaxLayers]{};
    size_t   layer_slot[kMaxLayers]{};

    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const GgufTensorInfo* t_gt = nullptr;
        const GgufTensorInfo* t_up = nullptr;
        const GgufTensorInfo* t_dn = nullptr;
        if (!layer_has_dense_ffn(gguf, hp, l, &t_gt, &t_up, &t_dn)) continue;

        p.is_dense_ffn[l] = true;
        dense_list[p.n_dense_layers++] = l;
        const size_t rb = (t_gt ? static_cast<size_t>(t_gt->byte_size) : 0u) +
                          static_cast<size_t>(t_up->byte_size) +
                          static_cast<size_t>(t_dn->byte_size);
        layer_raw[l]  = rb;
        layer_slot[l] = compute_layer_slot_need(t_gt, t_up, t_dn);
        p.total_dense_ffn_bytes += rb;
    }

    if (p.n_dense_layers == 0) return p;

    // In RESIDENT regime (or when slot_fraction >= 1.0), keep all Dense FFN layers resident
    if (regime != MOKSHA_IO_PAGED_ASYNC || slot_fraction >= 0.999f) {
        for (uint32_t i = 0; i < p.n_dense_layers; ++i) {
            const uint32_t l = dense_list[i];
            p.is_pinned[l]   = true;
        }
        p.n_pinned         = p.n_dense_layers;
        p.pinned_ffn_bytes = p.total_dense_ffn_bytes;
        return p;
    }

    // Determine k_pin for PAGED_ASYNC Dense streaming
    size_t max_slot = 0;
    for (uint32_t i = 0; i < p.n_dense_layers; ++i) {
        const size_t sn = layer_slot[dense_list[i]];
        if (sn > max_slot) max_slot = sn;
    }

    uint32_t k_pin = 0;
    if (slot_fraction > 0.0f) {
        if (slot_fraction <= 0.01f) {
            k_pin = 0; // Explicit pure 2-slot minimum-RAM streaming
        } else {
            k_pin = static_cast<uint32_t>(slot_fraction * static_cast<float>(p.n_dense_layers) + 0.5f);
            if (k_pin >= p.n_dense_layers) k_pin = p.n_dense_layers - 1;
        }
    } else if (ram_budget_bytes > 0) {
        const size_t pingpong_need = 2 * max_slot + (4ULL << 20);
        if (ram_budget_bytes >= non_dense_fixed_bytes + p.total_dense_ffn_bytes) {
            // Even under PAGED_ASYNC, default auto fraction pins 25% unless full residency requested
            k_pin = (p.n_dense_layers > 1) ? ((p.n_dense_layers + 3) / 4) : 0u;
            if (k_pin >= p.n_dense_layers) k_pin = p.n_dense_layers - 1;
        } else if (ram_budget_bytes > non_dense_fixed_bytes + pingpong_need) {
            size_t rem = static_cast<size_t>(ram_budget_bytes) - (non_dense_fixed_bytes + pingpong_need);
            const size_t avg_l = (p.total_dense_ffn_bytes / p.n_dense_layers) + 4096;
            k_pin = (avg_l > 0) ? static_cast<uint32_t>(rem / avg_l) : 0u;
            if (k_pin >= p.n_dense_layers) k_pin = p.n_dense_layers - 1;
        } else {
            k_pin = 0;
        }
    } else {
        // Explicit PAGED_ASYNC with auto fraction: pin 25% RAM-Spine prefix, stream 75%
        k_pin = (p.n_dense_layers > 1) ? ((p.n_dense_layers + 3) / 4) : 0u;
        if (k_pin >= p.n_dense_layers) k_pin = p.n_dense_layers - 1;
    }

    // Prefix + Strided Anchor layout (v3.1 RAM-Spine):
    // First 75% of k_pin form a contiguous prefix for 0-NVMe self-speculative drafting;
    // remaining 25% act as evenly spaced depth anchors!
    if (k_pin > 0) {
        const uint32_t n_prefix  = (k_pin * 3 + 3) / 4;
        const uint32_t n_anchors = k_pin - n_prefix;
        for (uint32_t i = 0; i < n_prefix && i < p.n_dense_layers; ++i) {
            p.is_pinned[dense_list[i]] = true;
            p.n_pinned++;
        }
        if (n_anchors > 0 && p.n_dense_layers > n_prefix) {
            const uint32_t span = p.n_dense_layers - n_prefix;
            for (uint32_t a = 0; a < n_anchors; ++a) {
                const uint32_t idx = n_prefix + ((a + 1) * span) / (n_anchors + 1);
                if (idx < p.n_dense_layers && !p.is_pinned[dense_list[idx]]) {
                    p.is_pinned[dense_list[idx]] = true;
                    p.n_pinned++;
                }
            }
        }
    }

    size_t max_unpinned_slot = 0;
    for (uint32_t i = 0; i < p.n_dense_layers; ++i) {
        const uint32_t l = dense_list[i];
        if (p.is_pinned[l]) {
            p.pinned_ffn_bytes += layer_raw[l];
        } else {
            p.n_streamed++;
            p.streamed_ffn_bytes += layer_raw[l];
            if (layer_slot[l] > max_unpinned_slot) max_unpinned_slot = layer_slot[l];
        }
    }

    if (p.n_streamed > 0 && max_unpinned_slot > 0) {
        p.active            = true;
        p.slot_stride_bytes = max_unpinned_slot;
    }
    return p;
}

bool DensePingPongStore::init(const GgufReader& gguf, const ModelHParams& hp,
                              const Plan& plan, uint32_t io_threads,
                              StaticArena& arena) noexcept {
    shutdown();
    n_layers_       = hp.n_layers;
    n_dense_layers_ = plan.n_dense_layers;
    n_pinned_       = plan.n_pinned;
    n_streamed_     = 0;

    for (uint32_t l = 0; l < kMaxLayers; ++l) {
        is_dense_[l]     = plan.is_dense_ffn[l];
        is_pinned_[l]    = plan.is_pinned[l];
        layer_to_ord_[l] = -1;
    }

    if (!plan.active || plan.n_streamed == 0 || plan.slot_stride_bytes == 0) {
        active_ = false;
        return true;
    }

    descs_ = arena.alloc_array<LayerDmaDesc>(n_layers_);
    if (!descs_) return false;
    for (uint32_t l = 0; l < n_layers_; ++l) {
        descs_[l] = LayerDmaDesc{};
    }

    const uint64_t fsize = gguf.file().file_size;
    for (uint32_t l = 0; l < n_layers_; ++l) {
        if (!is_dense_[l] || is_pinned_[l]) continue;

        const GgufTensorInfo* arr[3] = {nullptr, nullptr, nullptr};
        if (!layer_has_dense_ffn(gguf, hp, l, &arr[0], &arr[1], &arr[2])) return false;

        LayerDmaDesc& d = descs_[l];
        size_t dst_off  = 0;
        for (int c = 0; c < 3; ++c) {
            if (!arr[c] || arr[c]->byte_size == 0) continue;
            CompExtent& ce     = d.comp[c];
            ce.present         = true;
            ce.raw_bytes       = static_cast<size_t>(arr[c]->byte_size);
            const uint64_t raw = arr[c]->abs_offset;
            ce.aligned_off     = raw & ~static_cast<uint64_t>(kPageAlign - 1);
            ce.lead_pad        = static_cast<uint32_t>(raw - ce.aligned_off);
            size_t env_len     = align_up_4k(static_cast<size_t>(ce.lead_pad) + ce.raw_bytes);
            if (ce.aligned_off + env_len > fsize) {
                env_len = static_cast<size_t>(fsize - ce.aligned_off);
            }
            ce.aligned_len  = env_len;
            ce.slot_dst_off = dst_off;
            dst_off        += align_up_4k(static_cast<size_t>(ce.lead_pad) + ce.raw_bytes);
            d.raw_total_bytes += ce.raw_bytes;
        }

        const uint32_t ord       = n_streamed_++;
        layer_to_ord_[l]         = static_cast<int32_t>(ord);
        stream_schedule_[ord]    = l;
    }

    slot_stride_ = plan.slot_stride_bytes;
    uint8_t* raw_pool = static_cast<uint8_t*>(arena.alloc(2 * slot_stride_, kPageAlign));
    if (!raw_pool) return false;

    for (int s = 0; s < 2; ++s) {
        slots_[s]            = PingPongSlot{};
        slots_[s].base       = raw_pool + static_cast<size_t>(s) * slot_stride_;
        slots_[s].loaded_ord = -1;
    }

    const uint32_t eff_io = (io_threads > 0) ? io_threads : 2u;
    io_q_ = pal::io_queue_create(&gguf.file(), 16, eff_io);
    if (!io_q_) return false;

    active_ = true;
    // Kick off initial cold prefetch of stream_schedule_[0] immediately!
    prefetch_first_streamed_layer();
    return true;
}

void DensePingPongStore::shutdown() noexcept {
    if (io_q_) {
        pal::io_queue_WaitAll(io_q_);
        pal::io_queue_destroy(io_q_);
        io_q_ = nullptr;
    }
    active_      = false;
    slot_stride_ = 0;
    for (int s = 0; s < 2; ++s) {
        slots_[s] = PingPongSlot{};
    }
}

void DensePingPongStore::drain_completions(bool wait_at_least_one) noexcept {
    if (!io_q_) return;
    uint64_t tags[16];
    const uint32_t got = pal::io_queue_reap(io_q_, wait_at_least_one ? 1u : 0u, tags, 16);
    for (uint32_t i = 0; i < got; ++i) {
        const uint32_t s     = static_cast<uint32_t>(tags[i] & 1ULL);
        const uint32_t epoch = static_cast<uint32_t>(tags[i] >> 8);
        if (slots_[s].epoch == epoch && slots_[s].pending_reqs > 0) {
            slots_[s].pending_reqs--;
            if (slots_[s].pending_reqs == 0) {
                slots_[s].ready = true;
            }
        }
    }
}

void DensePingPongStore::dispatch_ord(uint32_t ord, bool is_prefetch) noexcept {
    if (!active_ || ord >= n_streamed_ || !io_q_) return;
    drain_completions(false);

    const uint32_t s = ord & 1u;
    PingPongSlot& sl = slots_[s];

    if (sl.loaded_ord == static_cast<int32_t>(ord) && (sl.ready || sl.pending_reqs > 0)) {
        return; // Already resident or in-flight in its Ping-Pong slot!
    }
    if (sl.leased) {
        return; // Never overwrite an actively leased slot during speculative prefetch!
    }

    // Drain any prior in-flight DMA into this slot before reusing its buffer
    while (sl.pending_reqs > 0) {
        drain_completions(true);
    }

    const uint32_t      layer = stream_schedule_[ord];
    const LayerDmaDesc& d     = descs_[layer];
    const uint32_t      ep    = ++epoch_counter_;

    pal::IoReadReq reqs[3];
    uint32_t       n_req = 0;
    for (int c = 0; c < 3; ++c) {
        if (!d.comp[c].present) continue;
        reqs[n_req].dst      = sl.base + d.comp[c].slot_dst_off;
        reqs[n_req].offset   = d.comp[c].aligned_off;
        reqs[n_req].len      = d.comp[c].aligned_len;
        reqs[n_req].user_tag = (static_cast<uint64_t>(ep) << 8) | static_cast<uint64_t>(s);
        n_req++;
    }
    if (n_req == 0) return;

    sl.loaded_ord     = static_cast<int32_t>(ord);
    sl.pending_reqs   = n_req;
    sl.ready          = false;
    sl.was_prefetched = is_prefetch;
    sl.epoch          = ep;

    if (!pal::io_queue_submit(io_q_, reqs, n_req)) {
        io_error_       = true;
        sl.pending_reqs = 0;
        sl.loaded_ord   = -1;
    }
}

void DensePingPongStore::on_enter_layer_attn(uint32_t layer) noexcept {
    if (!active_ || layer >= n_layers_) return;
    const int32_t ord = layer_to_ord_[layer];
    if (ord >= 0) {
        dispatch_ord(static_cast<uint32_t>(ord), true);
    }
}

void DensePingPongStore::prefetch_first_streamed_layer() noexcept {
    if (!active_ || n_streamed_ == 0) return;
    dispatch_ord(0, true);
}

bool DensePingPongStore::acquire_layer(uint32_t layer, const void** out_gate, const void** out_up,
                                       const void** out_down, uint64_t* io_hits,
                                       uint64_t* io_misses, uint64_t* io_cold_bytes,
                                       double* io_stall_ms) noexcept {
    if (!active_ || layer >= n_layers_) return false;
    const int32_t ord_i = layer_to_ord_[layer];
    if (ord_i < 0) return false;

    const uint32_t      ord = static_cast<uint32_t>(ord_i);
    const uint32_t      s   = ord & 1u;
    PingPongSlot&       sl  = slots_[s];
    const LayerDmaDesc& d   = descs_[layer];

    drain_completions(false);

    if (sl.loaded_ord == ord_i && sl.ready) {
        if (io_hits) (*io_hits)++;
        if (sl.was_prefetched) {
            if (io_cold_bytes) *io_cold_bytes += d.raw_total_bytes;
            sl.was_prefetched = false;
        }
    } else {
        if (io_misses) (*io_misses)++;
        if (sl.loaded_ord != ord_i) {
            dispatch_ord(ord, false);
        }
        const uint64_t t0 = pal::monotonic_ns();
        while (sl.pending_reqs > 0 && !io_error_) {
            drain_completions(true);
        }
        if (io_stall_ms) {
            *io_stall_ms += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
        }
        if (io_cold_bytes) {
            *io_cold_bytes += d.raw_total_bytes;
        }
        sl.was_prefetched = false;
    }

    if (pal::io_queue_consume_error(io_q_)) {
        io_error_ = true;
    }
    if (io_error_ || !sl.ready) return false;

    sl.leased = true;

    // Immediately kick off async DMA for the NEXT streamed Dense FFN layer into the opposite slot!
    if (ord + 1 < n_streamed_) {
        dispatch_ord(ord + 1, true);
    }

    if (out_gate) {
        *out_gate = d.comp[0].present
                        ? (sl.base + d.comp[0].slot_dst_off + d.comp[0].lead_pad)
                        : nullptr;
    }
    if (out_up) {
        *out_up = sl.base + d.comp[1].slot_dst_off + d.comp[1].lead_pad;
    }
    if (out_down) {
        *out_down = sl.base + d.comp[2].slot_dst_off + d.comp[2].lead_pad;
    }
    return true;
}

void DensePingPongStore::release_layer(uint32_t layer) noexcept {
    if (!active_ || layer >= n_layers_) return;
    const int32_t ord_i = layer_to_ord_[layer];
    if (ord_i < 0) return;
    slots_[static_cast<uint32_t>(ord_i) & 1u].leased = false;
}

uint64_t DensePingPongStore::trim_memory() noexcept {
    if (!active_ || !io_q_ || slot_stride_ == 0) return 0;
    pal::io_queue_WaitAll(io_q_);
    drain_completions(false);
    uint64_t freed = 0;
    for (int s = 0; s < 2; ++s) {
        if (!slots_[s].leased && slots_[s].pending_reqs == 0 && slots_[s].base) {
            freed += pal::vm_discard(slots_[s].base, slot_stride_);
            slots_[s].loaded_ord = -1;
            slots_[s].ready      = false;
        }
    }
    return freed;
}

} // namespace moksha
