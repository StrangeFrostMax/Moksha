#include "src/moe/dense_pingpong_store.h"
#include "src/gguf/bitplane_pack.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>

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

    // Prefix + Strided Interior + Final Alignment Anchor layout (v3.1 RAM-Spine, Spec §3.2.A.2):
    //   1. Early syntax/lexical prefix (~50% of k_pin, >= 1)
    //   2. Final LM_head alignment layer (dense_list[n_dense_layers - 1]) when k_pin >= 2
    //   3. Evenly spaced interior depth anchors across the remaining layers
    if (k_pin > 0) {
        const bool pin_final    = (k_pin >= 2 && p.n_dense_layers >= 2);
        const uint32_t rem_pins = pin_final ? (k_pin - 1u) : k_pin;
        const uint32_t n_prefix = (k_pin <= 2) ? rem_pins : ((rem_pins + 1u) / 2u);
        const uint32_t end_excl = pin_final ? (p.n_dense_layers - 1u) : p.n_dense_layers;

        for (uint32_t i = 0; i < n_prefix && i < end_excl; ++i) {
            p.is_pinned[dense_list[i]] = true;
            p.n_pinned++;
        }
        if (pin_final && !p.is_pinned[dense_list[p.n_dense_layers - 1u]]) {
            p.is_pinned[dense_list[p.n_dense_layers - 1u]] = true;
            p.n_pinned++;
        }
        const uint32_t n_anchors = (k_pin > p.n_pinned) ? (k_pin - p.n_pinned) : 0u;
        if (n_anchors > 0 && end_excl > n_prefix) {
            const uint32_t span = end_excl - n_prefix;
            for (uint32_t a = 0; a < n_anchors; ++a) {
                uint32_t idx = n_prefix + ((a + 1u) * span) / (n_anchors + 1u);
                while (idx < end_excl && p.is_pinned[dense_list[idx]]) ++idx;
                if (idx < end_excl && !p.is_pinned[dense_list[idx]]) {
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

uint32_t DensePingPongStore::slot_count_for_bytes(size_t bytes, size_t slot_stride) noexcept {
    if (slot_stride == 0) return default_slot_count();
    size_t n = bytes / slot_stride;
    if (n < 2) n = 2;
    if (n > kMaxSlots) n = kMaxSlots;
    return static_cast<uint32_t>(n);
}

bool DensePingPongStore::init(const GgufReader& gguf, const ModelHParams& hp,
                              const Plan& plan, uint32_t io_threads,
                              StaticArena& arena, const char* sidecar_path,
                              bool try_direct_io, float bitplane_tail_threshold,
                              uint32_t requested_depth) noexcept {
    shutdown();
    gguf_           = &gguf;
    n_layers_       = hp.n_layers;
    n_dense_layers_ = plan.n_dense_layers;
    n_pinned_       = plan.n_pinned;
    n_streamed_     = 0;
    bp_plane0_mode_ = (bitplane_tail_threshold >= 1.0f);

    for (uint32_t l = 0; l < kMaxLayers; ++l) {
        is_dense_[l]     = plan.is_dense_ffn[l];
        is_pinned_[l]    = plan.is_pinned[l];
        layer_to_ord_[l] = -1;
    }

    if (!plan.active || plan.n_streamed == 0 || plan.slot_stride_bytes == 0) {
        if (sidecar_path && sidecar_path[0]) {
            // Still validate explicit sidecar integrity when provided!
            pal::FileHandle vfh{};
            if (!pal::file_open(sidecar_path, false, false, &vfh)) return false;
            BitplaneFileHeader vhdr{};
            const bool ok = pal::file_pread_sync(&vfh, &vhdr, sizeof(vhdr), 0, false) &&
                            std::memcmp(vhdr.magic, "MOKSHABP", 8) == 0 && vhdr.version == kBpVersion &&
                            (vhdr.flags & kBpFlagDenseFfn) != 0 &&
                            vhdr.model_hash == gguf.model_hash() &&
                            vhdr.quant_hash == gguf.quant_hash() &&
                            vhdr.n_layers == n_layers_ && vhdr.n_experts == 1u &&
                            verify_sidecar_payload_sha256(vfh, vhdr, nullptr);
            pal::file_close(&vfh);
            if (!ok) return false;
        }
        active_ = false;
        return true;
    }

    descs_ = arena.alloc_array<LayerDmaDesc>(n_layers_);
    if (!descs_) return false;
    for (uint32_t l = 0; l < n_layers_; ++l) {
        descs_[l] = LayerDmaDesc{};
    }

    BitplaneEntryDesc* bp_descs = nullptr;
    size_t bp_desc_alloc        = 0;
    size_t max_bp_unpack_bytes  = 0;

    if (sidecar_path && sidecar_path[0]) {
        if (!pal::file_open(sidecar_path, false, try_direct_io, &bp_file_)) {
            return false;
        }
        BitplaneFileHeader hdr{};
        if (!pal::file_pread_sync(&bp_file_, &hdr, sizeof(hdr), 0, false) ||
            std::memcmp(hdr.magic, "MOKSHABP", 8) != 0 || hdr.version != kBpVersion ||
            (hdr.flags & kBpFlagDenseFfn) == 0 ||
            hdr.model_hash != gguf.model_hash() || hdr.quant_hash != gguf.quant_hash() ||
            hdr.n_layers != n_layers_ || hdr.n_experts != 1u || hdr.slot_bytes == 0 ||
            !verify_sidecar_payload_sha256(bp_file_, hdr, nullptr)) {
            pal::file_close(&bp_file_);
            return false;
        }
        bp_desc_alloc = align_up_4k(static_cast<size_t>(n_layers_) * sizeof(BitplaneEntryDesc));
        bp_descs      = static_cast<BitplaneEntryDesc*>(pal::vm_alloc(bp_desc_alloc));
        if (!bp_descs) {
            pal::file_close(&bp_file_);
            return false;
        }
        if (!pal::file_pread_sync(&bp_file_, bp_descs,
                                  static_cast<size_t>(n_layers_) * sizeof(BitplaneEntryDesc),
                                  sizeof(BitplaneFileHeader), false)) {
            pal::vm_free(bp_descs, bp_desc_alloc);
            pal::file_close(&bp_file_);
            return false;
        }
        // A descriptor's slot_bytes must fit the slot the DMA path allocates from
        // hdr.slot_bytes, and its record must lie inside the file. Without this,
        // a corrupt descriptor turns into an arbitrary-length read destination.
        for (uint32_t l = 0; l < n_layers_; ++l) {
            const BitplaneEntryDesc& de = bp_descs[l];
            if (de.slot_bytes == 0) continue;
            if (de.slot_bytes > hdr.slot_bytes || de.plane0_bytes > de.slot_bytes ||
                de.abs_offset > bp_file_.file_size ||
                de.slot_bytes > bp_file_.file_size - de.abs_offset) {
                pal::vm_free(bp_descs, bp_desc_alloc);
                pal::file_close(&bp_file_);
                return false;
            }
        }
        bp_active_ = true;
    }

    const uint64_t fsize = gguf.file().file_size;
    for (uint32_t l = 0; l < n_layers_; ++l) {
        if (!is_dense_[l] || is_pinned_[l]) continue;

        const GgufTensorInfo* arr[3] = {nullptr, nullptr, nullptr};
        if (!layer_has_dense_ffn(gguf, hp, l, &arr[0], &arr[1], &arr[2])) {
            if (bp_descs) pal::vm_free(bp_descs, bp_desc_alloc);
            if (bp_active_) { pal::file_close(&bp_file_); bp_active_ = false; }
            return false;
        }

        LayerDmaDesc& d = descs_[l];
        size_t dst_off  = 0;
        for (int c = 0; c < 3; ++c) {
            if (!arr[c] || arr[c]->byte_size == 0) continue;
            CompExtent& ce     = d.comp[c];
            d.comp_type[c]     = arr[c]->type;
            ce.present         = true;
            ce.raw_bytes       = static_cast<size_t>(arr[c]->byte_size);
            if (bp_active_) {
                ce.aligned_off  = 0;
                ce.lead_pad     = 0;
                ce.aligned_len  = ce.raw_bytes;
                ce.slot_dst_off = dst_off;
                dst_off        += ce.raw_bytes; // Contiguous packed layout inside slot!
            } else {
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
            }
            d.raw_total_bytes += ce.raw_bytes;
        }

        if (bp_active_) {
            const BitplaneEntryDesc& bd = bp_descs[l];
            const size_t exp_g = d.comp[0].present ? d.comp[0].raw_bytes : 0u;
            if (bd.gate_bytes != exp_g || bd.up_bytes != d.comp[1].raw_bytes ||
                bd.down_bytes != d.comp[2].raw_bytes || bd.slot_bytes == 0 ||
                (bd.abs_offset & (kPageAlign - 1)) != 0 ||
                bd.abs_offset + bd.slot_bytes > bp_file_.file_size) {
                pal::vm_free(bp_descs, bp_desc_alloc);
                pal::file_close(&bp_file_);
                bp_active_ = false;
                return false;
            }
            d.bp_offset       = bd.abs_offset;
            d.bp_plane0_bytes = bd.plane0_bytes;
            d.bp_slot_bytes   = bd.slot_bytes;
            d.bp_two_plane    = (bd.entry_flags & 1u) != 0;
            // Every sidecar-backed layer is read into sl.bp_raw, including raw-copy
            // (one-plane) entries. Sizing this only from two-plane entries left the
            // read buffer unallocated for raw-copy sidecars, so dispatch_ord bailed
            // on !sl.bp_raw and the FFN weights were never loaded at all -- silent
            // garbage output. The read length is bp_plane0_bytes for plane0-only
            // reads and bp_slot_bytes otherwise; max() keeps both safe.
            if (bd.slot_bytes > max_bp_unpack_bytes) max_bp_unpack_bytes = bd.slot_bytes;
        }

        const uint32_t ord       = n_streamed_++;
        layer_to_ord_[l]         = static_cast<int32_t>(ord);
        stream_schedule_[ord]    = l;
    }

    if (bp_descs) {
        pal::vm_free(bp_descs, bp_desc_alloc);
    }

    slot_stride_ = plan.slot_stride_bytes;
    if (bp_active_) {
        for (uint32_t i = 0; i < n_streamed_; ++i) {
            const LayerDmaDesc& d = descs_[stream_schedule_[i]];
            if (!d.bp_two_plane && d.bp_slot_bytes > slot_stride_) {
                slot_stride_ = d.bp_slot_bytes;
            }
        }
    }

    // An explicit environment variable is a test/debug override and always wins; otherwise take
    // the planner's depth, falling back to the fixed default only when the planner offered
    // nothing (e.g. the full-RAM path never computes one).
    {
        const char* env_depth = std::getenv("MOKSHA_PREFETCH_SLOTS");
        if (env_depth && env_depth[0]) {
            n_slots_ = slot_count_from_env();
        } else if (requested_depth >= 2u) {
            n_slots_ = (requested_depth > kMaxSlots) ? kMaxSlots : requested_depth;
        } else {
            n_slots_ = slot_count_from_env();
        }
    }
    uint8_t* raw_pool = static_cast<uint8_t*>(arena.alloc(n_slots_ * slot_stride_, kPageAlign));
    if (!raw_pool) {
        if (bp_active_) { pal::file_close(&bp_file_); bp_active_ = false; }
        return false;
    }

    uint8_t* bp_raw_pool = nullptr;
    if (bp_active_ && max_bp_unpack_bytes > 0) {
        bp_raw_stride_ = align_up_4k(max_bp_unpack_bytes);
        bp_raw_pool    = static_cast<uint8_t*>(arena.alloc(n_slots_ * bp_raw_stride_, kPageAlign));
        if (!bp_raw_pool) {
            pal::file_close(&bp_file_);
            bp_active_ = false;
            return false;
        }
    }

    for (uint32_t s = 0; s < kMaxSlots; ++s) {
        slots_[s]            = PingPongSlot{};
        slots_[s].base       = raw_pool + static_cast<size_t>(s) * slot_stride_;
        slots_[s].bp_raw     = bp_raw_pool ? (bp_raw_pool + static_cast<size_t>(s) * bp_raw_stride_) : nullptr;
        slots_[s].loaded_ord = -1;
    }

    const uint32_t eff_io = (io_threads > 0) ? io_threads : 2u;
    const uint32_t qdepth = (n_slots_ * 4u > 16u) ? n_slots_ * 4u : 16u;
    io_q_ = pal::io_queue_create(bp_active_ ? &bp_file_ : &gguf.file(), qdepth, eff_io);
    if (!io_q_) {
        if (bp_active_) { pal::file_close(&bp_file_); bp_active_ = false; }
        return false;
    }

    active_ = true;
    // Kick off initial cold prefetch of stream_schedule_[0] immediately!
    prefetch_first_streamed_layer();
    return true;
}

uint32_t DensePingPongStore::slot_count_from_env() noexcept {
    const char* v = std::getenv("MOKSHA_PREFETCH_SLOTS");
    uint32_t n = default_slot_count();
    if (v && v[0]) {
        const long parsed = std::strtol(v, nullptr, 10);
        if (parsed >= 2) n = static_cast<uint32_t>(parsed);
    }
    if (n < 2) n = 2;
    if (n > kMaxSlots) n = kMaxSlots;
    return n;
}


void DensePingPongStore::shutdown() noexcept {
    if (io_q_) {
        while (pal::io_queue_in_flight(io_q_) > 0) {
            drain_completions(true);
        }
        pal::io_queue_destroy(io_q_);
        io_q_ = nullptr;
    }
    if (bp_active_) {
        pal::file_close(&bp_file_);
        bp_active_ = false;
    }
    active_         = false;
    bp_plane0_mode_ = false;
    gguf_           = nullptr;
    slot_stride_    = 0;
    bp_raw_stride_  = 0;
    plane0_reads_   = 0;
    for (uint32_t s = 0; s < kMaxSlots; ++s) {
        slots_[s] = PingPongSlot{};
    }
    n_slots_ = default_slot_count();
}

void DensePingPongStore::unpack_slot_if_needed(uint32_t s) noexcept {
    PingPongSlot& sl = slots_[s];
    if (!sl.needs_unpack) return;
    sl.needs_unpack = false;
    if (!sl.bp_raw || sl.loaded_ord < 0 || static_cast<uint32_t>(sl.loaded_ord) >= n_streamed_) return;

    const uint32_t      layer  = stream_schedule_[sl.loaded_ord];
    const LayerDmaDesc& d      = descs_[layer];
    const uint8_t*      p0_cur = sl.bp_raw;
    const uint8_t*      p1_cur = sl.is_plane0_only ? nullptr : (sl.bp_raw + d.bp_plane0_bytes);

    for (int c = 0; c < 3; ++c) {
        if (!d.comp[c].present || d.comp[c].raw_bytes == 0) continue;
        const size_t   raw_b = d.comp[c].raw_bytes;
        const GgmlType ct    = d.comp_type[c];
        uint8_t*       dst   = sl.base + d.comp[c].slot_dst_off;

        if (d.bp_two_plane && ct == GgmlType::Q4_0 && (raw_b % sizeof(block_q4_0)) == 0) {
            const size_t nb = raw_b / sizeof(block_q4_0);
            reconstruct_q4_0_from_bitplanes(p0_cur, p1_cur, reinterpret_cast<block_q4_0*>(dst), nb);
            p0_cur += nb * 10;
            if (p1_cur) p1_cur += nb * 8;
        } else if (d.bp_two_plane && ct == GgmlType::Q4_K && (raw_b % sizeof(block_q4_K)) == 0) {
            const size_t nb = raw_b / sizeof(block_q4_K);
            reconstruct_q4_K_from_bitplanes(p0_cur, p1_cur, reinterpret_cast<block_q4_K*>(dst), nb);
            p0_cur += nb * 80;
            if (p1_cur) p1_cur += nb * 64;
        } else {
            std::memcpy(dst, p0_cur, raw_b);
            p0_cur += raw_b;
        }
    }
}

void DensePingPongStore::drain_completions(bool wait_at_least_one) noexcept {
    if (!io_q_) return;
    uint64_t tags[16];
    const uint32_t got = pal::io_queue_reap(io_q_, wait_at_least_one ? 1u : 0u, tags, 16);
    if (pal::io_queue_consume_error(io_q_)) {
        io_error_ = true;
    }
    for (uint32_t i = 0; i < got; ++i) {
        // Tag layout is (epoch << 8) | slot. Decoding the slot with `& 1` only worked
        // for a 2-slot ring; with a deeper ring the completion was credited to the wrong
        // slot, whose pending_reqs never reached zero and acquire_layer() spun forever.
        const uint32_t s     = static_cast<uint32_t>(tags[i] & 0xFFULL);
        const uint32_t epoch = static_cast<uint32_t>(tags[i] >> 8);
        if (s >= n_slots_) continue;
        if (slots_[s].epoch == epoch && slots_[s].pending_reqs > 0) {
            slots_[s].pending_reqs--;
            if (slots_[s].pending_reqs == 0) {
                if (slots_[s].loaded_ord >= 0 &&
                    static_cast<uint32_t>(slots_[s].loaded_ord) < n_streamed_) {
                    const uint32_t      layer = stream_schedule_[slots_[s].loaded_ord];
                    const LayerDmaDesc& d     = descs_[layer];
                    if (bp_active_) {
                        if (!bp_file_.direct_io_active) {
                            const size_t rlen = slots_[s].is_plane0_only ? d.bp_plane0_bytes : d.bp_slot_bytes;
                            if (rlen > 0) pal::file_drop_cache(&bp_file_, d.bp_offset, rlen);
                        }
                    } else if (gguf_ && !gguf_->file().direct_io_active) {
                        for (int c = 0; c < 3; ++c) {
                            if (d.comp[c].present && d.comp[c].aligned_len > 0) {
                                pal::file_drop_cache(&gguf_->file(), d.comp[c].aligned_off, d.comp[c].aligned_len);
                            }
                        }
                    }
                }
                slots_[s].ready = true;
            }
        }
    }
    if (wait_at_least_one && got == 0 && pal::io_queue_in_flight(io_q_) == 0) {
        // Defensive guard: never allow pending_reqs > 0 to spin if the OS queue is already empty
        for (int s = 0; s < 2; ++s) {
            if (slots_[s].pending_reqs > 0) {
                slots_[s].pending_reqs = 0;
                slots_[s].loaded_ord   = -1;
                slots_[s].ready        = false;
                io_error_              = true;
            }
        }
    }
}

void DensePingPongStore::dispatch_ord(uint32_t ord, bool is_prefetch) noexcept {
    if (!active_ || ord >= n_streamed_ || !io_q_) return;
    drain_completions(false);

    const uint32_t s = ord % n_slots_;
    PingPongSlot& sl = slots_[s];

    if (sl.loaded_ord == static_cast<int32_t>(ord) && (sl.ready || sl.pending_reqs > 0)) {
        return; // Already resident or in-flight in its Ping-Pong slot!
    }
    if (sl.leased) {
        return; // Never overwrite an actively leased slot during speculative prefetch!
    }

    // Drain any prior in-flight DMA into this slot before reusing its buffer
    while (sl.pending_reqs > 0 && !io_error_) {
        drain_completions(true);
    }
    if (sl.pending_reqs > 0) {
        sl.pending_reqs = 0;
        sl.loaded_ord   = -1;
        sl.ready        = false;
    }

    const uint32_t      layer = stream_schedule_[ord];
    const LayerDmaDesc& d     = descs_[layer];
    const uint32_t      ep    = ++epoch_counter_;

    pal::IoReadReq reqs[3];
    uint32_t       n_req   = 0;
    bool           p0_only = false;
    if (bp_active_) {
        p0_only = bp_plane0_mode_ && d.bp_two_plane;
        const size_t rlen = p0_only ? d.bp_plane0_bytes : d.bp_slot_bytes;
        if (rlen == 0 || !sl.bp_raw) return;
        reqs[0].dst      = sl.bp_raw;
        reqs[0].offset   = d.bp_offset;
        reqs[0].len      = rlen;
        reqs[0].user_tag = (static_cast<uint64_t>(ep) << 8) | static_cast<uint64_t>(s);
        n_req = 1;
    } else {
        for (int c = 0; c < 3; ++c) {
            if (!d.comp[c].present) continue;
            reqs[n_req].dst      = sl.base + d.comp[c].slot_dst_off;
            reqs[n_req].offset   = d.comp[c].aligned_off;
            reqs[n_req].len      = d.comp[c].aligned_len;
            reqs[n_req].user_tag = (static_cast<uint64_t>(ep) << 8) | static_cast<uint64_t>(s);
            n_req++;
        }
    }
    if (n_req == 0) return;

    sl.loaded_ord     = static_cast<int32_t>(ord);
    sl.pending_reqs   = n_req;
    sl.ready          = false;
    sl.was_prefetched = is_prefetch;
    if (is_prefetch) ++prefetch_issued_;
    sl.needs_unpack   = bp_active_;
    sl.is_plane0_only = p0_only;
    sl.epoch          = ep;

    if (!pal::io_queue_submit(io_q_, reqs, n_req)) {
        io_error_       = true;
        sl.pending_reqs = 0;
        sl.loaded_ord   = -1;
        sl.needs_unpack = false;
    } else if (p0_only) {
        plane0_reads_++;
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
    const uint32_t      s   = ord % n_slots_;
    PingPongSlot&       sl  = slots_[s];
    const LayerDmaDesc& d   = descs_[layer];

    drain_completions(false);

    auto cold_bytes_for_slot = [&]() noexcept -> size_t {
        if (bp_active_) {
            return sl.is_plane0_only ? d.bp_plane0_bytes : d.bp_slot_bytes;
        }
        return d.raw_total_bytes;
    };

    if (sl.loaded_ord == ord_i && sl.ready) {
        if (io_hits) (*io_hits)++;
        if (sl.was_prefetched) {
            if (io_cold_bytes) *io_cold_bytes += cold_bytes_for_slot();
            sl.was_prefetched = false;
            ++prefetch_used_;   // the read-ahead paid: a demand read found it resident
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
            *io_cold_bytes += cold_bytes_for_slot();
        }
        sl.was_prefetched = false;
    }

    if (pal::io_queue_consume_error(io_q_)) {
        io_error_ = true;
    }
    if (io_error_ || !sl.ready) return false;

    sl.leased = true;
    if (bp_active_) {
        unpack_slot_if_needed(s);
    }

    // Keep the whole ring in flight: issue DMA for every layer that has a free slot ahead
    // of us, up to n_slots_-1 layers of lookahead. With n_slots_ == 2 this is exactly the
    // old behaviour (one layer ahead); deeper rings widen the I/O window so the queue is
    // never empty while we compute.
    for (uint32_t ahead = 1; ahead < n_slots_; ++ahead) {
        if (ord + ahead >= n_streamed_) break;
        dispatch_ord(ord + ahead, true);
    }

    const size_t pad0 = bp_active_ ? 0u : d.comp[0].lead_pad;
    const size_t pad1 = bp_active_ ? 0u : d.comp[1].lead_pad;
    const size_t pad2 = bp_active_ ? 0u : d.comp[2].lead_pad;

    if (out_gate) {
        *out_gate = d.comp[0].present
                        ? (sl.base + d.comp[0].slot_dst_off + pad0)
                        : nullptr;
    }
    if (out_up) {
        *out_up = sl.base + d.comp[1].slot_dst_off + pad1;
    }
    if (out_down) {
        *out_down = sl.base + d.comp[2].slot_dst_off + pad2;
    }
    return true;
}

void DensePingPongStore::release_layer(uint32_t layer) noexcept {
    if (!active_ || layer >= n_layers_) return;
    const int32_t ord_i = layer_to_ord_[layer];
    if (ord_i < 0) return;
    slots_[static_cast<uint32_t>(ord_i) % n_slots_].leased = false;
}

uint64_t DensePingPongStore::trim_memory() noexcept {
    if (!active_ || !io_q_ || slot_stride_ == 0) return 0;
    while (pal::io_queue_in_flight(io_q_) > 0) {
        drain_completions(true);
    }
    drain_completions(false);
    uint64_t freed = 0;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (!slots_[s].leased && slots_[s].pending_reqs == 0 && slots_[s].base) {
            freed += pal::vm_discard(slots_[s].base, slot_stride_);
            slots_[s].loaded_ord = -1;
            slots_[s].ready      = false;
        }
    }
    return freed;
}

} // namespace moksha
