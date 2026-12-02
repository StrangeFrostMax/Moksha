#include "src/moe/physical_store.h"
#include <cstring>

namespace moksha {

bool PhysicalStore::init(const GgufReader& gguf, const ModelHParams& hp, const ExpertIndex& index,
                         moksha_io_regime_t regime, float slot_fraction, uint32_t io_threads,
                         StaticArena& arena, float bitplane_tail_threshold) noexcept {
    shutdown();
    if (!hp.is_moe()) return true;

    gguf_            = &gguf;
    index_           = &index;
    n_layers_        = index.n_layers();
    n_experts_       = hp.n_experts;
    bp_tail_thresh_  = bitplane_tail_threshold;
    plane0_reads_    = 0;
    plane1_upgrades_ = 0;
    slot_bytes_     = index.slot_bytes();
    if (index.has_sidecar() && index.sidecar_slot_bytes() > slot_bytes_) {
        slot_bytes_ = index.sidecar_slot_bytes();
    }
    min_keep_slots_ = hp.n_experts_used * 2 + 4;

    uint32_t total_moe_experts = 0;
    for (uint32_t l = 0; l < n_layers_; ++l) {
        if (index.entry(l, 0).slices[1].byte_len > 0) total_moe_experts += n_experts_;
    }

    // Regime A (Zero-Copy Mapped) is used ONLY when mapped_base != nullptr AND no .moksha.bp sidecar is requested
    if (!index.has_sidecar()) {
        if (regime == MOKSHA_IO_RESIDENT && gguf.file().mapped_base != nullptr) {
            zero_copy_ = true;
            return true;
        }
        if (regime == MOKSHA_IO_AUTO && slot_fraction >= 0.999f && gguf.file().mapped_base != nullptr) {
            zero_copy_ = true;
            return true;
        }
    }

    zero_copy_ = false;
    if (slot_fraction <= 0.0f) {
        slot_fraction = (regime == MOKSHA_IO_RESIDENT) ? 1.0f : 0.5f;
    }
    if (slot_fraction > 1.0f) slot_fraction = 1.0f;

    uint32_t target_slots = static_cast<uint32_t>(static_cast<float>(total_moe_experts) * slot_fraction + 0.5f);
    if (target_slots < min_keep_slots_) target_slots = min_keep_slots_;
    if (target_slots > total_moe_experts) target_slots = total_moe_experts;
    if (target_slots > 32768u) target_slots = 32768u;

    n_slots_        = target_slots;
    n_active_slots_ = n_slots_;
    uint32_t stage_slots = n_slots_ / 5;
    if (stage_slots < hp.n_experts_used) stage_slots = hp.n_experts_used;
    if (stage_slots > n_slots_ / 3) stage_slots = n_slots_ / 4;
    n_hot_slots_  = n_slots_ - stage_slots;
    stage_cursor_ = n_hot_slots_;

    const size_t tbl_count = static_cast<size_t>(n_layers_) * n_experts_;
    slot_table_ = arena.alloc_array<uint16_t>(tbl_count);
    slots_      = arena.alloc_array<SlotMeta>(n_slots_);
    slot_arena_ = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(n_slots_) * slot_bytes_, kSectorSize));
    if (index.has_sidecar()) {
        bp_scratch_ = static_cast<uint8_t*>(arena.alloc(slot_bytes_, kSectorSize));
        if (!bp_scratch_) return false;
    }
    if (!slot_table_ || !slots_ || !slot_arena_) return false;

    std::memset(slot_table_, 0xFF, tbl_count * sizeof(uint16_t));
    for (uint32_t s = 0; s < n_slots_; ++s) {
        slots_[s].layer         = 0xFFFFu;
        slots_[s].expert_id     = 0xFFFFu;
        slots_[s].freq_count    = 0;
        slots_[s].lease_count   = 0;
        slots_[s].pending_reads = 0;
        slots_[s].flags         = (s >= n_hot_slots_) ? 2u : 0u;
        slots_[s].state         = SlotState::FREE;
        slots_[s].last_touch    = 0;
    }

    const pal::FileHandle* io_fh = index.has_sidecar() ? &index.sidecar_file() : &gguf.file();
    io_q_ = pal::io_queue_create(io_fh, 32, io_threads ? io_threads : 2);
    if (!io_q_) return false;

    // Warm Layer-0 (first MoE layer) up to bounded pin cap (max 25% of hot slots)
    const uint32_t first_moe = hp.n_dense_lead_layers;
    const uint32_t max_pins  = n_hot_slots_ / 4;
    uint32_t pinned = 0;
    if (first_moe < n_layers_ && pinned < max_pins) {
        for (uint32_t e = 0; e < n_experts_ && pinned < max_pins; ++e) {
            const uint16_t s = pinned++;
            uint8_t* dst = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
            const ExpertEntry& ent = index.entry(first_moe, e);
            slots_[s].layer      = static_cast<uint16_t>(first_moe);
            slots_[s].expert_id  = static_cast<uint16_t>(e);
            slots_[s].freq_count = 8;
            slots_[s].flags      = 1u;

            if (index.has_sidecar()) {
                (void)pal::file_pread_sync(&index.sidecar_file(), dst,
                                           ent.bp_slot_bytes, ent.bp_offset, false);
                slots_[s].flags |= 4u;
                unpack_sidecar_slot_if_needed(s);
            } else {
                for (int r = 0; r < 3; ++r) {
                    if (ent.slices[r].byte_len > 0) {
                        (void)pal::file_pread_sync(&gguf.file(), dst + index.region_offset(r),
                                                   ent.slices[r].byte_len, ent.slices[r].file_offset, false);
                    }
                }
            }
            slots_[s].state      = SlotState::READY;
            slots_[s].last_touch = ++access_tick_;
            slot_table_[static_cast<size_t>(first_moe) * n_experts_ + e] = s;
        }
    }

    return true;
}

void PhysicalStore::shutdown() noexcept {
    if (io_q_) {
        pal::io_queue_destroy(io_q_);
        io_q_ = nullptr;
    }
}

void PhysicalStore::unpack_sidecar_slot_if_needed(uint16_t s) noexcept {
    if (!index_ || !index_->has_sidecar() || (slots_[s].flags & (4u | 8u)) == 0) return;
    const bool p0_only = (slots_[s].flags & 8u) != 0;
    slots_[s].flags &= ~(4u | 8u);

    uint8_t* slot = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
    const ExpertEntry& ent = index_->entry(slots_[s].layer, slots_[s].expert_id);

    // Copy raw read record into bp_scratch_ first so we can write directly into canonical region offsets!
    const size_t read_bytes = p0_only ? ent.bp_plane0_bytes : ent.bp_slot_bytes;
    std::memcpy(bp_scratch_, slot, read_bytes);

    const uint8_t* p0_cur = bp_scratch_;
    const uint8_t* p1_cur = (!p0_only && ent.bp_two_plane) ? (bp_scratch_ + ent.bp_plane0_bytes) : nullptr;

    for (int r = 0; r < 3; ++r) {
        const size_t raw_b = ent.slices[r].byte_len;
        if (raw_b == 0) continue;
        uint8_t* dst_r     = slot + index_->region_offset(r);
        const GgmlType st  = ent.slices[r].type;

        if (ent.bp_two_plane && st == GgmlType::Q4_0 && (raw_b % sizeof(block_q4_0)) == 0) {
            const size_t nb = raw_b / sizeof(block_q4_0);
            reconstruct_q4_0_from_bitplanes(p0_cur, p1_cur, reinterpret_cast<block_q4_0*>(dst_r), nb);
            p0_cur += nb * 10;
            if (p1_cur) p1_cur += nb * 8;
        } else if (ent.bp_two_plane && st == GgmlType::Q4_K && (raw_b % sizeof(block_q4_K)) == 0) {
            const size_t nb = raw_b / sizeof(block_q4_K);
            reconstruct_q4_K_from_bitplanes(p0_cur, p1_cur, reinterpret_cast<block_q4_K*>(dst_r), nb);
            p0_cur += nb * 80;
            if (p1_cur) p1_cur += nb * 64;
        } else {
            std::memcpy(dst_r, p0_cur, raw_b);
            p0_cur += raw_b;
        }
    }

    if (p0_only && ent.bp_two_plane) {
        slots_[s].flags |= 16u;
    } else {
        slots_[s].flags &= ~16u;
    }
}

void PhysicalStore::upgrade_slot_plane1_sync(uint16_t s, uint64_t* io_cold_bytes,
                                             double* io_stall_ms) noexcept {
    if (!index_ || !index_->has_sidecar() || (slots_[s].flags & 16u) == 0) {
        return;
    }

    const ExpertEntry& ent = index_->entry(slots_[s].layer, slots_[s].expert_id);
    if (!ent.bp_two_plane || ent.bp_slot_bytes <= ent.bp_plane0_bytes) {
        slots_[s].flags &= ~16u;
        return;
    }
    const size_t p0_bytes = ent.bp_plane0_bytes;
    const size_t p1_bytes = ent.bp_slot_bytes - p0_bytes;

    const uint64_t t0 = pal::monotonic_ns();
    if (!pal::file_pread_sync(&index_->sidecar_file(), bp_scratch_, p1_bytes,
                              ent.bp_offset + p0_bytes, false)) {
        io_error_ = true;
        return;
    }
    const uint64_t t1 = pal::monotonic_ns();
    if (io_stall_ms) (*io_stall_ms) += static_cast<double>(t1 - t0) * 1e-6;
    if (io_cold_bytes) (*io_cold_bytes) += p1_bytes;

    uint8_t* slot         = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
    const uint8_t* p1_cur = bp_scratch_;
    for (int r = 0; r < 3; ++r) {
        const size_t raw_b = ent.slices[r].byte_len;
        if (raw_b == 0) continue;
        uint8_t* dst_r    = slot + index_->region_offset(r);
        const GgmlType st = ent.slices[r].type;

        if (st == GgmlType::Q4_0 && (raw_b % sizeof(block_q4_0)) == 0) {
            const size_t nb = raw_b / sizeof(block_q4_0);
            upgrade_q4_0_with_plane1(p1_cur, reinterpret_cast<block_q4_0*>(dst_r), nb);
            p1_cur += nb * 8;
        } else if (st == GgmlType::Q4_K && (raw_b % sizeof(block_q4_K)) == 0) {
            const size_t nb = raw_b / sizeof(block_q4_K);
            upgrade_q4_K_with_plane1(p1_cur, reinterpret_cast<block_q4_K*>(dst_r), nb);
            p1_cur += nb * 64;
        }
    }

    slots_[s].flags &= ~16u;
    plane1_upgrades_++;
}

void PhysicalStore::evict_slot(uint16_t s) noexcept {
    SlotMeta& m = slots_[s];
    if (m.layer < n_layers_ && m.expert_id < n_experts_) {
        const size_t idx = static_cast<size_t>(m.layer) * n_experts_ + m.expert_id;
        if (slot_table_[idx] == s) {
            slot_table_[idx] = kInvalidSlot;
        }
    }
    m.layer      = 0xFFFFu;
    m.expert_id  = 0xFFFFu;
    m.freq_count = 0;
    m.flags &= ~(1u | 4u | 8u | 16u);
    if (m.state != SlotState::DISCARDED) {
        m.state = SlotState::FREE;
    }
}

void PhysicalStore::drain_completed_io(bool wait_at_least_one) noexcept {
    if (!io_q_) return;
    uint64_t tags[64];
    const uint32_t min_c = wait_at_least_one ? 1u : 0u;
    const uint32_t got   = pal::io_queue_reap(io_q_, min_c, tags, 64);
    if (pal::io_queue_consume_error(io_q_)) {
        io_error_ = true;
    }
    for (uint32_t i = 0; i < got; ++i) {
        const uint16_t s = static_cast<uint16_t>(tags[i] & 0xFFFFu);
        if (s < n_slots_ && slots_[s].pending_reads > 0) {
            if (--slots_[s].pending_reads == 0) {
                unpack_sidecar_slot_if_needed(s);
                slots_[s].state = SlotState::READY;
            }
        }
    }
}

uint16_t PhysicalStore::alloc_victim_slot(bool for_stage_prefetch) noexcept {
    if (for_stage_prefetch && n_slots_ > n_hot_slots_) {
        for (uint32_t tries = 0; tries < (n_slots_ - n_hot_slots_); ++tries) {
            if (stage_cursor_ < n_hot_slots_ || stage_cursor_ >= n_slots_) {
                stage_cursor_ = n_hot_slots_;
            }
            const uint16_t cand = static_cast<uint16_t>(stage_cursor_++);
            if (slots_[cand].state != SlotState::DISCARDED &&
                slots_[cand].state != SlotState::INFLIGHT &&
                slots_[cand].lease_count == 0) {
                evict_slot(cand);
                return cand;
            }
        }
        return kInvalidSlot;
    }

    for (uint16_t s = 0; s < n_hot_slots_; ++s) {
        if (slots_[s].state == SlotState::FREE && slots_[s].lease_count == 0) {
            return s;
        }
    }

    uint16_t best_s    = kInvalidSlot;
    uint64_t best_cost = 0xFFFFFFFFFFFFFFFFULL;
    for (uint16_t s = 0; s < n_hot_slots_; ++s) {
        const SlotMeta& m = slots_[s];
        if (m.state != SlotState::READY || m.lease_count > 0 || (m.flags & 1u)) continue;
        const uint64_t score = (static_cast<uint64_t>(m.freq_count) << 44) | (m.last_touch & 0xFFFFFFFFFFFULL);
        if (score < best_cost) {
            best_cost = score;
            best_s    = s;
        }
    }
    if (best_s != kInvalidSlot) {
        evict_slot(best_s);
        return best_s;
    }

    for (uint16_t s = 0; s < n_slots_; ++s) {
        const SlotMeta& m = slots_[s];
        if (m.state != SlotState::DISCARDED && m.state != SlotState::INFLIGHT && m.lease_count == 0) {
            evict_slot(s);
            return s;
        }
    }
    return kInvalidSlot;
}

void PhysicalStore::prefetch_experts_async(uint32_t layer, const uint32_t* expert_ids,
                                           uint32_t count) noexcept {
    if (count == 0 || layer >= n_layers_) return;

    if (zero_copy_) {
        const auto* base = static_cast<const uint8_t*>(gguf_->file().mapped_base);
        if (!base) return;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t e = expert_ids[i];
            if (e >= n_experts_) continue;
            const ExpertEntry& ent = index_->entry(layer, e);
            for (int r = 0; r < 3; ++r) {
                if (ent.slices[r].byte_len > 0) {
                    pal::vm_prefetch_willneed(base + ent.slices[r].file_offset, ent.slices[r].byte_len);
                }
            }
        }
        return;
    }

    drain_completed_io(false);

    pal::IoReadReq reqs[96];
    uint32_t n_reqs = 0;

    for (uint32_t i = 0; i < count && n_reqs + 3 <= 96; ++i) {
        const uint32_t e = expert_ids[i];
        if (e >= n_experts_) continue;
        const size_t tidx = static_cast<size_t>(layer) * n_experts_ + e;
        if (slot_table_[tidx] != kInvalidSlot) continue;

        const uint16_t s = alloc_victim_slot(true);
        if (s == kInvalidSlot) break;

        uint8_t* dst = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
        const ExpertEntry& ent = index_->entry(layer, e);

        slots_[s].layer       = static_cast<uint16_t>(layer);
        slots_[s].expert_id   = static_cast<uint16_t>(e);
        slots_[s].freq_count  = 1;
        slots_[s].lease_count = 0;
        slots_[s].state       = SlotState::INFLIGHT;
        slots_[s].last_touch  = ++access_tick_;
        slot_table_[tidx]     = s;

        if (index_->has_sidecar()) {
            slots_[s].pending_reads = 1;
            slots_[s].flags |= 4u;
            reqs[n_reqs++] = {dst, ent.bp_offset, ent.bp_slot_bytes, static_cast<uint64_t>(s)};
        } else {
            uint8_t n_slices = 0;
            for (int r = 0; r < 3; ++r) {
                if (ent.slices[r].byte_len == 0) continue;
                n_slices++;
                reqs[n_reqs++] = {
                    dst + index_->region_offset(r),
                    ent.slices[r].file_offset,
                    ent.slices[r].byte_len,
                    static_cast<uint64_t>(s)
                };
            }
            slots_[s].pending_reads = n_slices;
        }
    }

    if (n_reqs > 0) {
        if (!pal::io_queue_submit(io_q_, reqs, n_reqs)) {
            io_error_ = true;
            for (uint32_t r = 0; r < n_reqs; ++r) {
                const uint16_t s = static_cast<uint16_t>(reqs[r].user_tag & 0xFFFFu);
                if (s < n_slots_ && slots_[s].pending_reads > 0) {
                    if (--slots_[s].pending_reads == 0) {
                        evict_slot(s);
                    }
                }
            }
        }
    }
}

void PhysicalStore::acquire_layer_experts(uint32_t layer, const uint32_t* expert_ids, uint32_t count,
                                          bool policy_votes, ExpertPtrs* out_ptrs,
                                          uint64_t* io_hits, uint64_t* io_misses,
                                          uint64_t* io_cold_bytes, double* io_stall_ms,
                                          const float* expert_weights) noexcept {
    if (count == 0 || layer >= n_layers_) return;
    if (count > 64) {
        for (uint32_t off = 0; off < count; off += 64) {
            const uint32_t sub = (count - off > 64) ? 64u : (count - off);
            acquire_layer_experts(layer, expert_ids + off, sub, policy_votes, out_ptrs + off,
                                  io_hits, io_misses, io_cold_bytes, io_stall_ms,
                                  expert_weights ? (expert_weights + off) : nullptr);
        }
        return;
    }

    if (zero_copy_) {
        const auto* base = static_cast<const uint8_t*>(gguf_->file().mapped_base);
        for (uint32_t i = 0; i < count; ++i) {
            const ExpertEntry& ent        = index_->entry(layer, expert_ids[i]);
            out_ptrs[i].gate              = ent.slices[0].byte_len ? (base + ent.slices[0].file_offset) : nullptr;
            out_ptrs[i].up                = base + ent.slices[1].file_offset;
            out_ptrs[i].down              = base + ent.slices[2].file_offset;
            out_ptrs[i].gate_type         = ent.slices[0].type;
            out_ptrs[i].up_type           = ent.slices[1].type;
            out_ptrs[i].down_type         = ent.slices[2].type;
            out_ptrs[i].is_cold_transient = false;
            if (io_hits) (*io_hits)++;
        }
        return;
    }

    if ((access_tick_ & 0xFFFu) == 0) {
        for (uint32_t s = 0; s < n_slots_; ++s) {
            slots_[s].freq_count >>= 1;
        }
    }

    drain_completed_io(false);

    pal::IoReadReq miss_reqs[96];
    uint32_t n_miss_reqs = 0;
    bool     need_wait   = false;

    uint16_t assigned_slots[64];
    bool     was_cold[64] = {};
    MOKSHA_ASSERT(count <= 64, "count exceeds 64 in acquire_layer_experts");

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t e    = expert_ids[i];
        const size_t   tidx = static_cast<size_t>(layer) * n_experts_ + e;
        uint16_t s          = slot_table_[tidx];

        if (s != kInvalidSlot) {
            slots_[s].lease_count++;
            slots_[s].last_touch = ++access_tick_;
            if (policy_votes && slots_[s].freq_count < 60000) {
                slots_[s].freq_count++;
            }
            if (slots_[s].state == SlotState::INFLIGHT) {
                need_wait = true;
            }
            assigned_slots[i] = s;
            if (io_hits) (*io_hits)++;
            continue;
        }

        if (io_misses) (*io_misses)++;
        was_cold[i] = true;
        s = alloc_victim_slot(!policy_votes);
        if (s == kInvalidSlot) {
            pal::io_queue_WaitAll(io_q_);
            drain_completed_io(false);
            for (uint32_t k = 0; k < n_slots_; ++k) {
                if (slots_[k].state == SlotState::INFLIGHT) {
                    slots_[k].pending_reads = 0;
                    unpack_sidecar_slot_if_needed(static_cast<uint16_t>(k));
                    slots_[k].state = SlotState::READY;
                }
            }
            s = alloc_victim_slot(false);
        }
        MOKSHA_ASSERT(s != kInvalidSlot, "PhysicalStore exhausted all slots during acquire!");

        uint8_t* dst = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
        const ExpertEntry& ent = index_->entry(layer, e);

        slots_[s].layer       = static_cast<uint16_t>(layer);
        slots_[s].expert_id   = static_cast<uint16_t>(e);
        slots_[s].freq_count  = policy_votes ? 2 : 1;
        slots_[s].lease_count = 1;
        slots_[s].state       = SlotState::INFLIGHT;
        slots_[s].last_touch  = ++access_tick_;
        slot_table_[tidx]     = s;
        assigned_slots[i]     = s;
        need_wait             = true;

        if (index_->has_sidecar()) {
            const bool allow_p0_only =
                ent.bp_two_plane && (bp_tail_thresh_ > 0.0f) &&
                expert_weights != nullptr && (expert_weights[i] < bp_tail_thresh_);
            const size_t sb = allow_p0_only ? ent.bp_plane0_bytes : ent.bp_slot_bytes;
            if (allow_p0_only) plane0_reads_++;
            if (io_cold_bytes) (*io_cold_bytes) += sb;
            slots_[s].pending_reads = 1;
            slots_[s].flags |= allow_p0_only ? 8u : 4u;
            if (n_miss_reqs < 96) {
                miss_reqs[n_miss_reqs++] = {dst, ent.bp_offset, sb, static_cast<uint64_t>(s)};
            } else {
                (void)pal::file_pread_sync(&index_->sidecar_file(), dst, sb, ent.bp_offset, false);
                slots_[s].pending_reads = 0;
                unpack_sidecar_slot_if_needed(s);
                slots_[s].state = SlotState::READY;
            }
        } else {
            uint8_t n_slices = 0;
            for (int r = 0; r < 3; ++r) {
                if (ent.slices[r].byte_len > 0) n_slices++;
            }
            slots_[s].pending_reads = n_slices;
            for (int r = 0; r < 3; ++r) {
                if (ent.slices[r].byte_len == 0) continue;
                if (io_cold_bytes) (*io_cold_bytes) += ent.slices[r].byte_len;
                if (n_miss_reqs < 96) {
                    miss_reqs[n_miss_reqs++] = {
                        dst + index_->region_offset(r),
                        ent.slices[r].file_offset,
                        ent.slices[r].byte_len,
                        static_cast<uint64_t>(s)
                    };
                } else {
                    if (!pal::file_pread_sync(&gguf_->file(), dst + index_->region_offset(r),
                                              ent.slices[r].byte_len, ent.slices[r].file_offset, false)) {
                        io_error_ = true;
                        std::memset(dst + index_->region_offset(r), 0, ent.slices[r].byte_len);
                    }
                    if (--slots_[s].pending_reads == 0) slots_[s].state = SlotState::READY;
                }
            }
        }
    }

    if (n_miss_reqs > 0) {
        if (!pal::io_queue_submit(io_q_, miss_reqs, n_miss_reqs)) {
            io_error_ = true;
            for (uint32_t r = 0; r < n_miss_reqs; ++r) {
                std::memset(miss_reqs[r].dst, 0, miss_reqs[r].len);
                const uint16_t s = static_cast<uint16_t>(miss_reqs[r].user_tag & 0xFFFFu);
                if (s < n_slots_ && slots_[s].pending_reads > 0) {
                    if (--slots_[s].pending_reads == 0) {
                        slots_[s].flags &= ~(4u | 8u | 16u);
                        slots_[s].state = SlotState::READY;
                    }
                }
            }
        }
    }

    if (need_wait) {
        const uint64_t t0 = pal::monotonic_ns();
        for (;;) {
            bool all_ready = true;
            for (uint32_t i = 0; i < count; ++i) {
                if (slots_[assigned_slots[i]].state != SlotState::READY) {
                    all_ready = false;
                    break;
                }
            }
            if (all_ready) break;
            drain_completed_io(true);
            if (io_error_) {
                for (uint32_t i = 0; i < count; ++i) {
                    const uint16_t s = assigned_slots[i];
                    if (slots_[s].state != SlotState::READY) {
                        std::memset(slot_arena_ + static_cast<size_t>(s) * slot_bytes_, 0, slot_bytes_);
                        slots_[s].pending_reads = 0;
                        slots_[s].flags &= ~(4u | 8u | 16u);
                        slots_[s].state = SlotState::READY;
                    }
                }
                break;
            }
        }
        const uint64_t t1 = pal::monotonic_ns();
        if (io_stall_ms) (*io_stall_ms) += static_cast<double>(t1 - t0) * 1e-6;
    }

    for (uint32_t i = 0; i < count; ++i) {
        const uint16_t s = assigned_slots[i];
        // Demand Plane-1 LSB upgrade if a Plane-0-only cached slot is now used as a primary expert!
        if ((slots_[s].flags & 16u) != 0) {
            const bool need_full = (bp_tail_thresh_ <= 0.0f) || (expert_weights == nullptr) ||
                                   (expert_weights[i] >= bp_tail_thresh_);
            if (need_full) {
                upgrade_slot_plane1_sync(s, io_cold_bytes, io_stall_ms);
            }
        }
        const uint8_t* base = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
        const ExpertEntry& ent        = index_->entry(layer, expert_ids[i]);
        out_ptrs[i].gate              = ent.slices[0].byte_len ? (base + index_->region_offset(0)) : nullptr;
        out_ptrs[i].up                = base + index_->region_offset(1);
        out_ptrs[i].down              = base + index_->region_offset(2);
        out_ptrs[i].gate_type         = ent.slices[0].type;
        out_ptrs[i].up_type           = ent.slices[1].type;
        out_ptrs[i].down_type         = ent.slices[2].type;
        out_ptrs[i].is_cold_transient = was_cold[i] && ((slots_[s].flags & 2u) != 0);
    }
}

void PhysicalStore::release_layer_leases(uint32_t layer, const uint32_t* expert_ids,
                                         uint32_t count) noexcept {
    if (zero_copy_ || !slot_table_) return;
    for (uint32_t i = 0; i < count; ++i) {
        const size_t tidx = static_cast<size_t>(layer) * n_experts_ + expert_ids[i];
        const uint16_t s  = slot_table_[tidx];
        if (s != kInvalidSlot && slots_[s].lease_count > 0) {
            slots_[s].lease_count--;
        }
    }
}

uint64_t PhysicalStore::trim_memory(uint64_t target_free_bytes) noexcept {
    if (zero_copy_ || !slot_arena_ || target_free_bytes == 0) return 0;
    if (io_q_) pal::io_queue_WaitAll(io_q_);

    uint64_t reclaimed = 0;
    for (int32_t s = static_cast<int32_t>(n_hot_slots_) - 1;
         s >= 0 && reclaimed < target_free_bytes && n_active_slots_ > min_keep_slots_; --s) {
        SlotMeta& m = slots_[s];
        if (m.state == SlotState::DISCARDED || m.lease_count > 0) continue;
        evict_slot(static_cast<uint16_t>(s));
        uint8_t* ptr = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
        const size_t freed = pal::vm_discard(ptr, slot_bytes_);
        m.state = SlotState::DISCARDED;
        n_active_slots_--;
        reclaimed += freed ? freed : slot_bytes_;
    }
    return reclaimed;
}

} // namespace moksha
