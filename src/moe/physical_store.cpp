#include "src/moe/physical_store.h"

namespace moksha {

bool PhysicalStore::init(const GgufReader& gguf, const ModelHParams& hp, const ExpertIndex& index,
                         moksha_io_regime_t regime, float slot_fraction, uint32_t io_threads,
                         StaticArena& arena) noexcept {
    shutdown();
    if (!hp.is_moe()) return true;

    gguf_           = &gguf;
    index_          = &index;
    n_layers_       = hp.n_layers;
    n_experts_      = hp.n_experts;
    slot_bytes_     = index.slot_bytes();
    min_keep_slots_ = hp.n_experts_used * 2 + 4;

    uint32_t total_moe_experts = 0;
    for (uint32_t l = 0; l < n_layers_; ++l) {
        if (hp.layer_is_moe(l)) total_moe_experts += n_experts_;
    }

    // Decide Regime A (Zero-Copy Mapped) vs Regime B (Paged HOT+STAGE Slot Arena)
    if (regime == MOKSHA_IO_RESIDENT && gguf.file().mapped_base != nullptr) {
        zero_copy_ = true;
        return true;
    }
    if (regime == MOKSHA_IO_AUTO && slot_fraction >= 0.999f && gguf.file().mapped_base != nullptr) {
        zero_copy_ = true;
        return true;
    }

    zero_copy_ = false;
    if (slot_fraction <= 0.0f) slot_fraction = 0.5f;
    if (slot_fraction > 1.0f) slot_fraction = 1.0f;

    uint32_t target_slots = static_cast<uint32_t>(static_cast<float>(total_moe_experts) * slot_fraction + 0.5f);
    if (target_slots < min_keep_slots_) target_slots = min_keep_slots_;
    if (target_slots > total_moe_experts) target_slots = total_moe_experts;
    if (target_slots > 32768u) target_slots = 32768u;

    n_slots_        = target_slots;
    n_active_slots_ = n_slots_;
    // Reserve ~20% (at least top_k, at most 32) as double-buffered STAGE prefetch ring (PF-1)
    uint32_t stage_slots = n_slots_ / 5;
    if (stage_slots < hp.n_experts_used) stage_slots = hp.n_experts_used;
    if (stage_slots > n_slots_ / 3) stage_slots = n_slots_ / 4;
    n_hot_slots_  = n_slots_ - stage_slots;
    stage_cursor_ = n_hot_slots_;

    const size_t tbl_count = static_cast<size_t>(n_layers_) * n_experts_;
    slot_table_ = arena.alloc_array<uint16_t>(tbl_count);
    slots_      = arena.alloc_array<SlotMeta>(n_slots_);
    slot_arena_ = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(n_slots_) * slot_bytes_, kSectorSize));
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

    io_q_ = pal::io_queue_create(&gguf.file(), 32, io_threads ? io_threads : 2);
    if (!io_q_) return false;

    // Warm Layer-0 (first MoE layer) up to bounded pin cap (max 25% of hot slots, per Kraken-x lesson!)
    const uint32_t first_moe = hp.n_dense_lead_layers;
    const uint32_t max_pins  = n_hot_slots_ / 4;
    uint32_t pinned = 0;
    if (first_moe < n_layers_ && pinned < max_pins) {
        for (uint32_t e = 0; e < n_experts_ && pinned < max_pins; ++e) {
            const uint16_t s = pinned++;
            uint8_t* dst = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
            const ExpertEntry& ent = index.entry(first_moe, e);
            for (int r = 0; r < 3; ++r) {
                if (ent.slices[r].byte_len > 0) {
                    (void)pal::file_pread_sync(&gguf.file(), dst + index.region_offset(r),
                                               ent.slices[r].byte_len, ent.slices[r].file_offset, false);
                }
            }
            slots_[s].layer      = static_cast<uint16_t>(first_moe);
            slots_[s].expert_id  = static_cast<uint16_t>(e);
            slots_[s].freq_count = 8;
            slots_[s].flags      = 1u; // Pinned Layer-0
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
    m.flags &= ~1u;
    if (m.state != SlotState::DISCARDED) {
        m.state = SlotState::FREE;
    }
}

void PhysicalStore::drain_completed_io(bool wait_at_least_one) noexcept {
    if (!io_q_) return;
    uint64_t tags[64];
    const uint32_t min_c = wait_at_least_one ? 1u : 0u;
    const uint32_t got   = pal::io_queue_reap(io_q_, min_c, tags, 64);
    for (uint32_t i = 0; i < got; ++i) {
        const uint16_t s = static_cast<uint16_t>(tags[i] & 0xFFFFu);
        if (s < n_slots_ && slots_[s].pending_reads > 0) {
            if (--slots_[s].pending_reads == 0) {
                slots_[s].state = SlotState::READY;
            }
        }
    }
}

uint16_t PhysicalStore::alloc_victim_slot(bool for_stage_prefetch) noexcept {
    if (for_stage_prefetch && n_slots_ > n_hot_slots_) {
        // Round-robin inside STAGE ring [n_hot_slots_ .. n_slots_) — NEVER evicts HOT slots!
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

    // 1. Prefer FREE slot inside HOT pool
    for (uint16_t s = 0; s < n_hot_slots_; ++s) {
        if (slots_[s].state == SlotState::FREE && slots_[s].lease_count == 0) {
            return s;
        }
    }

    // 2. LFU-with-aging + LRU tiebreak across unpinned, unleased HOT slots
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

    // 3. Fallback: unpin Layer-0 or borrow from STAGE if all HOT slots are leased/discarded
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
        if (slot_table_[tidx] != kInvalidSlot) continue; // Already resident or in-flight!

        const uint16_t s = alloc_victim_slot(true);
        if (s == kInvalidSlot) break;

        uint8_t* dst = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
        const ExpertEntry& ent = index_->entry(layer, e);

        uint8_t n_slices = 0;
        for (int r = 0; r < 3; ++r) {
            if (ent.slices[r].byte_len > 0) n_slices++;
        }

        slots_[s].layer         = static_cast<uint16_t>(layer);
        slots_[s].expert_id     = static_cast<uint16_t>(e);
        slots_[s].freq_count    = 1;
        slots_[s].lease_count   = 0;
        slots_[s].pending_reads = n_slices;
        slots_[s].state         = SlotState::INFLIGHT;
        slots_[s].last_touch    = ++access_tick_;
        slot_table_[tidx]       = s;

        for (int r = 0; r < 3; ++r) {
            if (ent.slices[r].byte_len == 0) continue;
            reqs[n_reqs].dst      = dst + index_->region_offset(r);
            reqs[n_reqs].offset   = ent.slices[r].file_offset;
            reqs[n_reqs].len      = ent.slices[r].byte_len;
            reqs[n_reqs].user_tag = static_cast<uint64_t>(s);
            n_reqs++;
        }
    }

    if (n_reqs > 0) {
        (void)pal::io_queue_submit(io_q_, reqs, n_reqs);
    }
}

void PhysicalStore::acquire_layer_experts(uint32_t layer, const uint32_t* expert_ids, uint32_t count,
                                          bool policy_votes, ExpertPtrs* out_ptrs,
                                          uint64_t* io_hits, uint64_t* io_misses,
                                          uint64_t* io_cold_bytes, double* io_stall_ms) noexcept {
    if (zero_copy_) {
        const auto* base = static_cast<const uint8_t*>(gguf_->file().mapped_base);
        for (uint32_t i = 0; i < count; ++i) {
            const ExpertEntry& ent = index_->entry(layer, expert_ids[i]);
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

    // Periodic LFU aging every 4096 accesses so stale early-session experts decay naturally
    if ((access_tick_ & 0xFFFu) == 0) {
        for (uint32_t s = 0; s < n_slots_; ++s) {
            slots_[s].freq_count >>= 1;
        }
    }

    drain_completed_io(false);

    // Submit all cold misses in a single coalesced async DMA batch (QD up to 3 * count)
    pal::IoReadReq miss_reqs[96];
    uint32_t n_miss_reqs = 0;
    bool     need_wait   = false;

    uint16_t assigned_slots[32];
    bool     was_cold[32] = {};
    MOKSHA_ASSERT(count <= 32, "count exceeds 32 in acquire_layer_experts");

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

        // Cold physical miss: allocate HOT slot (if voting) or STAGE slot (if prefill vote-frozen!)
        if (io_misses) (*io_misses)++;
        was_cold[i] = true;
        s = alloc_victim_slot(!policy_votes);
        if (s == kInvalidSlot) {
            pal::io_queue_WaitAll(io_q_);
            drain_completed_io(false);
            for (uint32_t k = 0; k < n_slots_; ++k) {
                if (slots_[k].state == SlotState::INFLIGHT) {
                    slots_[k].pending_reads = 0;
                    slots_[k].state         = SlotState::READY;
                }
            }
            s = alloc_victim_slot(false);
        }
        MOKSHA_ASSERT(s != kInvalidSlot, "PhysicalStore exhausted all slots during acquire!");

        uint8_t* dst = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
        const ExpertEntry& ent = index_->entry(layer, e);
        uint8_t n_slices = 0;
        for (int r = 0; r < 3; ++r) {
            if (ent.slices[r].byte_len > 0) n_slices++;
        }

        slots_[s].layer         = static_cast<uint16_t>(layer);
        slots_[s].expert_id     = static_cast<uint16_t>(e);
        slots_[s].freq_count    = policy_votes ? 2 : 1;
        slots_[s].lease_count   = 1;
        slots_[s].pending_reads = n_slices;
        slots_[s].state         = SlotState::INFLIGHT;
        slots_[s].last_touch    = ++access_tick_;
        slot_table_[tidx]       = s;
        assigned_slots[i]       = s;
        need_wait               = true;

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
                (void)pal::file_pread_sync(&gguf_->file(), dst + index_->region_offset(r),
                                           ent.slices[r].byte_len, ent.slices[r].file_offset, false);
                if (--slots_[s].pending_reads == 0) slots_[s].state = SlotState::READY;
            }
        }
    }

    if (n_miss_reqs > 0) {
        (void)pal::io_queue_submit(io_q_, miss_reqs, n_miss_reqs);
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
        }
        const uint64_t t1 = pal::monotonic_ns();
        if (io_stall_ms) (*io_stall_ms) += static_cast<double>(t1 - t0) * 1e-6;
    }

    for (uint32_t i = 0; i < count; ++i) {
        const uint16_t s = assigned_slots[i];
        const uint8_t* base = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
        const ExpertEntry& ent = index_->entry(layer, expert_ids[i]);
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
