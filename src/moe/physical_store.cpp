#include "src/moe/physical_store.h"

#include "src/kernels/vulkan/vk_expert_affinity.h"
#include <cstring>

namespace moksha {

bool PhysicalStore::init(const GgufReader& gguf, const ModelHParams& hp, const ExpertIndex& index,
                         moksha_io_regime_t regime, float slot_fraction, uint32_t io_threads,
                         StaticArena& arena, float bitplane_tail_threshold,
                         const ExpertPolicyConfig* policy) noexcept {
    arena_ = &arena;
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
    policy_pins_    = 0;
    policy_tick_    = 1;
    // enable_substitution must be in this list. It was not, on the first pass, and the
    // effect was that a substitution-only configuration fell into the else branch, wiped
    // the policy, and reported "signature build failed" -- a dead feature that had been
    // switched on. Anything that can make the policy do work belongs in this condition.
    if (policy && (policy->enable_temporal || policy->enable_balancing ||
                   policy->enable_admission || policy->enable_substitution)) {
        if (!policy_.init(index.n_layers(), n_experts_, *policy, arena)) return false;
        policy_pins_ = policy->pinned_experts;
    } else {
        policy_ = ExpertPolicy{};
    }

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

    // A pin is only useful if it does not starve the evictable pool: keep at most
    // 1/8 of the HOT region pinned, and never pin so many experts that a single
    // layer's top-k selection could find no victim at all.
    if (policy_.enabled() && policy_pins_ > 0) {
        // Total pinnable slots across ALL layers must stay a small fraction of the
        // HOT region, otherwise eviction has nothing left to choose from. Measured:
        // 8 pinned slots inside a 16-slot HOT region *raised* misses from 411 to 534
        // -- pins are a RAM-abundant optimisation, never a pressure-time one.
        uint32_t max_total = n_hot_slots_ / 8;
        uint32_t per_layer = max_total / ((n_layers_ > 0) ? n_layers_ : 1u);
        if (per_layer > hp.n_experts_used * 2u) per_layer = hp.n_experts_used * 2u;
        policy_.clamp_pins(per_layer);
        policy_pins_ = per_layer;
    }

    const size_t tbl_count = static_cast<size_t>(n_layers_) * n_experts_;
    slot_table_ = arena.alloc_array<uint16_t>(tbl_count);
    slots_      = arena.alloc_array<SlotMeta>(n_slots_);
    slot_arena_ = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(n_slots_) * slot_bytes_, kSectorSize));
    if (index.has_sidecar()) {
        bp_scratch_ = static_cast<uint8_t*>(arena.alloc(slot_bytes_, kSectorSize));
        if (!bp_scratch_) return false;
    }
    if (policy && policy->enable_admission) {
        bypass_buf_ = static_cast<uint8_t*>(arena.alloc(slot_bytes_, kSectorSize));
        if (!bypass_buf_) return false;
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
                if (!pal::file_pread_sync(&index.sidecar_file(), dst,
                                          ent.bp_slot_bytes, ent.bp_offset, true)) {
                    shutdown();
                    return false;
                }
                if (!index.sidecar_file().direct_io_active) {
                    pal::file_drop_cache(&index.sidecar_file(), ent.bp_offset, ent.bp_slot_bytes);
                }
                slots_[s].flags &= ~16u;   // full planes present: no longer p0-only
                slots_[s].flags |= 4u;
                unpack_sidecar_slot_if_needed(dst, ent, false);
            } else {
                for (int r = 0; r < 3; ++r) {
                    if (ent.slices[r].byte_len > 0) {
                        if (!pal::file_pread_sync(&gguf.file(), dst + index.region_offset(r),
                                                  ent.slices[r].aligned_len, ent.slices[r].aligned_off, true)) {
                            shutdown();
                            return false;
                        }
                        if (!gguf.file().direct_io_active) {
                            pal::file_drop_cache(&gguf.file(), ent.slices[r].aligned_off,
                                                 ent.slices[r].aligned_len);
                        }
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
    // Release the prediction table and forget the dimensions it was sized for. Both halves
    // matter: freeing alone would leave n_layers_/n_experts_ pointing at a model that no longer
    // owns this table, so a reopen against a SMALLER model would index past the end of a
    // reallocated buffer. Nulling pred_tick_ makes the next enable_forward_victim() allocate at
    // the new size.
    if (pred_tick_) {
        // Arena-backed: drop the pointer, do not free it.
        pred_tick_ = nullptr;
    }
    pred_horizon_ = 0;
    n_layers_     = 0;
    n_experts_    = 0;
    if (io_q_) {
        while (pal::io_queue_in_flight(io_q_) > 0) {
            drain_completed_io(true);
        }
        pal::io_queue_destroy(io_q_);
        io_q_ = nullptr;
    }
}

void PhysicalStore::unpack_sidecar_slot_if_needed(uint8_t* slot, const ExpertEntry& ent,
                                                  bool p0_only) noexcept {
    if (!index_ || !index_->has_sidecar()) return;

    // Copy the raw read record into bp_scratch_ first so we can write directly into
    // canonical region offsets (required when slot == bypass_buf_, where the raw
    // planes and the unpacked regions share one buffer).
    const size_t read_bytes = p0_only ? ent.bp_plane0_bytes : ent.bp_slot_bytes;
    if (bp_scratch_ && read_bytes <= slot_bytes_) {
        std::memcpy(bp_scratch_, slot, read_bytes);
    }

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
        plane0_only_active_ = true;
    } else {
        plane0_only_active_ = false;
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
                if (slots_[s].layer < n_layers_ && slots_[s].expert_id < n_experts_) {
                    const ExpertEntry& ent = index_->entry(slots_[s].layer, slots_[s].expert_id);
                    if (index_->has_sidecar()) {
                        if (!index_->sidecar_file().direct_io_active) {
                            pal::file_drop_cache(&index_->sidecar_file(), ent.bp_offset, ent.bp_slot_bytes);
                        }
                    } else if (!gguf_->file().direct_io_active) {
                        for (int r = 0; r < 3; ++r) {
                            if (ent.slices[r].aligned_len > 0) {
                                pal::file_drop_cache(&gguf_->file(), ent.slices[r].aligned_off,
                                                     ent.slices[r].aligned_len);
                            }
                        }
                    }
                }
                unpack_sidecar_slot_if_needed(
                    slot_arena_ + static_cast<size_t>(s) * slot_bytes_,
                    index_->entry(slots_[s].layer, slots_[s].expert_id),
                    (slots_[s].flags & 8u) != 0);
                slots_[s].state = SlotState::READY;
            }
        }
    }
}

void PhysicalStore::enable_forward_victim(uint32_t horizon_ticks) noexcept {
    if (n_layers_ == 0 || n_experts_ == 0) return;
    if (pred_tick_ == nullptr) {
        // One flat table, 4 bytes per (layer, expert) -- 3 KiB for a 24x32 model, nothing next
        // to an expert slot.
        //
        // The comment here used to say "allocated once and never freed: PhysicalStore lives for
        // the context's lifetime". The first half was true and the second was not: shutdown()
        // did not release it, and a context that was opened, closed and opened again leaked one
        // table par time. LeakSanitizer in the ASan leg of CI caught it (512 bytes, gate T) --
        // a gate the Makefile had been silently skipping until this branch, which is why it had
        // never been seen. shutdown() now frees it.
        // Arena-backed, like every other table in this store. It used to be calloc'd
        // here -- inside init(), which is itself inside moksha_open(), so it was
        // technically before the first token and the "no allocation after open"
        // promise survived. But it was the last raw allocation in the engine, and a
        // rule with one exception is not a rule: the doc-claims gate could not assert
        // "engine code contains zero malloc" while this line existed, and moving the
        // next table to calloc would have looked exactly like this line did. The
        // StaticArena owns it now; shutdown() drops the pointer and frees nothing.
        pred_tick_ = arena_->alloc_array<uint32_t>(
            static_cast<size_t>(n_layers_) * n_experts_);
        if (pred_tick_ == nullptr) return;
        std::memset(pred_tick_, 0, sizeof(uint32_t) * static_cast<size_t>(n_layers_) * n_experts_);
    }
    pred_horizon_ = horizon_ticks;
}

void PhysicalStore::record_prediction(uint32_t layer, const uint32_t* expert_ids,
                                      uint32_t count, uint32_t tick) noexcept {
    if (pred_tick_ == nullptr || layer >= n_layers_) return;
    const size_t base = static_cast<size_t>(layer) * n_experts_;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t e = expert_ids[i];
        if (e < n_experts_) pred_tick_[base + e] = tick;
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
    uint32_t scanned   = 0;
    const bool activation_ranked = policy_.enabled() && policy_.balancing_enabled();
    // M5 is keyed on eviction tick and must not disturb the v1.6 key, so it is a
    // separate filter rather than another term inside `score`.
    const bool forward_victim = (pred_tick_ != nullptr);
    if (forward_victim) ++m5_scanned_;
    // Predictions and leases are both stamped with `policy_tick_`, so the horizon is
    // compared against the same clock the lookahead used. Mixing clocks here would make
    // the horizon eitherinstant or meaningless depending on which tick ran faster.
    const uint32_t read_tick_now = policy_tick_;
    for (uint16_t s = 0; s < n_hot_slots_; ++s) {
        const SlotMeta& m = slots_[s];
        if (m.state != SlotState::READY || m.lease_count > 0 || (m.flags & 1u)) continue;
        // v1.6 pins: the highest-activation experts of each layer are non-evictable.
        if (policy_.enabled() && policy_pins_ > 0) {
            policy_.note_pin_asked();
            if (policy_.is_pinned(m.layer, m.expert_id)) continue;
        }
        scanned++;
        // Activation-aware victim ordering (v1.6): when the policy is enabled the
        // eviction key is the expert's observed activation heat, so a slot that is
        // merely old but still receiving router mass outlives a recent dead one.
        // With the policy disabled this is bit-identical to the v1.5.0 LFU|LRU key.
        // M5 -- forward (next-use) protection. A slot the router lookahead has just
        // predicted is expected to be asked for again within `pred_horizon_` ticks, so
        // it is a strictly worse victim than any slot with no prediction. Tracking the
        // protected set separately and skipping the whole cost comparison keeps the
        // v1.6 key bit-identical for unprotected slots, which matters because that key
        // was tuned against measurements (see victim_cost's comment) and perturbing it
        // would silently invalidate them.
        if (forward_victim && pred_tick_ && m.layer < n_layers_ && m.expert_id < n_experts_) {
            const uint32_t stamp = pred_tick_[static_cast<size_t>(m.layer) * n_experts_ + m.expert_id];
            if (stamp != 0u && (read_tick_now - stamp) <= pred_horizon_) {
                ++m5_protected_;
                continue;
            }
        }
        const uint64_t score =
            activation_ranked
                ? policy_.victim_cost(m.layer, m.expert_id, m.last_touch)
                : ((static_cast<uint64_t>(m.freq_count) << 44) | (m.last_touch & 0xFFFFFFFFFFFULL));
        if (score < best_cost) {
            best_cost = score;
            best_s    = s;
        }
    }
    if (activation_ranked) {
        policy_.note_balancing_asked();
        policy_.note_victim_scan(scanned);
        if (best_s != kInvalidSlot) policy_.note_balanced_pick();
        else                       policy_.note_balancing_no_victim();
    }
    if (best_s != kInvalidSlot) {
        evict_slot(best_s);
        return best_s;
    }

    // Second chance: prefer a slot that is neither leased nor pinned, so temporal
    // residency keeps working even when heat ranking is disabled.
    if (policy_.enabled()) {
        for (int pass = 0; pass < 2; ++pass) {
            for (uint16_t s = 0; s < n_slots_; ++s) {
                const SlotMeta& m = slots_[s];
                if (m.state == SlotState::DISCARDED || m.state == SlotState::INFLIGHT ||
                    m.lease_count > 0) {
                    continue;
                }
                if (pass == 0 && policy_.is_pinned(m.layer, m.expert_id)) continue;
                evict_slot(s);
                return s;
            }
        }
    }

    for (uint16_t s = 0; s < n_slots_; ++s) {
        const SlotMeta& m = slots_[s];
        if (m.state != SlotState::DISCARDED && m.state != SlotState::INFLIGHT && m.lease_count == 0) {
            evict_slot(s);
            return s;
        }
    }

    // Demand re-activation of an mzCache-discarded virtual slot if all active slots are currently leased
    for (uint16_t s = 0; s < n_slots_; ++s) {
        SlotMeta& m = slots_[s];
        if (m.state == SlotState::DISCARDED && m.lease_count == 0) {
            m.state = SlotState::FREE;
            n_active_slots_++;
            return s;
        }
    }
    return kInvalidSlot;
}

void PhysicalStore::observe_route(uint32_t layer, const SelectedExpert* sel, uint32_t k,
                                 uint32_t tick) noexcept {
    if (!policy_.enabled() || !sel) return;
    for (uint32_t i = 0; i < k; ++i) {
        if (sel[i].expert_id >= n_experts_) continue; // FLINT null sink experts carry no weights
        (void)policy_.observe(layer, sel[i].expert_id, sel[i].weight, tick);
    }
}

bool PhysicalStore::has_free_hot_slot() const noexcept {
    for (uint16_t s = 0; s < n_hot_slots_; ++s) {
        if (slots_[s].state == SlotState::FREE && slots_[s].lease_count == 0) return true;
    }
    return false;
}

uint32_t PhysicalStore::min_evictable_heat() const noexcept {
    // HEAT_INF when every slot is protected: an incoming miss then has nothing to
    // displace and admission should decide on its own merit alone.
    constexpr uint32_t kHeatInf = 0xFFFFFFFFu;
    uint32_t           lo       = kHeatInf;
    for (uint16_t s = 0; s < n_hot_slots_; ++s) {
        const SlotMeta& m = slots_[s];
        if (m.state != SlotState::READY || m.lease_count > 0 || (m.flags & 1u)) continue;
        if (policy_.enabled() && policy_.is_pinned(m.layer, m.expert_id)) continue;
        const uint32_t h = static_cast<uint32_t>(policy_.heat_of(m.layer, m.expert_id) * 65536.0f);
        if (h < lo) lo = h;
    }
    return lo;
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
            slots_[s].flags &= ~16u;   // full planes present: no longer p0-only
            slots_[s].flags |= 4u;
            reqs[n_reqs++] = {dst, ent.bp_offset, ent.bp_slot_bytes, static_cast<uint64_t>(s)};
        } else {
            uint8_t n_slices = 0;
            for (int r = 0; r < 3; ++r) {
                if (ent.slices[r].byte_len == 0) continue;
                n_slices++;
                reqs[n_reqs++] = {
                    dst + index_->region_offset(r),
                    ent.slices[r].aligned_off,
                    ent.slices[r].aligned_len,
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

namespace {
// Slot-table lookup handed to ExpertPolicy::substitute_for(). The policy deliberately
// does not own residency state, so it asks the store through this adapter.
bool ps_is_resident(void* ctx, uint32_t layer, uint32_t expert) noexcept {
    const PhysicalStore* st = static_cast<const PhysicalStore*>(ctx);
    return st->is_resident_expert(layer, expert);
}
} // namespace

void PhysicalStore::acquire_layer_experts(uint32_t layer, const uint32_t* expert_ids, uint32_t count,
                                          bool policy_votes, ExpertPtrs* out_ptrs,
                                          uint64_t* io_hits, uint64_t* io_misses,
                                          uint64_t* io_cold_bytes, double* io_stall_ms,
                                          const float* expert_weights,
                                          uint32_t* effective_ids,
                                          const float* gate_reference_weight) noexcept {
    if (count == 0 || layer >= n_layers_) return;
    if (count > 64) {
        for (uint32_t off = 0; off < count; off += 64) {
            const uint32_t sub = (count - off > 64) ? 64u : (count - off);
            acquire_layer_experts(layer, expert_ids + off, sub, policy_votes, out_ptrs + off,
                                  io_hits, io_misses, io_cold_bytes, io_stall_ms,
                                  expert_weights ? (expert_weights + off) : nullptr,
                                  effective_ids ? (effective_ids + off) : nullptr,
                                  gate_reference_weight);
        }
        return;
    }
    if (effective_ids) {
        for (uint32_t i = 0; i < count; ++i) effective_ids[i] = expert_ids[i];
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
    // Pin thresholds are recomputed on a bounded cadence (not every token), but the
    // *first* refresh must not wait a full window: a short run would otherwise never
    // pin anything and the feature would silently do nothing.
    if (policy_.enabled() && policy_pins_ > 0) {
        const uint32_t last = policy_.last_pin_tick();
        if (last == 0 || (policy_tick_ - last) >= 64u) {
            policy_.refresh_pins(policy_tick_);
        }
    }

    drain_completed_io(false);

    pal::IoReadReq miss_reqs[96];
    uint32_t n_miss_reqs = 0;
    bool     need_wait   = false;

    uint16_t assigned_slots[64];
    bool     was_cold[64] = {};
    bool     bypass[64]   = {};
    MOKSHA_ASSERT(count <= 64, "count exceeds 64 in acquire_layer_experts");

    // Reference weight for the substitution importance gate. A caller that passes a subset
    // of one routing decision supplies it explicitly; otherwise the max over this
    // acquisition is the reference, which is correct only when the call carries the whole
    // decision.
    float max_expert_weight = gate_reference_weight ? *gate_reference_weight : 0.0f;
    if (gate_reference_weight == nullptr && expert_weights != nullptr) {
        for (uint32_t i = 0; i < count; ++i) {
            if (expert_weights[i] > max_expert_weight) max_expert_weight = expert_weights[i];
        }
    }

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

        // (E) RESIDENT SUBSTITUTION. Before deciding how to PAY for this miss, ask
        // whether a functionally similar expert is already here. If so, no read, no
        // eviction, no bypass -- just use the resident expert's weights.
        //
        // This is an accuracy trade, not a free win, which is why it is off by default
        // and counted. It is placed before admission on purpose: admission would send
        // this miss to the transient bypass buffer and still pay for the bytes.
        if (policy_.enabled() && policy_.similarity_ready()) {
            policy_.note_substitution_asked();
            const float w = expert_weights ? expert_weights[i] : 0.0f;
            const uint32_t sub_id =
                policy_.substitute_for(layer, e, w, max_expert_weight, &ps_is_resident, this);
            if (sub_id != ExpertPolicy::kNoSubstitute) {
                const uint16_t ss = slot_table_[static_cast<size_t>(layer) * n_experts_ + sub_id];
                const bool ss_usable =
                    ss != kInvalidSlot &&
                    (slots_[ss].state == SlotState::READY ||
                     slots_[ss].state == SlotState::INFLIGHT);
                if (ss_usable) {
                    // The twin may be INFLIGHT in this very acquisition wave (batched
                    // lockstep: several sequences miss several experts at once). Waiting
                    // for it is exactly what the ordinary cached path does, and it is
                    // still far cheaper than issuing a second read of the same bytes.
                    if (slots_[ss].state == SlotState::INFLIGHT) need_wait = true;
                    slots_[ss].lease_count++;
                    slots_[ss].last_touch = ++access_tick_;
                    if (policy_votes && slots_[ss].freq_count < 60000) slots_[ss].freq_count++;
                    assigned_slots[i] = ss;
                    if (effective_ids) effective_ids[i] = sub_id;
                    policy_.note_substitution(true);
                    if (io_hits) (*io_hits)++;   // no I/O: this is the point
                    // Fall through to the common pointer-fill below. It reads the entry
                    // of effective_ids[i] == sub_id, so the kernel gets the resident
                    // expert's own slices, padding and quant types. The executor then
                    // weights them with the *requested* expert's router weight.
                    continue;
                }
                policy_.note_substitution(false);
            }
        }

        // Cache-aware admission (v1.6), as the literature defines it: compare the
        // incoming miss against the slot it would displace. If it carries less
        // activation mass than the cheapest evictable resident, admit nothing and
        // stream it once. Previously this keyed on policy_votes, which the MoE
        // executor hardcodes to true, so the veto could never fire -- a silently dead
        // code path, caught only because the gate measured a zero delta.
        //
        // has_free_hot_slot() is an O(n_slots) scan, so it is evaluated ONCE here and
        // the result reused for both the opportunity counter and the verdict. Calling it
        // twice per miss (as an earlier version of this instrumentation did) doubles a
        // real cost on the miss path for no benefit.
        const bool admission_live =
            policy_.enabled() && policy_.admission_enabled() && bypass_buf_ &&
            !has_free_hot_slot();
        if (admission_live) policy_.note_admission_asked();
        const bool admission_candidate =
            admission_live && policy_.should_bypass_admission(layer, e);
        if (admission_candidate) {
            const uint32_t incoming = static_cast<uint32_t>(policy_.heat_of(layer, e) * 65536.0f);
            const uint32_t victim   = min_evictable_heat();
            if (incoming >= victim) {
                policy_.note_admission_vetoed();
                if (policy_votes) policy_.note_admit(layer, e);
                goto admission_rejected;
            }
        }
        if (admission_candidate) {
            // Streamed transiently: read straight into the bypass scratch and hand
            // the kernel a pointer there. No slot is allocated, nothing is evicted,
            // nothing is cached -- byte-for-byte the same weights reach the kernel.
            const ExpertEntry& ent = index_->entry(layer, e);
            std::memset(bypass_buf_, 0, slot_bytes_);
            bool ok = true;
            if (index_->has_sidecar()) {
                ok = pal::file_pread_sync(&index_->sidecar_file(), bypass_buf_, ent.bp_slot_bytes,
                                          ent.bp_offset, true);
                if (ok) unpack_sidecar_slot_if_needed(bypass_buf_, ent, /*p0_only=*/false);
            } else {
                for (int r = 0; r < 3 && ok; ++r) {
                    if (ent.slices[r].byte_len == 0) continue;
                    ok = pal::file_pread_sync(&gguf_->file(),
                                              bypass_buf_ + index_->region_offset(r),
                                              ent.slices[r].aligned_len, ent.slices[r].aligned_off, true);
                }
            }
            if (!ok) {
                io_error_ = true;
            } else {
                policy_.note_bypass(layer, e);
                if (io_misses) (*io_misses)++;
                if (io_cold_bytes) {
                    (*io_cold_bytes) += index_->has_sidecar() ? ent.bp_slot_bytes
                                                              : (ent.slices[0].byte_len +
                                                                 ent.slices[1].byte_len +
                                                                 ent.slices[2].byte_len);
                }
                was_cold[i] = true;
                bypass[i]   = true;
                // Same pointer arithmetic as the cached path (including lead padding
                // for raw GGUF slices) so the kernel sees byte-identical weights.
                const bool   has_sc = index_->has_sidecar();
                const size_t pad0   = has_sc ? 0u : ent.slices[0].lead_pad;
                const size_t pad1   = has_sc ? 0u : ent.slices[1].lead_pad;
                const size_t pad2   = has_sc ? 0u : ent.slices[2].lead_pad;
                out_ptrs[i].gate =
                    ent.slices[0].byte_len
                        ? (bypass_buf_ + index_->region_offset(0) + pad0)
                        : nullptr;
                out_ptrs[i].up          = bypass_buf_ + index_->region_offset(1) + pad1;
                out_ptrs[i].down        = bypass_buf_ + index_->region_offset(2) + pad2;
                out_ptrs[i].gate_type   = ent.slices[0].type;
                out_ptrs[i].up_type     = ent.slices[1].type;
                out_ptrs[i].down_type   = ent.slices[2].type;
                out_ptrs[i].is_cold_transient = true;
                continue;
            }
        }
    admission_rejected:
        if (io_misses) (*io_misses)++;
        was_cold[i] = true;
        s = alloc_victim_slot(!policy_votes);
        if (s == kInvalidSlot) {
            while (pal::io_queue_in_flight(io_q_) > 0) {
                drain_completed_io(true);
            }
            drain_completed_io(false);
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
            // b2 full_unpack / b3 p0_unpack record how the bytes on disk were laid out.
            // b4 is_p0_only records that this CACHED slot holds only Plane-0, which is a
            // different fact: the unpack above reconstructs the slot wholesale from
            // whatever planes it was given, but the slot stays resident afterwards and a
            // later routing decision may make the same expert a high-weight pick. That is
            // what the demand-upgrade path at `flags & 16u` exists to handle.
            //
            // b4 was never set anywhere, so that upgrade path was dead by construction:
            // `Plane-1 upgrades` could not increment on any input, and a tail expert that
            // later became a primary one would have been computed from Plane-0 alone.
            // Same class of defect as the admission veto and the prefill gate (T1-T3).
            slots_[s].flags &= ~(4u | 8u | 16u);
            slots_[s].flags |= allow_p0_only ? (8u | 16u) : 4u;
            if (n_miss_reqs < 96) {
                miss_reqs[n_miss_reqs++] = {dst, ent.bp_offset, sb, static_cast<uint64_t>(s)};
            } else {
                if (!pal::file_pread_sync(&index_->sidecar_file(), dst, sb, ent.bp_offset, true)) {
                    io_error_ = true;
                    std::memset(dst, 0, slot_bytes_);
                    slots_[s].flags &= ~(4u | 8u | 16u);
                } else {
                    if (!index_->sidecar_file().direct_io_active) {
                        pal::file_drop_cache(&index_->sidecar_file(), ent.bp_offset, sb);
                    }
                    unpack_sidecar_slot_if_needed(dst, ent, allow_p0_only);
                }
                slots_[s].pending_reads = 0;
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
                        ent.slices[r].aligned_off,
                        ent.slices[r].aligned_len,
                        static_cast<uint64_t>(s)
                    };
                } else {
                    if (!pal::file_pread_sync(&gguf_->file(), dst + index_->region_offset(r),
                                              ent.slices[r].aligned_len, ent.slices[r].aligned_off, true)) {
                        io_error_ = true;
                        std::memset(dst + index_->region_offset(r), 0, ent.slices[r].aligned_len);
                    } else if (!gguf_->file().direct_io_active) {
                        pal::file_drop_cache(&gguf_->file(), ent.slices[r].aligned_off,
                                             ent.slices[r].aligned_len);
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
                if (bypass[i]) continue;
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
        if (bypass[i]) continue; // already answered from the transient scratch buffer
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
        // Under substitution this is the resident expert we actually serve, not the one
        // routing asked for.
        const uint32_t     eff        = effective_ids ? effective_ids[i] : expert_ids[i];
        const ExpertEntry& ent        = index_->entry(layer, eff);
        const bool has_sc             = index_->has_sidecar();
        const size_t pad0             = has_sc ? 0u : ent.slices[0].lead_pad;
        const size_t pad1             = has_sc ? 0u : ent.slices[1].lead_pad;
        const size_t pad2             = has_sc ? 0u : ent.slices[2].lead_pad;
        out_ptrs[i].gate              = ent.slices[0].byte_len ? (base + index_->region_offset(0) + pad0) : nullptr;
        out_ptrs[i].up                = base + index_->region_offset(1) + pad1;
        out_ptrs[i].down              = base + index_->region_offset(2) + pad2;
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
        // GPU half: mirror a hot expert into its F32 mirror while its weights are
        // still resident in the slot we are releasing. Doing it here -- rather than
        // at acquire time -- means the data is already in a slot, the slot cannot be
        // reclaimed from under us mid-copy (the lease is dropped immediately after),
        // and no second disk read is needed.
        //
        // MOKSHA_TODO_VULKAN_EXPERT: this feeds a mirror whose device dispatch is
        // still unwritten (see vk_expert_affinity.cpp). Until the dispatch lands the
        // mirror is correct but unused, which is why the whole feature stays off by
        // default (hot_experts_per_layer == 0). It costs nothing when disabled.
        if (expert_mirror_ != nullptr && s != kInvalidSlot &&
            slots_[s].state == SlotState::READY) {
            const uint8_t* gbase = static_cast<const uint8_t*>(gguf_->file().mapped_base);
            if (gbase != nullptr) {
                (void)expert_mirror_->mirror_expert(layer, expert_ids[i],
                                                    index_->entry(layer, expert_ids[i]), gbase);
            }
        }
    }
}

bool PhysicalStore::try_peek_resident_expert(uint32_t layer, uint32_t expert_id,
                                             ExpertPtrs* out_ptrs) const noexcept {
    if (!index_ || !out_ptrs || layer >= n_layers_ || expert_id >= n_experts_) return false;
    const ExpertEntry& ent = index_->entry(layer, expert_id);
    if (zero_copy_) {
        const auto* fbase           = static_cast<const uint8_t*>(gguf_->file().mapped_base);
        if (!fbase) return false;
        out_ptrs->gate              = ent.slices[0].byte_len ? (fbase + ent.slices[0].file_offset) : nullptr;
        out_ptrs->up                = fbase + ent.slices[1].file_offset;
        out_ptrs->down              = fbase + ent.slices[2].file_offset;
        out_ptrs->gate_type         = ent.slices[0].type;
        out_ptrs->up_type           = ent.slices[1].type;
        out_ptrs->down_type         = ent.slices[2].type;
        out_ptrs->is_cold_transient = false;
        return true;
    }
    if (!slot_table_ || !slots_ || !slot_arena_) return false;
    const uint16_t s = slot_table_[static_cast<size_t>(layer) * n_experts_ + expert_id];
    if (s == kInvalidSlot || s >= n_slots_) return false;
    if (slots_[s].state != SlotState::READY || (slots_[s].flags & 0x0Cu) != 0) return false;

    const uint8_t* base         = slot_arena_ + static_cast<size_t>(s) * slot_bytes_;
    const bool     has_sc       = index_->has_sidecar();
    const size_t   pad0         = has_sc ? 0u : ent.slices[0].lead_pad;
    const size_t   pad1         = has_sc ? 0u : ent.slices[1].lead_pad;
    const size_t   pad2         = has_sc ? 0u : ent.slices[2].lead_pad;
    out_ptrs->gate              = ent.slices[0].byte_len ? (base + index_->region_offset(0) + pad0) : nullptr;
    out_ptrs->up                = base + index_->region_offset(1) + pad1;
    out_ptrs->down              = base + index_->region_offset(2) + pad2;
    out_ptrs->gate_type         = ent.slices[0].type;
    out_ptrs->up_type           = ent.slices[1].type;
    out_ptrs->down_type         = ent.slices[2].type;
    out_ptrs->is_cold_transient = false;
    return true;
}

uint64_t PhysicalStore::trim_memory(uint64_t target_free_bytes) noexcept {
    if (zero_copy_ || !slot_arena_ || target_free_bytes == 0) return 0;
    if (io_q_) {
        while (pal::io_queue_in_flight(io_q_) > 0) {
            drain_completed_io(true);
        }
        drain_completed_io(false);
    }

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
