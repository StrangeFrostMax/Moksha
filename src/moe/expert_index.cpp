#include "src/moe/expert_index.h"
#include <cstdio>
#include <cstring>

namespace moksha {

// The expert FFN geometry contract, checked against real ne[] metadata before any
// slice is handed to a dequantizer or a mirror fill. See Gate K10.
static bool validate_entry_geometry(const ExpertEntry& ent, const ModelHParams& hp) noexcept {
    const uint64_t d_m  = hp.d_model;
    const uint64_t n_ff = hp.n_ff_exp;
    if (d_m == 0 || n_ff == 0) return false;

    // up is mandatory; gate is optional (RELU2 / no-gate MoE).
    for (int s = 0; s < 3; ++s) {
        const ExpertSlice& sl = ent.slices[s];
        if (sl.byte_len == 0) {
            if (s == 1 || s == 2) return false; // up/down must exist
            continue;                            // gate may legitimately be absent
        }
        const uint64_t want_rows = (s == 2) ? d_m : n_ff;
        const uint64_t want_cols = (s == 2) ? n_ff : d_m;
        if (sl.rows != want_rows || sl.cols != want_cols) return false;

        // Byte length must equal the declared geometry, so a stale/ragged tensor is rejected.
        const size_t expect = ggml_row_bytes(sl.type, static_cast<size_t>(want_cols)) *
                              static_cast<size_t>(want_rows);
        if (expect != sl.byte_len) return false;
    }
    return true;
}

bool ExpertIndex::init(const GgufReader& gguf, const ModelHParams& hp, StaticArena& arena) noexcept {
    close_sidecar();
    if (!hp.is_moe()) return true;
    n_layers_  = hp.n_layers + hp.nextn_predict_layers;
    n_experts_ = hp.n_experts;
    has_gate_  = (hp.act_kind != ActKind::RELU2);

    const size_t total_entries = static_cast<size_t>(n_layers_) * n_experts_;
    entries_ = arena.alloc_array<ExpertEntry>(total_entries);
    if (!entries_) return false;
    std::memset(entries_, 0, total_entries * sizeof(ExpertEntry));

    size_t max_env_len[3] = {0, 0, 0};
    uint64_t sum_bytes    = 0;
    const uint64_t fsize  = gguf.file().file_size;
    char tname[96];

    auto init_slice = [fsize](uint64_t foff, uint32_t blen, GgmlType t, uint32_t rows,
                              uint32_t cols) noexcept -> ExpertSlice {
        ExpertSlice sl{};
        sl.file_offset = foff;
        sl.byte_len    = blen;
        sl.type        = t;
        sl.rows        = rows;
        sl.cols        = cols;
        if (blen > 0) {
            sl.aligned_off = foff & ~uint64_t(kSectorSize - 1);
            sl.lead_pad    = static_cast<uint16_t>(foff - sl.aligned_off);
            size_t env     = align_up(static_cast<size_t>(sl.lead_pad) + blen, kSectorSize);
            if (fsize > sl.aligned_off && sl.aligned_off + env > fsize) {
                env = static_cast<size_t>(fsize - sl.aligned_off);
            }
            sl.aligned_len = static_cast<uint32_t>(env);
        }
        return sl;
    };

    for (uint32_t l = 0; l < n_layers_; ++l) {
        if (l < hp.n_layers) {
            if (!hp.layer_is_moe(l)) continue;
        } else {
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_inp.weight", l);
            if (!gguf.find_tensor(tname)) continue;
        }

        std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up_exps.weight", l);
        const GgufTensorInfo* tu_3d = gguf.find_tensor(tname);
        std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down_exps.weight", l);
        const GgufTensorInfo* td_3d = gguf.find_tensor(tname);
        const GgufTensorInfo* tg_3d = nullptr;
        if (has_gate_) {
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_exps.weight", l);
            tg_3d = gguf.find_tensor(tname);
        }

        const bool packed_3d = (tu_3d && td_3d && (!has_gate_ || tg_3d));
        if (!packed_3d && l >= hp.n_layers) {
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up.0.weight", l);
            if (!gguf.find_tensor(tname)) continue;
        }

        for (uint32_t e = 0; e < n_experts_; ++e) {
            ExpertEntry& ent  = entries_[static_cast<size_t>(l) * n_experts_ + e];
            ent.pinned_layer0 = (l == hp.n_dense_lead_layers);

            if (packed_3d) {
                if (has_gate_) {
                    const uint32_t gb = static_cast<uint32_t>(tg_3d->byte_size / n_experts_);
                    ent.slices[0]     = init_slice(tg_3d->abs_offset + static_cast<uint64_t>(e) * gb, gb, tg_3d->type,
                                                   static_cast<uint32_t>(tg_3d->ne[1]), static_cast<uint32_t>(tg_3d->ne[0]));
                }
                const uint32_t ub = static_cast<uint32_t>(tu_3d->byte_size / n_experts_);
                const uint32_t db = static_cast<uint32_t>(td_3d->byte_size / n_experts_);
                ent.slices[1]     = init_slice(tu_3d->abs_offset + static_cast<uint64_t>(e) * ub, ub, tu_3d->type,
                                               static_cast<uint32_t>(tu_3d->ne[1]), static_cast<uint32_t>(tu_3d->ne[0]));
                ent.slices[2]     = init_slice(td_3d->abs_offset + static_cast<uint64_t>(e) * db, db, td_3d->type,
                                               static_cast<uint32_t>(td_3d->ne[1]), static_cast<uint32_t>(td_3d->ne[0]));
            } else {
                if (has_gate_) {
                    std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate.%u.weight", l, e);
                    const GgufTensorInfo* tg = gguf.find_tensor(tname);
                    if (!tg) return false;
                    ent.slices[0] = init_slice(tg->abs_offset, static_cast<uint32_t>(tg->byte_size), tg->type,
                                               static_cast<uint32_t>(tg->ne[1]), static_cast<uint32_t>(tg->ne[0]));
                }
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up.%u.weight", l, e);
                const GgufTensorInfo* tu = gguf.find_tensor(tname);
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down.%u.weight", l, e);
                const GgufTensorInfo* td = gguf.find_tensor(tname);
                if (!tu || !td) return false;
                ent.slices[1] = init_slice(tu->abs_offset, static_cast<uint32_t>(tu->byte_size), tu->type,
                                           static_cast<uint32_t>(tu->ne[1]), static_cast<uint32_t>(tu->ne[0]));
                ent.slices[2] = init_slice(td->abs_offset, static_cast<uint32_t>(td->byte_size), td->type,
                                           static_cast<uint32_t>(td->ne[1]), static_cast<uint32_t>(td->ne[0]));
            }

            // K10 geometry contract: every consumer (entry dequant, mirror dequant, device
            // dispatch) assumes gate/up are [n_ff][d_model] and down is [d_model][n_ff].
            // ne[] is innermost-first, so rows=ne[1] and cols=ne[0]. A transposing or ragged
            // arch must fail here rather than silently producing garbage downstream.
            if (!validate_entry_geometry(ent, hp)) return false;

            for (int s = 0; s < 3; ++s) {
                const size_t full_env = align_up(
                    static_cast<size_t>(ent.slices[s].lead_pad) + ent.slices[s].byte_len, kSectorSize);
                if (full_env > max_env_len[s]) max_env_len[s] = full_env;
                sum_bytes += ent.slices[s].byte_len;
            }
        }
    }

    region_off_[0]      = 0;
    region_len_[0]      = align_up(max_env_len[0], kSectorSize);
    region_off_[1]      = region_off_[0] + region_len_[0];
    region_len_[1]      = align_up(max_env_len[1], kSectorSize);
    region_off_[2]      = region_off_[1] + region_len_[1];
    region_len_[2]      = align_up(max_env_len[2], kSectorSize);
    slot_bytes_         = align_up(region_off_[2] + region_len_[2], kSectorSize);
    total_expert_bytes_ = sum_bytes;

    return slot_bytes_ > 0;
}

bool ExpertIndex::attach_sidecar(const char* sidecar_path, bool try_direct_io,
                                 uint64_t expected_model_hash, uint64_t expected_quant_hash) noexcept {
    close_sidecar();
    if (!sidecar_path || !sidecar_path[0] || !entries_ || n_experts_ == 0) return false;

    if (!pal::file_open(sidecar_path, false, try_direct_io, &sidecar_fh_)) {
        return false;
    }

    BitplaneFileHeader hdr{};
    if (!pal::file_pread_sync(&sidecar_fh_, &hdr, sizeof(hdr), 0, false) ||
        std::memcmp(hdr.magic, "MOKSHABP", 8) != 0 || hdr.version != kBpVersion ||
        hdr.model_hash != expected_model_hash || hdr.quant_hash != expected_quant_hash ||
        hdr.n_layers != n_layers_ || hdr.n_experts != n_experts_ || hdr.slot_bytes == 0) {
        close_sidecar();
        return false;
    }

    // Header metadata is not a commitment over contents: verify the payload too.
    if (!verify_sidecar_payload_sha256(sidecar_fh_, hdr, nullptr)) {
        close_sidecar();
        return false;
    }

    const size_t n_entries = static_cast<size_t>(n_layers_) * n_experts_;
    const size_t desc_sz   = align_up(n_entries * sizeof(BitplaneEntryDesc), kSectorSize);
    auto* descs = static_cast<BitplaneEntryDesc*>(pal::vm_alloc(desc_sz));
    if (!descs) {
        close_sidecar();
        return false;
    }

    if (!pal::file_pread_sync(&sidecar_fh_, descs, n_entries * sizeof(BitplaneEntryDesc),
                              sizeof(BitplaneFileHeader), false)) {
        pal::vm_free(descs, desc_sz);
        close_sidecar();
        return false;
    }

    bool valid = true;
    for (size_t i = 0; i < n_entries; ++i) {
        ExpertEntry& ent            = entries_[i];
        const BitplaneEntryDesc& de = descs[i];
        const bool is_moe_entry     = (ent.slices[1].byte_len > 0);
        if (!is_moe_entry) {
            ent.bp_offset       = 0;
            ent.bp_plane0_bytes = 0;
            ent.bp_slot_bytes   = 0;
            ent.bp_two_plane    = false;
            continue;
        }
        if (de.gate_bytes != ent.slices[0].byte_len ||
            de.up_bytes != ent.slices[1].byte_len ||
            de.down_bytes != ent.slices[2].byte_len ||
            de.slot_bytes == 0 || de.plane0_bytes == 0 || de.plane0_bytes > de.slot_bytes ||
            de.slot_bytes > hdr.slot_bytes ||
            de.abs_offset > sidecar_fh_.file_size ||
            de.slot_bytes > sidecar_fh_.file_size - de.abs_offset) {
            valid = false;
            break;
        }
        ent.bp_offset       = de.abs_offset;
        ent.bp_plane0_bytes = de.plane0_bytes;
        ent.bp_slot_bytes   = de.slot_bytes;
        ent.bp_two_plane    = ((de.entry_flags & 1u) != 0);
    }
    pal::vm_free(descs, desc_sz);

    if (!valid) {
        close_sidecar();
        return false;
    }

    sidecar_two_plane_    = ((hdr.flags & 1u) != 0);
    sidecar_slot_bytes_   = static_cast<size_t>(hdr.slot_bytes);
    sidecar_plane0_bytes_ = static_cast<size_t>(hdr.plane0_bytes);
    sidecar_active_       = true;
    return true;
}

void ExpertIndex::close_sidecar() noexcept {
    if (sidecar_fh_.os_fd != -1 || sidecar_fh_.mapped_base != nullptr) {
        pal::file_close(&sidecar_fh_);
    }
    sidecar_active_       = false;
    sidecar_two_plane_    = false;
    sidecar_slot_bytes_   = 0;
    sidecar_plane0_bytes_ = 0;
}

} // namespace moksha
