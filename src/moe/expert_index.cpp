#include "src/moe/expert_index.h"
#include <cstdio>

namespace moksha {

bool ExpertIndex::init(const GgufReader& gguf, const ModelHParams& hp, StaticArena& arena) noexcept {
    if (!hp.is_moe()) return true;
    n_layers_  = hp.n_layers;
    n_experts_ = hp.n_experts;
    has_gate_  = (hp.act_kind != ActKind::RELU2);

    const size_t total_entries = static_cast<size_t>(n_layers_) * n_experts_;
    entries_ = arena.alloc_array<ExpertEntry>(total_entries);
    if (!entries_) return false;

    size_t max_len[3] = {0, 0, 0};
    uint64_t sum_bytes = 0;
    char tname[96];

    for (uint32_t l = 0; l < n_layers_; ++l) {
        if (!hp.layer_is_moe(l)) continue;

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

        for (uint32_t e = 0; e < n_experts_; ++e) {
            ExpertEntry& ent  = entries_[static_cast<size_t>(l) * n_experts_ + e];
            ent.pinned_layer0 = (l == hp.n_dense_lead_layers);

            if (packed_3d) {
                if (has_gate_) {
                    const uint32_t gb = static_cast<uint32_t>(tg_3d->byte_size / n_experts_);
                    ent.slices[0]     = {tg_3d->abs_offset + static_cast<uint64_t>(e) * gb, gb, tg_3d->type};
                }
                const uint32_t ub = static_cast<uint32_t>(tu_3d->byte_size / n_experts_);
                const uint32_t db = static_cast<uint32_t>(td_3d->byte_size / n_experts_);
                ent.slices[1]     = {tu_3d->abs_offset + static_cast<uint64_t>(e) * ub, ub, tu_3d->type};
                ent.slices[2]     = {td_3d->abs_offset + static_cast<uint64_t>(e) * db, db, td_3d->type};
            } else {
                if (has_gate_) {
                    std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate.%u.weight", l, e);
                    const GgufTensorInfo* tg = gguf.find_tensor(tname);
                    if (!tg) return false;
                    ent.slices[0] = {tg->abs_offset, static_cast<uint32_t>(tg->byte_size), tg->type};
                }
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up.%u.weight", l, e);
                const GgufTensorInfo* tu = gguf.find_tensor(tname);
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down.%u.weight", l, e);
                const GgufTensorInfo* td = gguf.find_tensor(tname);
                if (!tu || !td) return false;
                ent.slices[1] = {tu->abs_offset, static_cast<uint32_t>(tu->byte_size), tu->type};
                ent.slices[2] = {td->abs_offset, static_cast<uint32_t>(td->byte_size), td->type};
            }

            for (int s = 0; s < 3; ++s) {
                if (ent.slices[s].byte_len > max_len[s]) max_len[s] = ent.slices[s].byte_len;
                sum_bytes += ent.slices[s].byte_len;
            }
        }
    }

    region_off_[0] = 0;
    region_len_[0] = align_up(max_len[0], kCacheLine);
    region_off_[1] = region_off_[0] + region_len_[0];
    region_len_[1] = align_up(max_len[1], kCacheLine);
    region_off_[2] = region_off_[1] + region_len_[1];
    region_len_[2] = align_up(max_len[2], kCacheLine);
    slot_bytes_    = align_up(region_off_[2] + region_len_[2], kSectorSize);
    total_expert_bytes_ = sum_bytes;

    return slot_bytes_ > 0;
}

} // namespace moksha
