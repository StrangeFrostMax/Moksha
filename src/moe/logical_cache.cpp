#include "src/moe/logical_cache.h"
#include <cmath>

namespace moksha {

bool LogicalCache::init(const ModelHParams& hp, uint32_t n_logical_per_layer, float beta,
                        StaticArena& arena) noexcept {
    if (!hp.is_moe()) return true;
    n_layers_     = hp.n_layers;
    n_experts_    = hp.n_experts;
    top_k_        = hp.n_experts_used;
    beta_         = beta;
    weight_scale_ = hp.router_weight_scale;
    norm_topk_    = hp.router_norm_topk;
    router_func_  = hp.router_func;

    if (n_logical_per_layer == 0) {
        n_logical_per_layer = top_k_ * 2;
    }
    if (n_logical_per_layer > n_experts_) {
        n_logical_per_layer = n_experts_;
    }
    n_logical_ = n_logical_per_layer;

    const size_t total = static_cast<size_t>(n_layers_) * n_logical_;
    res_ids_   = arena.alloc_array<uint16_t>(total);
    res_stamp_ = arena.alloc_array<uint64_t>(total);
    if (!res_ids_ || !res_stamp_) return false;

    reset();
    return true;
}

void LogicalCache::reset() noexcept {
    if (!res_ids_ || n_logical_ == 0) return;
    logical_tick_ = 1;
    for (uint32_t l = 0; l < n_layers_; ++l) {
        for (uint32_t s = 0; s < n_logical_; ++s) {
            // Seed deterministic initial logical set with lowest expert IDs [0 .. n_logical-1]
            res_ids_[static_cast<size_t>(l) * n_logical_ + s]   = static_cast<uint16_t>(s);
            res_stamp_[static_cast<size_t>(l) * n_logical_ + s] = s + 1;
        }
    }
    logical_tick_ = n_logical_ + 2;
}

bool LogicalCache::is_in_logical(uint32_t layer, uint32_t expert_id) const noexcept {
    if (!res_ids_ || layer >= n_layers_) return false;
    const uint16_t* row = res_ids_ + static_cast<size_t>(layer) * n_logical_;
    for (uint32_t s = 0; s < n_logical_; ++s) {
        if (row[s] == expert_id) return true;
    }
    return false;
}

void LogicalCache::touch_or_insert(uint32_t layer, uint32_t expert_id) noexcept {
    uint16_t* ids = res_ids_ + static_cast<size_t>(layer) * n_logical_;
    uint64_t* ts  = res_stamp_ + static_cast<size_t>(layer) * n_logical_;

    for (uint32_t s = 0; s < n_logical_; ++s) {
        if (ids[s] == expert_id) {
            ts[s] = ++logical_tick_;
            return;
        }
    }
    // Evict deterministic LRU entry (tie-broken by highest expert_id)
    uint32_t victim = 0;
    for (uint32_t s = 1; s < n_logical_; ++s) {
        if (ts[s] < ts[victim] || (ts[s] == ts[victim] && ids[s] > ids[victim])) {
            victim = s;
        }
    }
    ids[victim] = static_cast<uint16_t>(expert_id);
    ts[victim]  = ++logical_tick_;
}

void LogicalCache::route_and_update(uint32_t layer, uint32_t seq_pos, uint32_t gen_step,
                                    const float* raw_gate_logits, SelectedExpert* out_selected,
                                    bool freeze_state, uint64_t* io_logical_hits,
                                    uint64_t* io_logical_lookups) noexcept {
    float probs[512];
    float steered[512];
    MOKSHA_ASSERT(n_experts_ <= 512, "n_experts exceeds stack buffer 512");

    // SafeStart & Task-Interface Protection (arXiv:2611.06147, 2610.22454):
    // Force exact unbiased routing (eff_beta = 0) on sink prefix [0..64) and first 8 decode steps!
    const float eff_beta = (seq_pos < 64 || gen_step < 8) ? 0.0f : beta_;

    if (router_func_ == RouterFunc::SIGMOID) {
        for (uint32_t e = 0; e < n_experts_; ++e) {
            probs[e]   = 1.0f / (1.0f + std::exp(-raw_gate_logits[e]));
            steered[e] = probs[e] + (is_in_logical(layer, e) ? eff_beta : 0.0f);
        }
    } else {
        float max_l = raw_gate_logits[0];
        for (uint32_t e = 1; e < n_experts_; ++e) {
            if (raw_gate_logits[e] > max_l) max_l = raw_gate_logits[e];
        }
        float sum_exp = 0.0f;
        for (uint32_t e = 0; e < n_experts_; ++e) {
            probs[e] = std::exp(raw_gate_logits[e] - max_l);
            sum_exp += probs[e];
        }
        const float inv_sum = 1.0f / sum_exp;
        for (uint32_t e = 0; e < n_experts_; ++e) {
            probs[e] *= inv_sum;
            steered[e] = probs[e] + (is_in_logical(layer, e) ? eff_beta : 0.0f);
        }
    }

    // Deterministic top_k selection (tie-broken strictly by lower expert_id)
    bool chosen[512] = {};
    float w_sum = 0.0f;
    for (uint32_t k = 0; k < top_k_; ++k) {
        uint32_t best_e = 0xFFFFFFFFu;
        float best_s    = -1e30f;
        for (uint32_t e = 0; e < n_experts_; ++e) {
            if (chosen[e]) continue;
            if (steered[e] > best_s) {
                best_s = steered[e];
                best_e = e;
            }
        }
        chosen[best_e]         = true;
        out_selected[k].expert_id = best_e;
        out_selected[k].weight    = probs[best_e]; // Always weight by unsteered true gate probability!
        w_sum += probs[best_e];

        if (io_logical_lookups) (*io_logical_lookups)++;
        if (io_logical_hits && is_in_logical(layer, best_e)) (*io_logical_hits)++;
    }

    if (norm_topk_ && w_sum > 0.0f) {
        const float inv_w = weight_scale_ / w_sum;
        for (uint32_t k = 0; k < top_k_; ++k) out_selected[k].weight *= inv_w;
    } else {
        for (uint32_t k = 0; k < top_k_; ++k) out_selected[k].weight *= weight_scale_;
    }

    // INV-7: Canonical sort ascending by expert_id so FP32 reduction is 100% order-invariant!
    for (uint32_t i = 1; i < top_k_; ++i) {
        const SelectedExpert cur = out_selected[i];
        int32_t j = static_cast<int32_t>(i) - 1;
        while (j >= 0 && out_selected[j].expert_id > cur.expert_id) {
            out_selected[j + 1] = out_selected[j];
            --j;
        }
        out_selected[j + 1] = cur;
    }

    if (!freeze_state) {
        for (uint32_t k = 0; k < top_k_; ++k) {
            touch_or_insert(layer, out_selected[k].expert_id);
        }
    }
}

void LogicalCache::admit_lookahead(uint32_t target_layer, const uint32_t* pred_experts,
                                   uint32_t count) noexcept {
    if (!res_ids_ || target_layer >= n_layers_) return;
    // Admit in reverse rank so rank-0 gets the newest logical timestamp
    for (int32_t i = static_cast<int32_t>(count) - 1; i >= 0; --i) {
        if (pred_experts[i] < n_experts_) {
            touch_or_insert(target_layer, pred_experts[i]);
        }
    }
}

} // namespace moksha
