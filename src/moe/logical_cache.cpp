#include "src/moe/logical_cache.h"
#include <cmath>

namespace moksha {

bool LogicalCache::init(const ModelHParams& hp, uint32_t n_logical_per_layer, float beta,
                        StaticArena& arena) noexcept {
    if (!hp.is_moe()) return true;
    n_layers_       = hp.n_layers + hp.nextn_predict_layers;
    n_experts_      = hp.n_experts;
    n_null_experts_ = hp.n_null_experts;
    top_k_          = hp.n_experts_used;
    n_logical_      = n_logical_per_layer ? n_logical_per_layer : (top_k_ * 2);
    if (n_logical_ < top_k_) n_logical_ = top_k_;
    if (n_logical_ > n_experts_) n_logical_ = n_experts_;
    beta_           = beta;
    weight_scale_   = hp.router_weight_scale;
    prob_threshold_ = hp.router_prob_threshold;
    top_p_          = hp.router_top_p;
    norm_topk_      = hp.router_norm_topk;
    router_func_    = hp.router_func;
    n_groups_       = hp.n_expert_groups ? hp.n_expert_groups : 1u;
    topk_group_     = hp.topk_group ? hp.topk_group : n_groups_;
    if (n_groups_ > kMaxGroups || (n_experts_ % n_groups_) != 0) {
        n_groups_   = 1;
        topk_group_ = 1;
    }

    const size_t total = static_cast<size_t>(n_layers_) * n_logical_;
    res_ids_    = arena.alloc_array<uint16_t>(total);
    res_stamp_  = arena.alloc_array<uint64_t>(total);
    snap_ids_   = arena.alloc_array<uint16_t>(total);
    snap_stamp_ = arena.alloc_array<uint64_t>(total);
    if (!res_ids_ || !res_stamp_ || !snap_ids_ || !snap_stamp_) return false;

    reset();
    return true;
}

void LogicalCache::reset() noexcept {
    if (!res_ids_ || !res_stamp_) return;
    const size_t total = static_cast<size_t>(n_layers_) * n_logical_;
    for (size_t i = 0; i < total; ++i) {
        res_ids_[i]   = 0xFFFFu;
        res_stamp_[i] = 0;
    }
    logical_tick_ = 1;
    save_snapshot();
}

void LogicalCache::save_snapshot() noexcept {
    if (!res_ids_ || !snap_ids_) return;
    const size_t total = static_cast<size_t>(n_layers_) * n_logical_;
    std::memcpy(snap_ids_, res_ids_, total * sizeof(uint16_t));
    std::memcpy(snap_stamp_, res_stamp_, total * sizeof(uint64_t));
    snap_tick_ = logical_tick_;
}

void LogicalCache::restore_snapshot() noexcept {
    if (!res_ids_ || !snap_ids_) return;
    const size_t total = static_cast<size_t>(n_layers_) * n_logical_;
    std::memcpy(res_ids_, snap_ids_, total * sizeof(uint16_t));
    std::memcpy(res_stamp_, snap_stamp_, total * sizeof(uint64_t));
    logical_tick_ = snap_tick_;
}

bool LogicalCache::is_in_logical(uint32_t layer, uint32_t expert_id) const noexcept {
    if (!res_ids_ || layer >= n_layers_ || expert_id >= n_experts_) return false;
    const uint16_t* row = res_ids_ + static_cast<size_t>(layer) * n_logical_;
    for (uint32_t i = 0; i < n_logical_; ++i) {
        if (row[i] == static_cast<uint16_t>(expert_id)) return true;
    }
    return false;
}

void LogicalCache::touch_or_insert(uint32_t layer, uint32_t expert_id) noexcept {
    if (expert_id >= n_experts_) return; // Never pollute L with FLINT null experts!
    uint16_t* row_id = res_ids_ + static_cast<size_t>(layer) * n_logical_;
    uint64_t* row_ts = res_stamp_ + static_cast<size_t>(layer) * n_logical_;

    for (uint32_t i = 0; i < n_logical_; ++i) {
        if (row_id[i] == static_cast<uint16_t>(expert_id)) {
            row_ts[i] = ++logical_tick_;
            return;
        }
    }

    uint32_t victim = 0;
    for (uint32_t i = 1; i < n_logical_; ++i) {
        if (row_ts[i] < row_ts[victim]) {
            victim = i;
        }
    }
    row_id[victim] = static_cast<uint16_t>(expert_id);
    row_ts[victim] = ++logical_tick_;
}

uint32_t LogicalCache::route_and_update(uint32_t layer, uint32_t seq_pos, uint32_t gen_step,
                                        const float* raw_gate_logits, const float* router_bias,
                                        SelectedExpert* out_selected,
                                        bool freeze_state, uint64_t* io_logical_hits,
                                        uint64_t* io_logical_lookups) noexcept {
    const uint32_t n_total = n_experts_ + n_null_experts_;
    MOKSHA_ASSERT(n_total <= kMaxExperts && top_k_ <= kMaxTopK, "MoE dims exceed stack limits");

    // SafeStart Warmup: zero PSR bonus in attention-sink prefix [0..15] and first 8 generated steps!
    const float active_beta = (!freeze_state && seq_pos >= 16 && gen_step >= 8) ? beta_ : 0.0f;

    float base_probs[kMaxExperts]; // Unbiased combination weights (DeepSeek V3/V4 contract!)
    float sel_scores[kMaxExperts]; // Selection scores = base_probs + router_bias + active_beta * 1_{e in L}

    if (router_func_ == RouterFunc::SIGMOID) {
        for (uint32_t e = 0; e < n_total; ++e) {
            const float p  = 1.0f / (1.0f + std::exp(-raw_gate_logits[e]));
            base_probs[e]  = p;
            float sc       = p;
            if (router_bias && e < n_experts_) sc += router_bias[e];
            if (active_beta != 0.0f && e < n_experts_ && is_in_logical(layer, e)) {
                sc += active_beta;
            }
            sel_scores[e] = sc;
        }
    } else {
        float max_l = raw_gate_logits[0];
        for (uint32_t e = 1; e < n_total; ++e) {
            if (raw_gate_logits[e] > max_l) max_l = raw_gate_logits[e];
        }
        float sum_exp = 0.0f;
        for (uint32_t e = 0; e < n_total; ++e) {
            base_probs[e] = std::exp(raw_gate_logits[e] - max_l);
            sum_exp += base_probs[e];
        }
        const float inv_sum = 1.0f / (sum_exp + 1e-12f);
        for (uint32_t e = 0; e < n_total; ++e) {
            base_probs[e] *= inv_sum;
            float sc = base_probs[e];
            if (router_bias && e < n_experts_) sc += router_bias[e];
            if (active_beta != 0.0f && e < n_experts_ && is_in_logical(layer, e)) {
                sc += active_beta;
            }
            sel_scores[e] = sc;
        }
    }

    // DeepSeek V3 / V4 / V4.1 Group-Limited Top-K Routing:
    // Score each expert group by sum of top-2 selection scores in that group (or top-1 if router_bias==nullptr),
    // and retain only experts belonging to the top `topk_group_` groups!
    bool group_allowed[kMaxGroups];
    for (uint32_t g = 0; g < n_groups_; ++g) group_allowed[g] = true;

    if (n_groups_ > 1 && topk_group_ < n_groups_ && n_null_experts_ == 0) {
        const uint32_t per_group = n_experts_ / n_groups_;
        float g_scores[kMaxGroups];
        for (uint32_t g = 0; g < n_groups_; ++g) {
            group_allowed[g] = false;
            float best1 = -1e30f, best2 = -1e30f;
            for (uint32_t j = 0; j < per_group; ++j) {
                const float v = sel_scores[g * per_group + j];
                if (v > best1) { best2 = best1; best1 = v; }
                else if (v > best2) { best2 = v; }
            }
            g_scores[g] = (router_bias && per_group >= 2) ? (best1 + best2) : best1;
        }
        for (uint32_t k = 0; k < topk_group_; ++k) {
            uint32_t best_g = 0xFFFFFFFFu;
            float    best_v = -1e30f;
            for (uint32_t g = 0; g < n_groups_; ++g) {
                if (!group_allowed[g] && g_scores[g] > best_v) {
                    best_v = g_scores[g];
                    best_g = g;
                }
            }
            if (best_g < n_groups_) group_allowed[best_g] = true;
        }
        for (uint32_t e = 0; e < n_experts_; ++e) {
            if (!group_allowed[e / per_group]) {
                sel_scores[e] = -1e30f;
            }
        }
    }

    // Deterministic Top-K selection by sel_scores (canonical tie-break: lowest expert_id wins!)
    bool picked[kMaxExperts] = {};
    uint32_t raw_ids[kMaxTopK];
    float    raw_wts[kMaxTopK];
    float    sum_w = 0.0f;

    for (uint32_t k = 0; k < top_k_; ++k) {
        uint32_t best_e = 0;
        float    best_s = -1e30f;
        for (uint32_t e = 0; e < n_total; ++e) {
            if (!picked[e] && sel_scores[e] > best_s) {
                best_s = sel_scores[e];
                best_e = e;
            }
        }
        picked[best_e] = true;
        raw_ids[k]     = best_e;
        raw_wts[k]     = base_probs[best_e]; // Unbiased combination weight!
        sum_w += raw_wts[k];
    }

    // Normalize across selected Top-K (including null experts so null mass absorbs low-confidence energy!)
    const float norm_mul = (norm_topk_ && sum_w > 0.0f) ? (weight_scale_ / sum_w) : weight_scale_;
    for (uint32_t k = 0; k < top_k_; ++k) {
        raw_wts[k] *= norm_mul;
    }

    // FLINT MoE Adaptive Variable-K Filtering:
    //   1. Null experts (raw_ids[k] >= n_experts_) contribute 0 compute & 0 I/O!
    //   2. Confidence threshold: drop secondary slots k >= 1 with base_probs < prob_threshold_
    //   3. Nucleus top_p routing: once cumulative normalized weight >= top_p_, skip remaining tail experts!
    uint32_t active_real = 0;
    float    cum_mass    = 0.0f;
    for (uint32_t k = 0; k < top_k_; ++k) {
        const uint32_t eid = raw_ids[k];
        const float    wt  = raw_wts[k];

        if (eid >= n_experts_) {
            cum_mass += wt;
            continue; // Null sink expert!
        }
        if (k > 0 && prob_threshold_ > 0.0f && base_probs[eid] < prob_threshold_) {
            continue;
        }
        if (k > 0 && top_p_ < 0.9999f && cum_mass >= top_p_ * weight_scale_) {
            continue;
        }

        out_selected[active_real].expert_id = eid;
        out_selected[active_real].weight    = wt;
        active_real++;
        cum_mass += wt;
    }

    // Update LogicalCache L & telemetry on active real experts
    for (uint32_t i = 0; i < active_real; ++i) {
        const uint32_t eid = out_selected[i].expert_id;
        if (io_logical_lookups) (*io_logical_lookups)++;
        if (is_in_logical(layer, eid)) {
            if (io_logical_hits) (*io_logical_hits)++;
        }
        if (!freeze_state) {
            touch_or_insert(layer, eid);
        }
    }

    // INV-7: Sort active real experts ascending by expert_id for canonical FP32 reduction!
    for (uint32_t i = 1; i < active_real; ++i) {
        const SelectedExpert key = out_selected[i];
        int32_t j = static_cast<int32_t>(i) - 1;
        while (j >= 0 && out_selected[j].expert_id > key.expert_id) {
            out_selected[j + 1] = out_selected[j];
            --j;
        }
        out_selected[j + 1] = key;
    }

    // Pad unused adaptive-K slots with deterministic {kNullExpertId, 0.0f}
    for (uint32_t i = active_real; i < top_k_; ++i) {
        out_selected[i].expert_id = kNullExpertId;
        out_selected[i].weight    = 0.0f;
    }

    return active_real;
}

void LogicalCache::admit_lookahead(uint32_t target_layer, const uint32_t* pred_experts,
                                   uint32_t count) noexcept {
    if (!res_ids_ || target_layer >= n_layers_) return;
    for (uint32_t i = 0; i < count; ++i) {
        if (pred_experts[i] < n_experts_) {
            touch_or_insert(target_layer, pred_experts[i]);
        }
    }
}

} // namespace moksha
