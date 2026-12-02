#include "src/tokenizer/sampler.h"
#include <algorithm>
#include <cmath>

namespace moksha {

namespace {

void partial_sort_desc(CandToken* arr, uint32_t n, uint32_t k) noexcept {
    if (k > n) k = n;
    // Fast hybrid selection / shell sort for candidate set (no std::sort exceptions/allocs)
    if (k < n && k <= 128) {
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t max_j = i;
            for (uint32_t j = i + 1; j < n; ++j) {
                if (arr[j].val > arr[max_j].val ||
                    (arr[j].val == arr[max_j].val && arr[j].id < arr[max_j].id)) {
                    max_j = j;
                }
            }
            if (max_j != i) {
                const CandToken tmp = arr[i];
                arr[i]              = arr[max_j];
                arr[max_j]          = tmp;
            }
        }
        return;
    }

    for (uint32_t gap = n / 2; gap > 0; gap /= 2) {
        for (uint32_t i = gap; i < n; ++i) {
            const CandToken temp = arr[i];
            uint32_t j = i;
            while (j >= gap && (temp.val > arr[j - gap].val ||
                                (temp.val == arr[j - gap].val && temp.id < arr[j - gap].id))) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = temp;
        }
    }
}

} // namespace

int32_t sample_logits(const float* logits, uint32_t n_vocab, const moksha_sample_params_t& sp,
                      SplitMix64& rng, const int32_t* recent_tokens, uint32_t n_recent,
                      CandToken* cands) noexcept {
    if (n_vocab == 0) return 0;

    const bool has_rep = (sp.repeat_penalty > 0.0f && std::fabs(sp.repeat_penalty - 1.0f) > 1e-6f &&
                          recent_tokens != nullptr && n_recent > 0);
    if (sp.temperature <= 0.0f && !has_rep) {
        return sample_greedy_argmax(logits, n_vocab);
    }

    for (uint32_t i = 0; i < n_vocab; ++i) {
        cands[i].id  = static_cast<int32_t>(i);
        cands[i].val = logits[i];
    }

    if (has_rep) {
        for (uint32_t r = 0; r < n_recent; ++r) {
            const int32_t tid = recent_tokens[r];
            if (tid >= 0 && static_cast<uint32_t>(tid) < n_vocab) {
                float v = logits[tid]; // Idempotent penalty relative to raw logit
                cands[tid].val = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
            }
        }
    }

    if (sp.temperature <= 0.0f) {
        int32_t best_id = cands[0].id;
        float best_val  = cands[0].val;
        for (uint32_t i = 1; i < n_vocab; ++i) {
            if (cands[i].val > best_val) {
                best_val = cands[i].val;
                best_id  = cands[i].id;
            }
        }
        return best_id;
    }

    uint32_t active = n_vocab;
    if (sp.top_k > 0 && sp.top_k < active) {
        partial_sort_desc(cands, active, sp.top_k);
        active = sp.top_k;
    } else {
        partial_sort_desc(cands, active, active);
    }

    const float inv_temp = 1.0f / sp.temperature;
    const float max_l    = cands[0].val * inv_temp;
    float sum_p          = 0.0f;
    for (uint32_t i = 0; i < active; ++i) {
        const float p = std::exp(cands[i].val * inv_temp - max_l);
        cands[i].val  = p;
        sum_p += p;
    }
    const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
    for (uint32_t i = 0; i < active; ++i) cands[i].val *= inv_sum;

    // min_p filter
    if (sp.min_p > 0.0f && active > 1) {
        const float thresh = cands[0].val * sp.min_p;
        uint32_t kept = 1;
        while (kept < active && cands[kept].val >= thresh) kept++;
        active = kept;
    }

    // top_p nucleus filter
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && active > 1) {
        float cum = 0.0f;
        uint32_t kept = 0;
        while (kept < active) {
            cum += cands[kept++].val;
            if (cum >= sp.top_p) break;
        }
        active = kept;
    }

    // XTC (Exclude Top Choices) anti-slop filter
    if (sp.xtc_probability > 0.0f && active > 1 && rng.next_f32_01() < sp.xtc_probability) {
        uint32_t above = 0;
        while (above < active && cands[above].val >= sp.xtc_threshold) above++;
        if (above >= 2) {
            const uint32_t drop = above - 1; // Keep lowest candidate >= threshold
            for (uint32_t i = drop; i < active; ++i) {
                cands[i - drop] = cands[i];
            }
            active -= drop;
        }
    }

    float renorm = 0.0f;
    for (uint32_t i = 0; i < active; ++i) renorm += cands[i].val;
    float draw = rng.next_f32_01() * renorm;
    for (uint32_t i = 0; i < active; ++i) {
        draw -= cands[i].val;
        if (draw <= 0.0f) return cands[i].id;
    }
    return cands[active - 1].id;
}

} // namespace moksha
