#include "src/moe/moe_exec.h"

namespace moksha {

namespace {

constexpr uint32_t kRowTile = 64;

struct FlatGateUpCtx {
    const ModelHParams* hp;
    const KernelTable*  kernels;
    const ExpertPtrs*   ptrs;
    const float*        x_norm;
    const block_q8_K*   x_q8k;
    const block_q8_0*   x_q80;
    uint64_t            x_zero_mask;
    uint32_t            tiles_per_exp;
    float*              gate_buf;
    float*              up_buf;
    float*              mid_buf;
};

void flat_gate_up_worker(uint32_t tile_idx, uint32_t /*thread_idx*/, void* raw) noexcept {
    auto* c = static_cast<FlatGateUpCtx*>(raw);
    const uint32_t r_idx   = tile_idx / c->tiles_per_exp;
    const uint32_t sub_t   = tile_idx % c->tiles_per_exp;
    const size_t   row0    = static_cast<size_t>(sub_t) * kRowTile;
    const size_t   n_ff    = c->hp->n_ff_exp;
    const size_t   d_model = c->hp->d_model;
    const size_t   nrows   = (row0 + kRowTile <= n_ff) ? kRowTile : (n_ff - row0);

    const ExpertPtrs& ep = c->ptrs[r_idx];
    float* g_out = c->gate_buf + static_cast<size_t>(r_idx) * n_ff + row0;
    float* u_out = c->up_buf   + static_cast<size_t>(r_idx) * n_ff + row0;
    float* m_out = c->mid_buf  + static_cast<size_t>(r_idx) * n_ff + row0;

    if (ep.gate) {
        const auto* gw = static_cast<const uint8_t*>(ep.gate) + row0 * ggml_row_bytes(ep.gate_type, d_model);
        c->kernels->gemv_rows(ep.gate_type, gw, c->x_norm, c->x_q8k, c->x_q80,
                              g_out, nrows, d_model, c->x_zero_mask, ep.is_cold_transient);
    }
    const auto* uw = static_cast<const uint8_t*>(ep.up) + row0 * ggml_row_bytes(ep.up_type, d_model);
    c->kernels->gemv_rows(ep.up_type, uw, c->x_norm, c->x_q8k, c->x_q80,
                          u_out, nrows, d_model, c->x_zero_mask, ep.is_cold_transient);

    // Fused in-cache activation (SwiGLU / ReLU2 / GELU) right while g_out & u_out sit in L1D!
    c->kernels->act_fused(c->hp->act_kind, g_out, u_out, m_out, nrows);
}

struct FlatDownCtx {
    const ModelHParams* hp;
    const KernelTable*  kernels;
    const ExpertPtrs*   ptrs;
    const float*        mid_buf;
    const block_q8_K*   mid_q8k;
    const block_q8_0*   mid_q80;
    const uint64_t*     mid_zero_masks;
    uint32_t            tiles_per_exp;
    float*              down_buf;
};

void flat_down_worker(uint32_t tile_idx, uint32_t /*thread_idx*/, void* raw) noexcept {
    auto* c = static_cast<FlatDownCtx*>(raw);
    const uint32_t r_idx   = tile_idx / c->tiles_per_exp;
    const uint32_t sub_t   = tile_idx % c->tiles_per_exp;
    const size_t   row0    = static_cast<size_t>(sub_t) * kRowTile;
    const size_t   n_ff    = c->hp->n_ff_exp;
    const size_t   d_model = c->hp->d_model;
    const size_t   nrows   = (row0 + kRowTile <= d_model) ? kRowTile : (d_model - row0);

    const ExpertPtrs& ep  = c->ptrs[r_idx];
    const auto*       dw  = static_cast<const uint8_t*>(ep.down) + row0 * ggml_row_bytes(ep.down_type, n_ff);
    const float*      mf  = c->mid_buf + static_cast<size_t>(r_idx) * n_ff;
    const block_q8_K* mqk = (n_ff % 256 == 0) ? (c->mid_q8k + static_cast<size_t>(r_idx) * (n_ff / 256)) : nullptr;
    const block_q8_0* mq0 = (n_ff % 32 == 0)  ? (c->mid_q80 + static_cast<size_t>(r_idx) * (n_ff / 32))  : nullptr;
    float*            out = c->down_buf + static_cast<size_t>(r_idx) * d_model + row0;

    c->kernels->gemv_rows(ep.down_type, dw, mf, mqk, mq0, out, nrows, n_ff,
                          c->mid_zero_masks[r_idx], ep.is_cold_transient);
}

} // namespace

void execute_moe_decode_token(uint32_t layer, const ModelHParams& hp, const KernelTable& kernels,
                              ThreadPool& pool, PhysicalStore& pstore,
                              const SelectedExpert* selected_sorted,
                              const float* x_norm, MoeWorkspace& ws, float* y_accum,
                              uint64_t* io_hits, uint64_t* io_misses,
                              uint64_t* io_cold_bytes, double* io_stall_ms) noexcept {
    const uint32_t top_k   = hp.n_experts_used;
    const size_t   d_model = hp.d_model;
    const size_t   n_ff    = hp.n_ff_exp;

    uint32_t exp_ids[LogicalCache::kMaxTopK];
    ExpertPtrs ptrs[LogicalCache::kMaxTopK];
    for (uint32_t k = 0; k < top_k; ++k) {
        exp_ids[k] = selected_sorted[k].expert_id;
    }

    // 1. Quantize x_norm ONCE per layer before dispatching across all selected experts
    uint64_t x_zmask = 0;
    if (d_model % 256 == 0) {
        kernels.quantize_q8_K(x_norm, ws.x_q8k, d_model, &x_zmask, nullptr);
    }
    if (d_model % 32 == 0) {
        uint64_t z0 = 0;
        kernels.quantize_q8_0(x_norm, ws.x_q80, d_model, &z0);
        if (d_model % 256 != 0) x_zmask = z0;
    }

    // 2. Acquire all selected experts from Dual-Regime PhysicalStore P
    pstore.acquire_layer_experts(layer, exp_ids, top_k, true, ptrs,
                                 io_hits, io_misses, io_cold_bytes, io_stall_ms);

    // 3. Flat (expert, 64-row_tile) Gate + Up + SwiGLU/ReLU2 SIMD dispatch
    const uint32_t gu_tiles_per_exp = static_cast<uint32_t>((n_ff + kRowTile - 1) / kRowTile);
    FlatGateUpCtx gu_ctx{
        &hp, &kernels, ptrs, x_norm, ws.x_q8k, ws.x_q80, x_zmask,
        gu_tiles_per_exp, ws.exp_gate, ws.exp_up, ws.exp_mid
    };
    pool.parallel_for_tiles(top_k * gu_tiles_per_exp, &flat_gate_up_worker, &gu_ctx);

    // 4. Quantize each expert's intermediate activation mid -> Q8 (+ Track A exact_zero_mask!)
    uint64_t mid_zmasks[LogicalCache::kMaxTopK] = {};
    for (uint32_t r = 0; r < top_k; ++r) {
        const float* mf = ws.exp_mid + static_cast<size_t>(r) * n_ff;
        if (n_ff % 256 == 0) {
            kernels.quantize_q8_K(mf, ws.exp_mid_q8k + static_cast<size_t>(r) * (n_ff / 256),
                                  n_ff, &mid_zmasks[r], nullptr);
        }
        if (n_ff % 32 == 0) {
            uint64_t z0 = 0;
            kernels.quantize_q8_0(mf, ws.exp_mid_q80 + static_cast<size_t>(r) * (n_ff / 32),
                                  n_ff, &z0);
            if (n_ff % 256 != 0) mid_zmasks[r] = z0;
        }
    }

    // 5. Flat (expert, 64-row_tile) Down projection SIMD dispatch
    const uint32_t dn_tiles_per_exp = static_cast<uint32_t>((d_model + kRowTile - 1) / kRowTile);
    FlatDownCtx dn_ctx{
        &hp, &kernels, ptrs, ws.exp_mid, ws.exp_mid_q8k, ws.exp_mid_q80,
        mid_zmasks, dn_tiles_per_exp, ws.exp_down
    };
    pool.parallel_for_tiles(top_k * dn_tiles_per_exp, &flat_down_worker, &dn_ctx);

    pstore.release_layer_leases(layer, exp_ids, top_k);

    // 6. INV-7 Canonical Deterministic Reduction: selected_sorted is strictly ordered
    //    ascending by expert_id, so floating-point addition order is 100% invariant!
    for (uint32_t r = 0; r < top_k; ++r) {
        const float w   = selected_sorted[r].weight;
        const float* dy = ws.exp_down + static_cast<size_t>(r) * d_model;
        for (size_t i = 0; i < d_model; ++i) {
            y_accum[i] += w * dy[i];
        }
    }
}

void execute_moe_prefill_layer_major(uint32_t layer, uint32_t n_tokens,
                                     const ModelHParams& hp, const KernelTable& kernels,
                                     ThreadPool& pool, PhysicalStore& pstore,
                                     const SelectedExpert* token_routes,
                                     const float* x_norm_batch,
                                     MoeWorkspace& ws, float* y_accum_batch,
                                     bool policy_votes,
                                     uint64_t* io_hits, uint64_t* io_misses,
                                     uint64_t* io_cold_bytes, double* io_stall_ms) noexcept {
    const uint32_t top_k   = hp.n_experts_used;
    const size_t   d_model = hp.d_model;
    const size_t   n_ff    = hp.n_ff_exp;

    // Pre-quantize all N token activations once before sweeping experts
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float* xt = x_norm_batch + static_cast<size_t>(t) * d_model;
        if (d_model % 256 == 0) {
            kernels.quantize_q8_K(xt, ws.x_q8k + static_cast<size_t>(t) * (d_model / 256),
                                  d_model, nullptr, nullptr);
        }
        if (d_model % 32 == 0) {
            kernels.quantize_q8_0(xt, ws.x_q80 + static_cast<size_t>(t) * (d_model / 32),
                                  d_model, nullptr);
        }
    }

    // Layer-Major Expert Sweep in ascending expert_id order [0 .. n_experts-1]:
    //   1) Loads each needed expert AT MOST ONCE across all N prompt tokens!
    //   2) Accumulates into y_accum_batch[t] in strictly ascending expert_id order,
    //      preserving bit-exact INV-7 parity with token-by-token reduction!
    for (uint32_t e = 0; e < hp.n_experts; ++e) {
        // Check if any token in [0 .. n_tokens) routed to expert e
        bool any_routed = false;
        for (uint32_t t = 0; t < n_tokens && !any_routed; ++t) {
            const SelectedExpert* sr = token_routes + static_cast<size_t>(t) * top_k;
            for (uint32_t k = 0; k < top_k; ++k) {
                if (sr[k].expert_id == e) {
                    any_routed = true;
                    break;
                }
            }
        }
        if (!any_routed) continue;

        ExpertPtrs ep{};
        pstore.acquire_layer_experts(layer, &e, 1, policy_votes, &ep,
                                     io_hits, io_misses, io_cold_bytes, io_stall_ms);

        for (uint32_t t = 0; t < n_tokens; ++t) {
            const SelectedExpert* sr = token_routes + static_cast<size_t>(t) * top_k;
            float weight = 0.0f;
            bool matched = false;
            for (uint32_t k = 0; k < top_k; ++k) {
                if (sr[k].expert_id == e) {
                    weight  = sr[k].weight;
                    matched = true;
                    break;
                }
            }
            if (!matched) continue;

            const float* xt = x_norm_batch + static_cast<size_t>(t) * d_model;
            const block_q8_K* xqk = (d_model % 256 == 0) ? (ws.x_q8k + static_cast<size_t>(t) * (d_model / 256)) : nullptr;
            const block_q8_0* xq0 = (d_model % 32 == 0)  ? (ws.x_q80 + static_cast<size_t>(t) * (d_model / 32))  : nullptr;

            const uint32_t gu_tiles = static_cast<uint32_t>((n_ff + kRowTile - 1) / kRowTile);
            FlatGateUpCtx gu_ctx{
                &hp, &kernels, &ep, xt, xqk, xq0, 0ULL,
                gu_tiles, ws.exp_gate, ws.exp_up, ws.exp_mid
            };
            pool.parallel_for_tiles(gu_tiles, &flat_gate_up_worker, &gu_ctx);

            uint64_t mid_zmask = 0;
            if (n_ff % 256 == 0) {
                kernels.quantize_q8_K(ws.exp_mid, ws.exp_mid_q8k, n_ff, &mid_zmask, nullptr);
            }
            if (n_ff % 32 == 0) {
                uint64_t z0 = 0;
                kernels.quantize_q8_0(ws.exp_mid, ws.exp_mid_q80, n_ff, &z0);
                if (n_ff % 256 != 0) mid_zmask = z0;
            }

            const uint32_t dn_tiles = static_cast<uint32_t>((d_model + kRowTile - 1) / kRowTile);
            FlatDownCtx dn_ctx{
                &hp, &kernels, &ep, ws.exp_mid, ws.exp_mid_q8k, ws.exp_mid_q80,
                &mid_zmask, dn_tiles, ws.exp_down
            };
            pool.parallel_for_tiles(dn_tiles, &flat_down_worker, &dn_ctx);

            float* yt = y_accum_batch + static_cast<size_t>(t) * d_model;
            for (size_t i = 0; i < d_model; ++i) {
                yt[i] += weight * ws.exp_down[i];
            }
        }

        pstore.release_layer_leases(layer, &e, 1);
    }
}

} // namespace moksha
