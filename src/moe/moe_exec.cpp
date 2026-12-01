#include "src/moe/moe_exec.h"

namespace moksha {

namespace {

constexpr uint32_t kRowTile = 64;

struct DecodeFusedUpCtx {
    const ModelHParams* hp;
    const KernelTable*  kernels;
    const ExpertPtrs*   ptrs;
    const float*        x_f32;
    const block_q8_K*   x_q8k;
    const block_q8_0*   x_q80;
    uint64_t            x_zero_mask;
    float*              exp_mid;
    uint32_t            tiles_per_exp;
};

void decode_fused_up_task(uint32_t flat_tile, uint32_t /*tid*/, void* raw) noexcept {
    auto* c = static_cast<DecodeFusedUpCtx*>(raw);
    const uint32_t k_idx = flat_tile / c->tiles_per_exp;
    const uint32_t r0    = (flat_tile % c->tiles_per_exp) * kRowTile;
    const uint32_t n_ff  = c->hp->n_ff_exp;
    if (r0 >= n_ff) return;
    const uint32_t nr = (r0 + kRowTile <= n_ff) ? kRowTile : (n_ff - r0);

    const ExpertPtrs& ep = c->ptrs[k_idx];
    const uint32_t d_mod = c->hp->d_model;
    float* mid_dst       = c->exp_mid + (static_cast<size_t>(k_idx) * n_ff + r0);

    const size_t up_rb   = ggml_row_bytes(ep.up_type, d_mod);
    const void*  up_sub  = static_cast<const uint8_t*>(ep.up) + static_cast<size_t>(r0) * up_rb;
    const void*  gate_sub = nullptr;
    if (ep.gate) {
        const size_t gate_rb = ggml_row_bytes(ep.gate_type, d_mod);
        gate_sub = static_cast<const uint8_t*>(ep.gate) + static_cast<size_t>(r0) * gate_rb;
    }

    // L1D-resident 16-row micro-tile fusion: Gate + Up + Activation directly into exp_mid!
    // Zero intermediate DRAM writes to exp_gate / exp_up!
    c->kernels->fused_gate_up(*c->kernels, ep.gate_type, gate_sub, ep.up_type, up_sub,
                              c->x_f32, c->x_q8k, c->x_q80, c->hp->act_kind,
                              mid_dst, nr, d_mod, c->x_zero_mask, ep.is_cold_transient);
}

struct DecodeDownCtx {
    const ModelHParams* hp;
    const KernelTable*  kernels;
    const ExpertPtrs*   ptrs;
    const float*        exp_mid;
    const block_q8_K*   exp_mid_q8k;
    const block_q8_0*   exp_mid_q80;
    const uint64_t*     mid_zero_masks;
    float*              exp_down;
    uint32_t            tiles_per_exp;
    uint32_t            q8k_stride;
    uint32_t            q80_stride;
};

void decode_down_task(uint32_t flat_tile, uint32_t /*tid*/, void* raw) noexcept {
    auto* c = static_cast<DecodeDownCtx*>(raw);
    const uint32_t k_idx = flat_tile / c->tiles_per_exp;
    const uint32_t r0    = (flat_tile % c->tiles_per_exp) * kRowTile;
    const uint32_t d_mod = c->hp->d_model;
    if (r0 >= d_mod) return;
    const uint32_t nr = (r0 + kRowTile <= d_mod) ? kRowTile : (d_mod - r0);

    const ExpertPtrs& ep = c->ptrs[k_idx];
    const uint32_t n_ff  = c->hp->n_ff_exp;
    const size_t down_rb = ggml_row_bytes(ep.down_type, n_ff);
    const void* down_sub = static_cast<const uint8_t*>(ep.down) + static_cast<size_t>(r0) * down_rb;

    c->kernels->gemv_rows(ep.down_type, down_sub,
                          c->exp_mid + static_cast<size_t>(k_idx) * n_ff,
                          c->exp_mid_q8k + static_cast<size_t>(k_idx) * c->q8k_stride,
                          c->exp_mid_q80 + static_cast<size_t>(k_idx) * c->q80_stride,
                          c->exp_down + static_cast<size_t>(k_idx) * d_mod + r0,
                          nr, n_ff, c->mid_zero_masks[k_idx], ep.is_cold_transient);
}

} // namespace

void execute_moe_decode_token(uint32_t layer, const ModelHParams& hp, const KernelTable& kernels,
                              ThreadPool& pool, PhysicalStore& pstore,
                              const SelectedExpert* selected_sorted,
                              const float* x_norm, MoeWorkspace& ws, float* y_accum,
                              uint64_t* io_hits, uint64_t* io_misses,
                              uint64_t* io_cold_bytes, double* io_stall_ms) noexcept {
    const uint32_t max_k = hp.n_experts_used;
    const uint32_t d_mod = hp.d_model;
    const uint32_t n_ff  = hp.n_ff_exp;

    uint32_t eids[LogicalCache::kMaxTopK];
    float    ewts[LogicalCache::kMaxTopK];
    uint32_t active_k = 0;
    for (uint32_t k = 0; k < max_k; ++k) {
        if (selected_sorted[k].expert_id < hp.n_experts && selected_sorted[k].weight != 0.0f) {
            eids[active_k] = selected_sorted[k].expert_id;
            ewts[active_k] = selected_sorted[k].weight;
            active_k++;
        }
    }
    if (active_k == 0) return; // All null experts (FLINT zero-compute token!)

    uint64_t x_zero_mask = 0;
    if (d_mod % QK_K == 0) kernels.quantize_q8_K(x_norm, ws.x_q8k, d_mod, &x_zero_mask, nullptr);
    if (d_mod % QK8_0 == 0) kernels.quantize_q8_0(x_norm, ws.x_q80, d_mod, nullptr);

    ExpertPtrs ptrs[LogicalCache::kMaxTopK];
    pstore.acquire_layer_experts(layer, eids, active_k, /*policy_votes=*/true, ptrs,
                                 io_hits, io_misses, io_cold_bytes, io_stall_ms, ewts);

    // 1. Flat 2D parallel dispatch across (active_k * up_tiles) with L1D Gate+Up+Act fusion!
    const uint32_t up_tiles = (n_ff + kRowTile - 1) / kRowTile;
    DecodeFusedUpCtx up_ctx{&hp, &kernels, ptrs, x_norm, ws.x_q8k, ws.x_q80,
                            x_zero_mask, ws.exp_mid, up_tiles};
    pool.parallel_for_tiles(active_k * up_tiles, decode_fused_up_task, &up_ctx);

    // 2. Quantize intermediate activations + extract Track-A exact_zero_mask per expert
    const uint32_t q8k_stride = (n_ff + QK_K - 1) / QK_K;
    const uint32_t q80_stride = (n_ff + QK8_0 - 1) / QK8_0;
    uint64_t mid_zmasks[LogicalCache::kMaxTopK] = {};
    for (uint32_t k = 0; k < active_k; ++k) {
        const float* mid_k = ws.exp_mid + static_cast<size_t>(k) * n_ff;
        if (n_ff % QK_K == 0) {
            kernels.quantize_q8_K(mid_k, ws.exp_mid_q8k + static_cast<size_t>(k) * q8k_stride,
                                  n_ff, &mid_zmasks[k], nullptr);
        }
        if (n_ff % QK8_0 == 0) {
            kernels.quantize_q8_0(mid_k, ws.exp_mid_q80 + static_cast<size_t>(k) * q80_stride,
                                  n_ff, (n_ff % QK_K != 0) ? &mid_zmasks[k] : nullptr);
        }
    }

    // 3. Flat 2D parallel dispatch across (active_k * down_tiles)
    const uint32_t down_tiles = (d_mod + kRowTile - 1) / kRowTile;
    DecodeDownCtx down_ctx{&hp, &kernels, ptrs, ws.exp_mid, ws.exp_mid_q8k, ws.exp_mid_q80,
                           mid_zmasks, ws.exp_down, down_tiles, q8k_stride, q80_stride};
    pool.parallel_for_tiles(active_k * down_tiles, decode_down_task, &down_ctx);

    pstore.release_layer_leases(layer, eids, active_k);

    // 4. Canonical ascending expert_id FP32 reduction (INV-7 -> 0-byte diff in Gate B!)
    for (uint32_t k = 0; k < active_k; ++k) {
        const float w      = ewts[k];
        const float* d_out = ws.exp_down + static_cast<size_t>(k) * d_mod;
        for (uint32_t j = 0; j < d_mod; ++j) {
            y_accum[j] += w * d_out[j];
        }
    }
}

void execute_moe_prefill_layer_major(uint32_t layer, uint32_t n_tokens,
                                     const ModelHParams& hp, const KernelTable& kernels,
                                     ThreadPool& pool, PhysicalStore& pstore,
                                     const SelectedExpert* token_routes,
                                     const float* x_norm_batch, MoeWorkspace& ws,
                                     float* y_accum_batch, bool policy_votes,
                                     uint64_t* io_hits, uint64_t* io_misses,
                                     uint64_t* io_cold_bytes, double* io_stall_ms) noexcept {
    if (n_tokens == 0) return;
    const uint32_t top_k = hp.n_experts_used;
    const uint32_t d_mod = hp.d_model;
    const uint32_t n_ff  = hp.n_ff_exp;

    const uint32_t x_q8k_stride = (d_mod + QK_K - 1) / QK_K;
    const uint32_t x_q80_stride = (d_mod + QK8_0 - 1) / QK8_0;
    uint64_t x_zmasks[64] = {};
    MOKSHA_ASSERT(n_tokens <= 64, "n_tokens exceeds 64 in execute_moe_prefill_layer_major");

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float* xt = x_norm_batch + static_cast<size_t>(t) * d_mod;
        if (d_mod % QK_K == 0) {
            kernels.quantize_q8_K(xt, ws.x_q8k + static_cast<size_t>(t) * x_q8k_stride,
                                  d_mod, &x_zmasks[t], nullptr);
        }
        if (d_mod % QK8_0 == 0) {
            kernels.quantize_q8_0(xt, ws.x_q80 + static_cast<size_t>(t) * x_q80_stride,
                                  d_mod, (d_mod % QK_K != 0) ? &x_zmasks[t] : nullptr);
        }
    }

    // Layer-Major Expert Sweep: iterate ascending expert_id 0 .. E-1 -> canonical INV-7 reduction
    // AND each active expert is loaded from SSD AT MOST ONCE across all B tokens!
    for (uint32_t e = 0; e < hp.n_experts; ++e) {
        uint32_t matched_toks[64];
        float    matched_wts[64];
        uint32_t m_cnt = 0;

        for (uint32_t t = 0; t < n_tokens; ++t) {
            const SelectedExpert* sel = token_routes + static_cast<size_t>(t) * top_k;
            for (uint32_t k = 0; k < top_k; ++k) {
                if (sel[k].expert_id == e && sel[k].weight != 0.0f) {
                    matched_toks[m_cnt] = t;
                    matched_wts[m_cnt]  = sel[k].weight;
                    m_cnt++;
                    break;
                }
            }
        }
        if (m_cnt == 0) continue;

        float max_w = 0.0f;
        for (uint32_t m = 0; m < m_cnt; ++m) {
            if (matched_wts[m] > max_w) max_w = matched_wts[m];
        }

        ExpertPtrs ep;
        pstore.acquire_layer_experts(layer, &e, 1, policy_votes, &ep,
                                     io_hits, io_misses, io_cold_bytes, io_stall_ms, &max_w);

        for (uint32_t m = 0; m < m_cnt; ++m) {
            const uint32_t t        = matched_toks[m];
            const float*   xt       = x_norm_batch + static_cast<size_t>(t) * d_mod;
            const block_q8_K* xq8k  = ws.x_q8k + static_cast<size_t>(t) * x_q8k_stride;
            const block_q8_0* xq80  = ws.x_q80 + static_cast<size_t>(t) * x_q80_stride;
            const uint64_t    xz    = x_zmasks[t];

            ExpertPtrs ptrs_one[1] = {ep};
            const uint32_t up_tiles = (n_ff + kRowTile - 1) / kRowTile;
            DecodeFusedUpCtx up_ctx{&hp, &kernels, ptrs_one, xt, xq8k, xq80, xz, ws.exp_mid, up_tiles};
            pool.parallel_for_tiles(up_tiles, decode_fused_up_task, &up_ctx);

            uint64_t mid_z[1] = {0};
            if (n_ff % QK_K == 0) kernels.quantize_q8_K(ws.exp_mid, ws.exp_mid_q8k, n_ff, &mid_z[0], nullptr);
            if (n_ff % QK8_0 == 0) kernels.quantize_q8_0(ws.exp_mid, ws.exp_mid_q80, n_ff, (n_ff % QK_K != 0) ? &mid_z[0] : nullptr);

            const uint32_t down_tiles = (d_mod + kRowTile - 1) / kRowTile;
            DecodeDownCtx down_ctx{&hp, &kernels, ptrs_one, ws.exp_mid, ws.exp_mid_q8k, ws.exp_mid_q80,
                                   mid_z, ws.exp_down, down_tiles,
                                   static_cast<uint32_t>((n_ff + QK_K - 1) / QK_K),
                                   static_cast<uint32_t>((n_ff + QK8_0 - 1) / QK8_0)};
            pool.parallel_for_tiles(down_tiles, decode_down_task, &down_ctx);

            const float w  = matched_wts[m];
            float* y_t     = y_accum_batch + static_cast<size_t>(t) * d_mod;
            for (uint32_t j = 0; j < d_mod; ++j) {
                y_t[j] += w * ws.exp_down[j];
            }
        }

        pstore.release_layer_leases(layer, &e, 1);
    }
}

} // namespace moksha
