#include "src/moe/moe_exec.h"
#include <cstring>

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
    const uint64_t      (*mid_zero_masks)[4];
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

    gemv_rows_mask256(*c->kernels, ep.down_type, down_sub,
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
                              uint64_t* io_cold_bytes, double* io_stall_ms,
                              bool down_hadamard) noexcept {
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

    ExpertPtrs ptrs[LogicalCache::kMaxTopK];
    // Under resident substitution the store may serve a slot that belongs to a different
    // expert than routing asked for. Leases must be released against the expert that was
    // actually charged, or the substituted slot leaks a lease forever and becomes
    // permanently un-evictable.
    uint32_t eff_ids[LogicalCache::kMaxTopK];
    pstore.acquire_layer_experts(layer, eids, active_k, /*policy_votes=*/true, ptrs,
                                 io_hits, io_misses, io_cold_bytes, io_stall_ms, ewts,
                                 eff_ids);

    bool need_x_q8k = false, need_x_q80 = false;
    bool need_m_q8k = false, need_m_q80 = false;
    for (uint32_t k = 0; k < active_k; ++k) {
        need_x_q8k |= ggml_uses_q8_K(ptrs[k].up_type) || (ptrs[k].gate && ggml_uses_q8_K(ptrs[k].gate_type));
        need_x_q80 |= ggml_uses_q8_0(ptrs[k].up_type) || (ptrs[k].gate && ggml_uses_q8_0(ptrs[k].gate_type));
        need_m_q8k |= ggml_uses_q8_K(ptrs[k].down_type);
        need_m_q80 |= ggml_uses_q8_0(ptrs[k].down_type);
    }

    uint64_t x_zero_mask = 0;
    if ((d_mod % QK_K == 0) && (need_x_q8k || !need_x_q80)) {
        kernels.quantize_q8_K(x_norm, ws.x_q8k, d_mod, &x_zero_mask, nullptr);
    }
    if ((d_mod % QK8_0 == 0) && need_x_q80) {
        kernels.quantize_q8_0(x_norm, ws.x_q80, d_mod, (!need_x_q8k) ? &x_zero_mask : nullptr);
    }

    // 1. Flat 2D parallel dispatch across (active_k * up_tiles) with L1D Gate+Up+Act fusion!
    const uint32_t up_tiles = (n_ff + kRowTile - 1) / kRowTile;
    DecodeFusedUpCtx up_ctx{&hp, &kernels, ptrs, x_norm, ws.x_q8k, ws.x_q80,
                            x_zero_mask, ws.exp_mid, up_tiles};
    pool.parallel_for_tiles(active_k * up_tiles, decode_fused_up_task, &up_ctx);

    // 2. Quantize intermediate activations + extract Track-A exact_zero_mask per expert
    const uint32_t q8k_stride = (n_ff + QK_K - 1) / QK_K;
    const uint32_t q80_stride = (n_ff + QK8_0 - 1) / QK8_0;
    const bool apply_down_had = down_hadamard && hp.hadamard.enabled;
    const int32_t* down_signs = apply_down_had ? hp.hadamard.find_signs(n_ff) : nullptr;
    uint64_t mid_zmasks[LogicalCache::kMaxTopK][4] = {};
    for (uint32_t k = 0; k < active_k; ++k) {
        float* mid_k = ws.exp_mid + static_cast<size_t>(k) * n_ff;
        if (apply_down_had && ws.exp_gate) {
            prism_fwht_forward(mid_k, ws.exp_gate, n_ff, hp.hadamard.block_size, down_signs);
            std::memcpy(mid_k, ws.exp_gate, n_ff * sizeof(float));
        }
        if ((n_ff % QK_K == 0) && (need_m_q8k || !need_m_q80)) {
            if (n_ff <= 16384) {
                kernels.quantize_q8_K(mid_k, ws.exp_mid_q8k + static_cast<size_t>(k) * q8k_stride,
                                      n_ff, &mid_zmasks[k][0], nullptr);
            } else {
                for (uint32_t c = 0; c * 16384 < n_ff; ++c) {
                    const uint32_t off = c * 16384;
                    const uint32_t ck  = (off + 16384 <= n_ff) ? 16384 : (n_ff - off);
                    kernels.quantize_q8_K(mid_k + off,
                                          ws.exp_mid_q8k + static_cast<size_t>(k) * q8k_stride + c * 64,
                                          ck, (c < 4) ? &mid_zmasks[k][c] : nullptr, nullptr);
                }
            }
        }
        if ((n_ff % QK8_0 == 0) && need_m_q80) {
            const bool write_zm = (!need_m_q8k || (n_ff % QK_K != 0));
            if (n_ff <= 16384 || !write_zm) {
                kernels.quantize_q8_0(mid_k, ws.exp_mid_q80 + static_cast<size_t>(k) * q80_stride,
                                      n_ff, write_zm ? &mid_zmasks[k][0] : nullptr);
            } else {
                for (uint32_t c = 0; c * 16384 < n_ff; ++c) {
                    const uint32_t off = c * 16384;
                    const uint32_t ck  = (off + 16384 <= n_ff) ? 16384 : (n_ff - off);
                    kernels.quantize_q8_0(mid_k + off,
                                          ws.exp_mid_q80 + static_cast<size_t>(k) * q80_stride + c * 512,
                                          ck, (c < 4) ? &mid_zmasks[k][c] : nullptr);
                }
            }
        }
    }

    // 3. Flat 2D parallel dispatch across (active_k * down_tiles)
    const uint32_t down_tiles = (d_mod + kRowTile - 1) / kRowTile;
    DecodeDownCtx down_ctx{&hp, &kernels, ptrs, ws.exp_mid, ws.exp_mid_q8k, ws.exp_mid_q80,
                           mid_zmasks, ws.exp_down, down_tiles, q8k_stride, q80_stride};
    pool.parallel_for_tiles(active_k * down_tiles, decode_down_task, &down_ctx);

    pstore.release_layer_leases(layer, eff_ids, active_k);

    // 4. Canonical ascending expert_id FP32 reduction (INV-7 -> 0-byte diff in Gate B!)
    for (uint32_t k = 0; k < active_k; ++k) {
        const float w      = ewts[k];
        const float* d_out = ws.exp_down + static_cast<size_t>(k) * d_mod;
        for (uint32_t j = 0; j < d_mod; ++j) {
            y_accum[j] += w * d_out[j];
        }
    }
}

void execute_moe_decode_batch(uint32_t layer, uint32_t width,
                              const ModelHParams& hp, const KernelTable& kernels,
                              ThreadPool& pool, PhysicalStore& pstore,
                              const MoeBatchSelected& selected,
                              const float* const* x_norm,
                              float* const* y_accum,
                              float* ws_mid, float* ws_down,
                              block_q8_K* ws_xq8k, block_q8_0* ws_xq80,
                              block_q8_K* ws_midq8k, block_q8_0* ws_midq80,
                              uint64_t* io_hits, uint64_t* io_misses,
                              uint64_t* io_cold_bytes, double* io_stall_ms,
                              bool down_hadamard) noexcept {
    if (width == 0 || width > kMoeMaxBatchSeqs) return;
    if (!x_norm || !y_accum || !ws_mid || !ws_down) return;

    const uint32_t topk  = hp.n_experts_used;
    const uint32_t d_mod = hp.d_model;
    const uint32_t n_ff  = hp.n_ff_exp;

    // ---- 1. Union of every slot's experts, in slot-major order ----------------
    uint32_t uniq_ids[kMoeMaxBatchSeqs * LogicalCache::kMaxTopK];
    uint32_t n_uniq = 0;
    // Each unique expert carries the largest router weight it holds in ANY slot of the
    // batch. Resident substitution needs that: the importance gate asks "how much does
    // this expert contribute", and in a union of independent sequences the answer is the
    // strongest contribution, not whichever sequence happened to be visited first. Passing
    // no weights at all (as this call did before) silently pins the gate shut, because a
    // zero weight can never clear `w > ratio * max_w`.
    float uniq_w[kMoeMaxBatchSeqs * LogicalCache::kMaxTopK];
    for (uint32_t sl = 0; sl < width; ++sl) {
        const SelectedExpert* s = selected.sel[sl];
        if (!s) continue;
        for (uint32_t k = 0; k < topk; ++k) {
            const uint32_t eid = s[k].expert_id;
            if (eid >= hp.n_experts || s[k].weight == 0.0f) continue;
            uint32_t u = 0;
            for (; u < n_uniq; ++u) {
                if (uniq_ids[u] == eid) break;
            }
            if (u == n_uniq) { uniq_ids[n_uniq] = eid; uniq_w[n_uniq] = s[k].weight; ++n_uniq; }
            else if (s[k].weight > uniq_w[u]) { uniq_w[u] = s[k].weight; }
        }
    }
    if (n_uniq == 0) return;

    ExpertPtrs ptrs[kMoeMaxBatchSeqs * LogicalCache::kMaxTopK];
    uint32_t eff_ids[kMoeMaxBatchSeqs * LogicalCache::kMaxTopK];
    pstore.acquire_layer_experts(layer, uniq_ids, n_uniq, /*policy_votes=*/true, ptrs,
                                 io_hits, io_misses, io_cold_bytes, io_stall_ms, uniq_w,
                                 eff_ids);

    const uint32_t up_tiles   = (n_ff + kRowTile - 1) / kRowTile;
    const uint32_t down_tiles = (d_mod + kRowTile - 1) / kRowTile;
    const uint32_t q8k_stride = (n_ff + QK_K - 1) / QK_K + 1;
    const uint32_t q80_stride = (n_ff + QK8_0 - 1) / QK8_0 + 1;
    const uint32_t d_q8k      = (d_mod + QK_K - 1) / QK_K + 1;
    const uint32_t d_q80      = (d_mod + QK8_0 - 1) / QK8_0 + 1;

    const bool apply_down_had = down_hadamard && hp.hadamard.enabled;
    const int32_t* down_signs = apply_down_had ? hp.hadamard.find_signs(n_ff) : nullptr;

    // ---- 2. Per slot: identical arithmetic and identical accumulation order ----
    for (uint32_t sl = 0; sl < width; ++sl) {
        const SelectedExpert* s = selected.sel[sl];
        if (!s) continue;

        ExpertPtrs slot_ptrs[LogicalCache::kMaxTopK];
        float     slot_wts[LogicalCache::kMaxTopK];
        uint32_t  active_k = 0;
        for (uint32_t k = 0; k < topk; ++k) {
            const uint32_t eid = s[k].expert_id;
            if (eid >= hp.n_experts || s[k].weight == 0.0f) continue;
            for (uint32_t u = 0; u < n_uniq; ++u) {
                if (uniq_ids[u] == eid) { slot_ptrs[active_k] = ptrs[u]; break; }
            }
            slot_wts[active_k] = s[k].weight;
            ++active_k;
        }
        if (active_k == 0) continue;   // all null experts

        const float* x    = x_norm[sl];
        float*       acc  = y_accum[sl];
        float*       mid  = ws_mid  + static_cast<size_t>(sl) * topk * n_ff;
        float*       dwn  = ws_down + static_cast<size_t>(sl) * topk * d_mod;
        block_q8_K*  xq8k = ws_xq8k + static_cast<size_t>(sl) * d_q8k;
        block_q8_0*  xq80 = ws_xq80 + static_cast<size_t>(sl) * d_q80;
        block_q8_K*  mq8k = ws_midq8k + static_cast<size_t>(sl) * topk * q8k_stride;
        block_q8_0*  mq80 = ws_midq80 + static_cast<size_t>(sl) * topk * q80_stride;

        bool need_x_q8k = false, need_x_q80 = false;
        bool need_m_q8k = false, need_m_q80 = false;
        for (uint32_t k = 0; k < active_k; ++k) {
            need_x_q8k |= ggml_uses_q8_K(slot_ptrs[k].up_type) ||
                          (slot_ptrs[k].gate && ggml_uses_q8_K(slot_ptrs[k].gate_type));
            need_x_q80 |= ggml_uses_q8_0(slot_ptrs[k].up_type) ||
                          (slot_ptrs[k].gate && ggml_uses_q8_0(slot_ptrs[k].gate_type));
            need_m_q8k |= ggml_uses_q8_K(slot_ptrs[k].down_type);
            need_m_q80 |= ggml_uses_q8_0(slot_ptrs[k].down_type);
        }

        uint64_t x_zero_mask = 0;
        if ((d_mod % QK_K == 0) && (need_x_q8k || !need_x_q80)) {
            kernels.quantize_q8_K(x, xq8k, d_mod, &x_zero_mask, nullptr);
        }
        if ((d_mod % QK8_0 == 0) && need_x_q80) {
            kernels.quantize_q8_0(x, xq80, d_mod, (!need_x_q8k) ? &x_zero_mask : nullptr);
        }

        DecodeFusedUpCtx up_ctx{&hp, &kernels, slot_ptrs, x, xq8k, xq80,
                                x_zero_mask, mid, up_tiles};
        pool.parallel_for_tiles(active_k * up_tiles, decode_fused_up_task, &up_ctx);

        uint64_t mid_zmasks[LogicalCache::kMaxTopK][4] = {};
        for (uint32_t k = 0; k < active_k; ++k) {
            float* mid_k = mid + static_cast<size_t>(k) * n_ff;
            if (apply_down_had) {
                prism_fwht_forward(mid_k, mid_k, n_ff, hp.hadamard.block_size, down_signs);
            }
            if ((n_ff % QK_K == 0) && (need_m_q8k || !need_m_q80)) {
                kernels.quantize_q8_K(mid_k, mq8k + static_cast<size_t>(k) * q8k_stride,
                                      n_ff, &mid_zmasks[k][0], nullptr);
            }
            if ((n_ff % QK8_0 == 0) && need_m_q80) {
                const bool write_zm = (!need_m_q8k || (n_ff % QK_K != 0));
                kernels.quantize_q8_0(mid_k, mq80 + static_cast<size_t>(k) * q80_stride,
                                      n_ff, write_zm ? &mid_zmasks[k][0] : nullptr);
            }
        }

        DecodeDownCtx down_ctx{&hp, &kernels, slot_ptrs, mid, mq8k, mq80,
                               mid_zmasks, dwn, down_tiles, q8k_stride, q80_stride};
        pool.parallel_for_tiles(active_k * down_tiles, decode_down_task, &down_ctx);

        // INV-7: ascending expert id, FP32, same order as the single-sequence path.
        for (uint32_t k = 0; k < active_k; ++k) {
            const float  w   = slot_wts[k];
            const float* out = dwn + static_cast<size_t>(k) * d_mod;
            for (uint32_t j = 0; j < d_mod; ++j) acc[j] += w * out[j];
        }
    }

    pstore.release_layer_leases(layer, eff_ids, n_uniq);
}

void execute_moe_prefill_layer_major(uint32_t layer, uint32_t n_tokens,
                                     const ModelHParams& hp, const KernelTable& kernels,
                                     ThreadPool& pool, PhysicalStore& pstore,
                                     const SelectedExpert* token_routes,
                                     const float* x_norm_batch, MoeWorkspace& ws,
                                     float* y_accum_batch, bool policy_votes,
                                     uint64_t* io_hits, uint64_t* io_misses,
                                     uint64_t* io_cold_bytes, double* io_stall_ms,
                                     bool down_hadamard) noexcept {
    if (n_tokens == 0) return;
    if (n_tokens > 64) {
        for (uint32_t off = 0; off < n_tokens; off += 64) {
            const uint32_t sub = (n_tokens - off > 64) ? 64u : (n_tokens - off);
            execute_moe_prefill_layer_major(
                layer, sub, hp, kernels, pool, pstore,
                token_routes + static_cast<size_t>(off) * hp.n_experts_used,
                x_norm_batch + static_cast<size_t>(off) * hp.d_model, ws,
                y_accum_batch + static_cast<size_t>(off) * hp.d_model, policy_votes,
                io_hits, io_misses, io_cold_bytes, io_stall_ms, down_hadamard);
        }
        return;
    }
    const uint32_t top_k = hp.n_experts_used;
    const uint32_t d_mod = hp.d_model;
    const uint32_t n_ff  = hp.n_ff_exp;

    const uint32_t x_q8k_stride = (d_mod + QK_K - 1) / QK_K;
    const uint32_t x_q80_stride = (d_mod + QK8_0 - 1) / QK8_0;
    uint64_t x_zmasks[64] = {};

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

    // Chunk-wide strongest router weight, for the substitution importance gate.
    //
    // This MUST span every token in the chunk, not just the expert being acquired. The
    // gate asks "is this expert's share of the gate mass small enough that reading a
    // different expert's weights instead is defensible", and the reference point is the
    // strongest weight the token actually gave out. Passing the per-expert maximum
    // instead -- which is what this call site did at first, because `matched_wts` is
    // per-expert -- makes max_w == w, so `w > ratio*w` holds for every ratio < 1 and the
    // gate rejects unconditionally. The prefill path then scanned 0 misses even with
    // byte-identical twins, while decode substituted normally.
    float chunk_max_w = 0.0f;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const SelectedExpert* sel = token_routes + static_cast<size_t>(t) * top_k;
        for (uint32_t k = 0; k < top_k; ++k) {
            if (sel[k].weight > chunk_max_w) chunk_max_w = sel[k].weight;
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

        // The gate's reference weight is the chunk-wide maximum (see chunk_max_w), NOT the
        // maximum for this expert: a single-expert acquisition has count == 1, so whatever
        // weight is passed here becomes max_w inside the store, and a self-referential
        // maximum disables the gate entirely.
        ExpertPtrs ep;
        uint32_t   eff_e = e;
        const float sub_w = matched_wts[0];   // this expert's weight for its first matched token
        pstore.acquire_layer_experts(layer, &e, 1, policy_votes, &ep,
                                     io_hits, io_misses, io_cold_bytes, io_stall_ms, &sub_w,
                                     &eff_e, &chunk_max_w);

        const uint32_t mid_q8k_stride = (n_ff + QK_K - 1) / QK_K;
        const uint32_t mid_q80_stride = (n_ff + QK8_0 - 1) / QK8_0;
        const bool need_m_q8k = ggml_uses_q8_K(ep.down_type);
        const bool need_m_q80 = ggml_uses_q8_0(ep.down_type);

        // Process up to 16 matched tokens together in ONE up-barrier + ONE down-barrier
        // so each 64-row expert weight tile stays hot in L1D/L2 across all matched tokens!
        const uint32_t up_tiles   = (n_ff + kRowTile - 1) / kRowTile;
        const uint32_t down_tiles = (d_mod + kRowTile - 1) / kRowTile;

        for (uint32_t m_base = 0; m_base < m_cnt; m_base += 16) {
            const uint32_t mb = (m_cnt - m_base > 16) ? 16u : (m_cnt - m_base);

            struct BatchExpUpCtx {
                const ModelHParams* hp;
                const KernelTable*  kernels;
                ExpertPtrs          ep;
                const uint32_t*     toks;
                uint32_t            mb;
                const float*        x_norm_batch;
                const block_q8_K*   x_q8k;
                const block_q8_0*   x_q80;
                const uint64_t*     x_zmasks;
                uint32_t            x_q8k_stride;
                uint32_t            x_q80_stride;
                float*              exp_mid;
            };
            BatchExpUpCtx uctx{&hp, &kernels, ep, matched_toks + m_base, mb,
                               x_norm_batch, ws.x_q8k, ws.x_q80, x_zmasks,
                               x_q8k_stride, x_q80_stride, ws.exp_mid};

            auto up_fn = [](uint32_t tile_idx, uint32_t /*tid*/, void* raw) noexcept {
                auto* c = static_cast<BatchExpUpCtx*>(raw);
                const uint32_t n_ff = c->hp->n_ff_exp;
                const uint32_t d_m  = c->hp->d_model;
                const uint32_t r0   = tile_idx * kRowTile;
                if (r0 >= n_ff) return;
                const uint32_t nr = (r0 + kRowTile <= n_ff) ? kRowTile : (n_ff - r0);

                const size_t up_rb    = ggml_row_bytes(c->ep.up_type, d_m);
                const void*  up_sub   = static_cast<const uint8_t*>(c->ep.up) + static_cast<size_t>(r0) * up_rb;
                const void*  gate_sub = c->ep.gate
                                            ? (static_cast<const uint8_t*>(c->ep.gate) +
                                               static_cast<size_t>(r0) * ggml_row_bytes(c->ep.gate_type, d_m))
                                            : nullptr;

                for (uint32_t m = 0; m < c->mb; ++m) {
                    const uint32_t t = c->toks[m];
                    c->kernels->fused_gate_up(
                        *c->kernels, c->ep.gate_type, gate_sub, c->ep.up_type, up_sub,
                        c->x_norm_batch + static_cast<size_t>(t) * d_m,
                        c->x_q8k + static_cast<size_t>(t) * c->x_q8k_stride,
                        c->x_q80 + static_cast<size_t>(t) * c->x_q80_stride,
                        c->hp->act_kind, c->exp_mid + static_cast<size_t>(m) * n_ff + r0,
                        nr, d_m, c->x_zmasks[t], c->ep.is_cold_transient && (m + 1 == c->mb));
                }
            };
            pool.parallel_for_tiles(up_tiles, up_fn, &uctx);

            const bool apply_down_had = down_hadamard && hp.hadamard.enabled;
            const int32_t* down_signs = apply_down_had ? hp.hadamard.find_signs(n_ff) : nullptr;
            uint64_t mid_z[16] = {};
            for (uint32_t m = 0; m < mb; ++m) {
                float* mid_m = ws.exp_mid + static_cast<size_t>(m) * n_ff;
                if (apply_down_had && ws.exp_gate) {
                    prism_fwht_forward(mid_m, ws.exp_gate, n_ff, hp.hadamard.block_size, down_signs);
                    std::memcpy(mid_m, ws.exp_gate, n_ff * sizeof(float));
                }
                if ((n_ff % QK_K == 0) && (need_m_q8k || !need_m_q80)) {
                    kernels.quantize_q8_K(mid_m, ws.exp_mid_q8k + static_cast<size_t>(m) * mid_q8k_stride,
                                          n_ff, &mid_z[m], nullptr);
                }
                if ((n_ff % QK8_0 == 0) && need_m_q80) {
                    kernels.quantize_q8_0(mid_m, ws.exp_mid_q80 + static_cast<size_t>(m) * mid_q80_stride,
                                          n_ff, (!need_m_q8k || (n_ff % QK_K != 0)) ? &mid_z[m] : nullptr);
                }
            }

            struct BatchExpDownCtx {
                const ModelHParams* hp;
                const KernelTable*  kernels;
                ExpertPtrs          ep;
                uint32_t            mb;
                const float*        exp_mid;
                const block_q8_K*   exp_mid_q8k;
                const block_q8_0*   exp_mid_q80;
                const uint64_t*     mid_z;
                uint32_t            q8k_stride;
                uint32_t            q80_stride;
                float*              exp_down;
            };
            BatchExpDownCtx dctx{&hp, &kernels, ep, mb, ws.exp_mid, ws.exp_mid_q8k, ws.exp_mid_q80,
                                 mid_z, mid_q8k_stride, mid_q80_stride, ws.exp_down};

            auto down_fn = [](uint32_t tile_idx, uint32_t /*tid*/, void* raw) noexcept {
                auto* c = static_cast<BatchExpDownCtx*>(raw);
                const uint32_t d_m  = c->hp->d_model;
                const uint32_t n_ff = c->hp->n_ff_exp;
                const uint32_t r0   = tile_idx * kRowTile;
                if (r0 >= d_m) return;
                const uint32_t nr = (r0 + kRowTile <= d_m) ? kRowTile : (d_m - r0);
                const void* down_sub = static_cast<const uint8_t*>(c->ep.down) +
                                       static_cast<size_t>(r0) * ggml_row_bytes(c->ep.down_type, n_ff);
                if (c->mb >= 2) {
                    gemm_batch_rows(*c->kernels, c->ep.down_type, down_sub,
                                    c->exp_mid, n_ff, c->exp_mid_q8k, c->exp_mid_q80,
                                    c->exp_down + r0, d_m, c->mb, nr, n_ff, c->mid_z);
                } else {
                    for (uint32_t m = 0; m < c->mb; ++m) {
                        c->kernels->gemv_rows(
                            c->ep.down_type, down_sub,
                            c->exp_mid + static_cast<size_t>(m) * n_ff,
                            c->exp_mid_q8k + static_cast<size_t>(m) * c->q8k_stride,
                            c->exp_mid_q80 + static_cast<size_t>(m) * c->q80_stride,
                            c->exp_down + static_cast<size_t>(m) * d_m + r0,
                            nr, n_ff, c->mid_z[m], c->ep.is_cold_transient && (m + 1 == c->mb));
                    }
                }
            };
            pool.parallel_for_tiles(down_tiles, down_fn, &dctx);

            for (uint32_t m = 0; m < mb; ++m) {
                const uint32_t t = matched_toks[m_base + m];
                const float    w = matched_wts[m_base + m];
                float*         y = y_accum_batch + static_cast<size_t>(t) * d_mod;
                const float*   d = ws.exp_down + static_cast<size_t>(m) * d_mod;
                for (uint32_t j = 0; j < d_mod; ++j) {
                    y[j] += w * d[j];
                }
            }
        }

        pstore.release_layer_leases(layer, &eff_e, 1);
    }
}

} // namespace moksha
