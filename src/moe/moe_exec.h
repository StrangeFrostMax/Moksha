#ifndef MOKSHA_MOE_EXEC_H
#define MOKSHA_MOE_EXEC_H

#include "src/core/threadpool.h"
#include "src/kernels/dispatch.h"
#include "src/moe/logical_cache.h"
#include "src/moe/physical_store.h"

namespace moksha {

// Batch width ceiling for MoE execution. Kept here so the MoE module owns its own
// scratch geometry; MokshaEngine::kMaxBatchSeqs must not exceed it.
static constexpr uint32_t kMoeMaxBatchSeqs = 4;

struct MoeWorkspace {
    float*      exp_gate;    // [max_batch_or_topk * n_ff_exp]
    float*      exp_up;      // [max_batch_or_topk * n_ff_exp]
    float*      exp_mid;     // [max_batch_or_topk * n_ff_exp]
    block_q8_K* exp_mid_q8k; // [max_batch_or_topk * (n_ff_exp / 256)]
    block_q8_0* exp_mid_q80; // [max_batch_or_topk * (n_ff_exp / 32)]
    float*      exp_down;    // [max_batch_or_topk * d_model]
    block_q8_K* x_q8k;       // [max_batch * (d_model / 256)]
    block_q8_0* x_q80;       // [max_batch * (d_model / 32)]
};

// ============================================================================
// Phase-Bifurcated MoE Execution Engine
// 1. Decode: Flat (selected_expert, 64-row_tile) SIMD dispatch + canonical
//    ascending expert_id FP32 reduction (INV-7 -> 0-byte diff in Gate B!).
// 2. Prefill: Layer-Major Expert Sweep — loads each active expert AT MOST ONCE
//    per layer across all N prompt tokens with policy_votes frozen!
// ============================================================================
void execute_moe_decode_token(uint32_t layer, const ModelHParams& hp, const KernelTable& kernels,
                              ThreadPool& pool, PhysicalStore& pstore,
                              const SelectedExpert* selected_sorted, // Sorted ascending by expert_id!
                              const float* x_norm, MoeWorkspace& ws,
                              float* y_accum, // Adds weighted MoE output into y_accum[d_model]
                              uint64_t* io_hits, uint64_t* io_misses,
                              uint64_t* io_cold_bytes, double* io_stall_ms,
                              bool down_hadamard = false) noexcept;

// ----------------------------------------------------------------------------
// Multi-sequence batched decode.
//
// W independent sequences, each with its own routing, share ONE expert acquisition
// per layer: the union of every slot's experts is leased once, so an expert demanded
// by two slots costs one read rather than two. Each slot then runs the same
// gate/up -> quantize -> down -> ascending-expert accumulation the single-sequence
// path runs, against slot-indexed scratch, so a slot's result inside a batch is
// identical to running it alone.
//
// `x_norm` and `y_accum` are arrays of W pointers (one d_model vector each); y_accum
// is accumulated into, exactly like the single-sequence entry point.
// `selected` is [W][kMaxTopK] in the same per-slot order route_and_update produced.
// `ws_*` are the caller's slot-indexed scratch, sized by the caller for W * topk.
// ----------------------------------------------------------------------------
struct MoeBatchSelected {
    const SelectedExpert* sel[kMoeMaxBatchSeqs]; // per-slot, top-k entries each
};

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
                              bool down_hadamard = false) noexcept;

void execute_moe_prefill_layer_major(uint32_t layer, uint32_t n_tokens,
                                     const ModelHParams& hp, const KernelTable& kernels,
                                     ThreadPool& pool, PhysicalStore& pstore,
                                     const SelectedExpert* token_routes, // [n_tokens * top_k]
                                     const float* x_norm_batch,          // [n_tokens * d_model]
                                     MoeWorkspace& ws,
                                     float* y_accum_batch,               // [n_tokens * d_model]
                                     bool policy_votes,
                                     uint64_t* io_hits, uint64_t* io_misses,
                                     uint64_t* io_cold_bytes, double* io_stall_ms,
                                     bool down_hadamard = false) noexcept;

} // namespace moksha

#endif // MOKSHA_MOE_EXEC_H
