#ifndef MOKSHA_MOE_EXEC_H
#define MOKSHA_MOE_EXEC_H

#include "src/core/threadpool.h"
#include "src/kernels/dispatch.h"
#include "src/moe/logical_cache.h"
#include "src/moe/physical_store.h"

namespace moksha {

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
