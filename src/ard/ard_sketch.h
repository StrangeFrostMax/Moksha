#ifndef MOKSHA_ARD_SKETCH_H
#define MOKSHA_ARD_SKETCH_H

#include "src/core/arena.h"
#include "src/kernels/dispatch.h"

namespace moksha {

// ============================================================================
// ARD v0.2 Offline Panel Norm & Rank-4 Input-Subspace Sketch Metadata
//   - Track B Certificate: Exact panel Frobenius norm ||W_down[:, i]||_F
//     (guaranteed mathematical upper bound ||W_i a_i||_2 <= ||W_i||_F ||a_i||_2)
//   - Track C Sketch: Approximate 4-step power-iteration sensitivity proxy gamma_i
//     + rank-4 Q8_0 input-subspace sketch rows for W_gate[i] & W_up[i]
// ============================================================================
struct ArdLayerWeightsMeta {
    uint32_t    n_panels       = 0;       // M = ceil(n_ff / 256)
    uint32_t    d_model        = 0;       // Input dimension of sketch rows
    float*      down_frob_norm = nullptr; // [n_panels] Exact ||W_down[:, i]||_F (Track B Certificate!)
    float*      down_spec_est  = nullptr; // [n_panels] Approximate power-iteration sensitivity (Track C)
    block_q8_0* gate_sketch_q8 = nullptr; // [n_panels * 4 * (d_model / 32)]
    block_q8_0* up_sketch_q8   = nullptr; // [n_panels * 4 * (d_model / 32)]
};

bool build_ard_layer_meta(const KernelTable& kernels, GgmlType gate_type, const void* w_gate,
                          GgmlType up_type, const void* w_up, GgmlType down_type, const void* w_down,
                          uint32_t d_model, uint32_t n_ff, bool build_track_c_sketch,
                          StaticArena& arena, ArdLayerWeightsMeta* out_meta) noexcept;

} // namespace moksha

#endif // MOKSHA_ARD_SKETCH_H
