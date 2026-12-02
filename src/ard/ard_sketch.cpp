#include "src/ard/ard_sketch.h"
#include "src/pal/pal.h"
#include <cmath>

namespace moksha {

bool build_ard_layer_meta(const KernelTable& kernels, GgmlType gate_type, const void* w_gate,
                          GgmlType up_type, const void* w_up, GgmlType down_type, const void* w_down,
                          uint32_t d_model, uint32_t n_ff, bool build_track_c_sketch,
                          StaticArena& arena, ArdLayerWeightsMeta* out_meta) noexcept {
    if (!out_meta || !w_up || !w_down || n_ff == 0 || (n_ff % 256 != 0)) return false;

    const uint32_t n_panels = n_ff / 256;
    out_meta->n_panels       = n_panels;
    out_meta->d_model        = d_model;
    out_meta->down_frob_norm = arena.alloc_array<float>(n_panels);
    out_meta->down_spec_est  = arena.alloc_array<float>(n_panels);
    if (!out_meta->down_frob_norm || !out_meta->down_spec_est) return false;

    // Temporary dequant buffer for full W_down [d_model x n_ff] or row-streaming
    // Using panel-wise 4-step power iteration per ARD v0.2 §21.4!
    const size_t max_dim = (n_ff > d_model) ? n_ff : d_model;
    const size_t float_elems = static_cast<size_t>(max_dim) * 2 +
                               static_cast<size_t>(n_panels) * 256 * 2 +
                               static_cast<size_t>(d_model) +
                               static_cast<size_t>(n_panels);
    const size_t scratch_bytes = float_elems * sizeof(float) +
                                 static_cast<size_t>(n_panels) * 2 * sizeof(double) + 16;
    void* raw_scratch = pal::vm_alloc(scratch_bytes);
    if (!raw_scratch) return false;
    float* scratch = static_cast<float*>(raw_scratch);

    float* row_tmp   = scratch;
    float* acc_row   = row_tmp + max_dim;
    float* v_vec     = acc_row + max_dim;                         // [n_panels * 256] right singular vectors
    float* v_next    = v_vec + static_cast<size_t>(n_panels) * 256; // [n_panels * 256]
    float* sigma_est = v_next + static_cast<size_t>(n_panels) * 256 + d_model;
    auto*  dbl_base  = reinterpret_cast<double*>(
        (reinterpret_cast<uintptr_t>(sigma_est + n_panels) + 7u) & ~uintptr_t(7u));
    double* panel_sq  = dbl_base;
    double* u_norm_sq = dbl_base + n_panels;
    std::memset(sigma_est, 0, static_cast<size_t>(n_panels) * sizeof(float));
    std::memset(panel_sq,  0, static_cast<size_t>(n_panels) * sizeof(double));

    // Initialize deterministic unit vectors v_p in R^256 via SplitMix64
    SplitMix64 prng(0x4152445F504F5734ULL ^ (static_cast<uint64_t>(d_model) << 16) ^ n_ff);
    for (uint32_t p = 0; p < n_panels; ++p) {
        float* vp = v_vec + static_cast<size_t>(p) * 256;
        float sq  = 0.0f;
        for (uint32_t c = 0; c < 256; ++c) {
            vp[c] = prng.next_f32_01() * 2.0f - 1.0f;
            sq += vp[c] * vp[c];
        }
        const float inv = 1.0f / std::sqrt(sq + 1e-12f);
        for (uint32_t c = 0; c < 256; ++c) vp[c] *= inv;
    }

    // 4-step Simultaneous Power Iteration across all M panels of W_down [d_model x (n_panels*256)]
    // Step 0 simultaneously accumulates exact Frobenius norm ||W_down[:, p]||_F!
    const size_t down_row_bytes = ggml_row_bytes(down_type, n_ff);
    const int    n_iters        = build_track_c_sketch ? 4 : 1;

    for (int iter = 0; iter < n_iters; ++iter) {
        std::memset(v_next, 0, static_cast<size_t>(n_panels) * 256 * sizeof(float));
        std::memset(u_norm_sq, 0, static_cast<size_t>(n_panels) * sizeof(double));

        // Single pass over rows r = 0 .. d_model-1 computes BOTH u_r = <P_r, v> AND v_next += u_r * P_r!
        // Because (P^T P) v = sum_r (P_r . v) P_r^T — ONE dequant pass per power iteration!
        for (uint32_t r = 0; r < d_model; ++r) {
            const void* sr = static_cast<const uint8_t*>(w_down) + static_cast<size_t>(r) * down_row_bytes;
            kernels.dequant_row(down_type, sr, row_tmp, n_ff);

            for (uint32_t p = 0; p < n_panels; ++p) {
                const float* pr = row_tmp + static_cast<size_t>(p) * 256;
                const float* vp = v_vec   + static_cast<size_t>(p) * 256;
                float*       vn = v_next  + static_cast<size_t>(p) * 256;

                double dot = 0.0;
                if (iter == 0) {
                    double s = 0.0;
                    for (uint32_t c = 0; c < 256; ++c) {
                        s   += static_cast<double>(pr[c]) * static_cast<double>(pr[c]);
                        dot += static_cast<double>(pr[c]) * static_cast<double>(vp[c]);
                    }
                    panel_sq[p] += s;
                } else {
                    for (uint32_t c = 0; c < 256; ++c) {
                        dot += static_cast<double>(pr[c]) * static_cast<double>(vp[c]);
                    }
                }
                u_norm_sq[p] += dot * dot;
                const float u_r = static_cast<float>(dot);
                for (uint32_t c = 0; c < 256; ++c) {
                    vn[c] += u_r * pr[c];
                }
            }
        }

        for (uint32_t p = 0; p < n_panels; ++p) {
            sigma_est[p] = static_cast<float>(std::sqrt(u_norm_sq[p]));
            float* vp = v_vec  + static_cast<size_t>(p) * 256;
            float* vn = v_next + static_cast<size_t>(p) * 256;
            double vnsq = 0.0;
            for (uint32_t c = 0; c < 256; ++c) vnsq += static_cast<double>(vn[c]) * static_cast<double>(vn[c]);
            const float inv = (vnsq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(vnsq)) : 0.0f;
            for (uint32_t c = 0; c < 256; ++c) vp[c] = vn[c] * inv;
        }
    }

    for (uint32_t p = 0; p < n_panels; ++p) {
        const float frob = static_cast<float>(std::sqrt(panel_sq[p]));
        out_meta->down_frob_norm[p] = frob;
        out_meta->down_spec_est[p]  = (sigma_est[p] > 0.0f) ? sigma_est[p] : (frob * (1.0f / 16.0f));
    }

    // Optional Track-C Rank-4 Q8_0 Input-Subspace Sketch
    if (build_track_c_sketch && (d_model % 32 == 0)) {
        const size_t q8_per_row = d_model / 32;
        out_meta->up_sketch_q8 = arena.alloc_array<block_q8_0>(static_cast<size_t>(n_panels) * 4 * q8_per_row);
        if (!out_meta->up_sketch_q8) {
            pal::vm_free(scratch, scratch_bytes);
            return false;
        }
        if (w_gate) {
            out_meta->gate_sketch_q8 = arena.alloc_array<block_q8_0>(static_cast<size_t>(n_panels) * 4 * q8_per_row);
            if (!out_meta->gate_sketch_q8) {
                pal::vm_free(scratch, scratch_bytes);
                return false;
            }
        }

        auto build_4_sketch = [&](GgmlType wt, const void* w_mat, block_q8_0* dst_q8) {
            const size_t rb = ggml_row_bytes(wt, d_model);
            for (uint32_t p = 0; p < n_panels; ++p) {
                for (uint32_t band = 0; band < 4; ++band) {
                    std::memset(acc_row, 0, d_model * sizeof(float));
                    for (uint32_t sub = 0; sub < 64; ++sub) {
                        const uint32_t r = p * 256 + band * 64 + sub;
                        const void* sr = static_cast<const uint8_t*>(w_mat) + static_cast<size_t>(r) * rb;
                        kernels.dequant_row(wt, sr, row_tmp, d_model);
                        const float sign = (row_tmp[sub % d_model] >= 0.0f) ? 0.125f : -0.125f;
                        for (uint32_t j = 0; j < d_model; ++j) acc_row[j] += sign * row_tmp[j];
                    }
                    kernels.quantize_q8_0(acc_row, dst_q8 + (static_cast<size_t>(p) * 4 + band) * q8_per_row,
                                          d_model, nullptr);
                }
            }
        };

        build_4_sketch(up_type, w_up, out_meta->up_sketch_q8);
        if (w_gate && out_meta->gate_sketch_q8) {
            build_4_sketch(gate_type, w_gate, out_meta->gate_sketch_q8);
        }
    }

    pal::vm_free(scratch, scratch_bytes);
    return true;
}

} // namespace moksha
