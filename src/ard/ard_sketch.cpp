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

    // Temporary dequant row buffer from OS VM (freed before arena.freeze()!)
    const size_t max_dim = (n_ff > d_model) ? n_ff : d_model;
    float* row_tmp = static_cast<float*>(pal::vm_alloc(max_dim * sizeof(float) * 2));
    if (!row_tmp) return false;

    // 1. Compute exact Frobenius norm ||W_down[:, i]||_F for each 256-column panel
    double panel_sq[256] = {};
    MOKSHA_ASSERT(n_panels <= 256, "n_panels exceeds 256");
    const size_t down_row_bytes = ggml_row_bytes(down_type, n_ff);
    for (uint32_t r = 0; r < d_model; ++r) {
        const void* sr = static_cast<const uint8_t*>(w_down) + static_cast<size_t>(r) * down_row_bytes;
        kernels.dequant_row(down_type, sr, row_tmp, n_ff);
        for (uint32_t p = 0; p < n_panels; ++p) {
            const float* sub = row_tmp + static_cast<size_t>(p) * 256;
            double s = 0.0;
            for (uint32_t c = 0; c < 256; ++c) {
                s += static_cast<double>(sub[c]) * static_cast<double>(sub[c]);
            }
            panel_sq[p] += s;
        }
    }
    for (uint32_t p = 0; p < n_panels; ++p) {
        const float frob = static_cast<float>(std::sqrt(panel_sq[p]));
        out_meta->down_frob_norm[p] = frob;
        // Isotropic root-mean-square column gain proxy (explicitly labeled approximate!)
        out_meta->down_spec_est[p]  = frob * (1.0f / 16.0f);
    }

    // 2. Optional Track-C Rank-4 Q8_0 Input-Subspace Sketch (4 row centroids per 256-row panel)
    if (build_track_c_sketch && (d_model % 32 == 0)) {
        const size_t q8_per_row = d_model / 32;
        out_meta->up_sketch_q8 = arena.alloc_array<block_q8_0>(static_cast<size_t>(n_panels) * 4 * q8_per_row);
        if (!out_meta->up_sketch_q8) {
            pal::vm_free(row_tmp, max_dim * sizeof(float) * 2);
            return false;
        }
        if (w_gate) {
            out_meta->gate_sketch_q8 = arena.alloc_array<block_q8_0>(static_cast<size_t>(n_panels) * 4 * q8_per_row);
            if (!out_meta->gate_sketch_q8) {
                pal::vm_free(row_tmp, max_dim * sizeof(float) * 2);
                return false;
            }
        }

        float* acc_row = row_tmp + max_dim;
        auto build_4_sketch = [&](GgmlType wt, const void* w_mat, block_q8_0* dst_q8) {
            const size_t rb = ggml_row_bytes(wt, d_model);
            for (uint32_t p = 0; p < n_panels; ++p) {
                // Partition 256 rows into 4 sub-bands of 64 rows and form signed-energy centroid vectors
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

    pal::vm_free(row_tmp, max_dim * sizeof(float) * 2);
    return true;
}

} // namespace moksha
