#if defined(__aarch64__) || defined(_M_ARM64)

#include "src/kernels/dispatch.h"
#include <arm_neon.h>

namespace moksha {

#if defined(__clang__)
#define MOKSHA_TARGET_I8MM __attribute__((target("+dotprod+i8mm")))
#elif defined(__GNUC__)
#define MOKSHA_TARGET_I8MM __attribute__((target("arch=armv8.2-a+dotprod+i8mm")))
#else
#define MOKSHA_TARGET_I8MM
#endif

namespace {

// Genuine ARMv8.6-A / ARMv9 I8MM 2-row fused SMMLA / USMMLA microkernel!
// Processes pairs of weight rows simultaneously using vmmlaq_s32 / vusmmlaq_s32
// (2x8x2 = 32 INT8 MACs per instruction) for 2x weight/activation reuse!
MOKSHA_TARGET_I8MM void neon_i8mm_gemv_rows(GgmlType w_type, const void* w_rows, const float* x_f32,
                                            const block_q8_K* x_q8k, const block_q8_0* x_q80,
                                            float* y_out, size_t n_rows, size_t k,
                                            uint64_t exact_zero_mask, bool is_cold_stream) noexcept {
    if ((w_type != GgmlType::Q8_0 && w_type != GgmlType::Q4_K) || n_rows < 2) {
        KernelTable dp{};
        fill_arm_dotprod_kernels(&dp);
        dp.gemv_rows(w_type, w_rows, x_f32, x_q8k, x_q80, y_out, n_rows, k, exact_zero_mask, is_cold_stream);
        return;
    }

    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);
    size_t r = 0;

    if (w_type == GgmlType::Q8_0) {
        const size_t nb = k / 32;
        for (; r + 2 <= n_rows; r += 2) {
            const auto* wb0 = reinterpret_cast<const block_q8_0*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q8_0*>(w_base + (r + 1) * row_bytes);
            float sum0 = 0.0f, sum1 = 0.0f;

            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float dx = fp16_to_fp32(x_q80[b].d);
                const float d0 = fp16_to_fp32(wb0[b].d) * dx;
                const float d1 = fp16_to_fp32(wb1[b].d) * dx;

                int32x4_t acc = vdupq_n_s32(0);
                // Pack 2x8 A = [row0[8B], row1[8B]] and 8x2 B = [x[8B], x[8B]] -> vmmlaq_s32 computes
                // lane 0: dot(row0, x) and lane 2: dot(row1, x) in a single SMMLA instruction!
                for (int g = 0; g < 4; ++g) {
                    const int8x8_t a0 = vld1_s8(wb0[b].qs + g * 8);
                    const int8x8_t a1 = vld1_s8(wb1[b].qs + g * 8);
                    const int8x16_t a_mat = vcombine_s8(a0, a1);
                    const int8x8_t xv = vld1_s8(x_q80[b].qs + g * 8);
                    const int8x16_t b_mat = vcombine_s8(xv, xv);
                    acc = vmmlaq_s32(acc, a_mat, b_mat);
                }
                sum0 += d0 * static_cast<float>(vgetq_lane_s32(acc, 0));
                sum1 += d1 * static_cast<float>(vgetq_lane_s32(acc, 2));
            }
            y_out[r + 0] = sum0;
            y_out[r + 1] = sum1;
        }
    } else if (w_type == GgmlType::Q4_K) {
        const size_t nb = k / 256;
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        for (; r + 2 <= n_rows; r += 2) {
            const auto* wb0 = reinterpret_cast<const block_q4_K*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q4_K*>(w_base + (r + 1) * row_bytes);
            float tot0 = 0.0f, tot1 = 0.0f;

            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                int32_t sum_sc0 = 0, sum_min0 = 0;
                int32_t sum_sc1 = 0, sum_min1 = 0;

                for (int chunk = 0; chunk < 4; ++chunk) {
                    auto unpack_sm = [](int j, const uint8_t* sc, uint8_t* s, uint8_t* m) {
                        if (j < 4) { *s = sc[j] & 63; *m = sc[j + 4] & 63; }
                        else { *s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); *m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
                    };
                    uint8_t s0a, m0a, s0b, m0b, s1a, m1a, s1b, m1b;
                    unpack_sm(2 * chunk + 0, wb0[b].scales, &s0a, &m0a);
                    unpack_sm(2 * chunk + 1, wb0[b].scales, &s0b, &m0b);
                    unpack_sm(2 * chunk + 0, wb1[b].scales, &s1a, &m1a);
                    unpack_sm(2 * chunk + 1, wb1[b].scales, &s1b, &m1b);

                    int32x4_t acc_lo = vdupq_n_s32(0);
                    int32x4_t acc_hi = vdupq_n_s32(0);
                    for (int h = 0; h < 2; ++h) {
                        const uint8x16_t qp0 = vld1q_u8(wb0[b].qs + chunk * 32 + h * 16);
                        const uint8x16_t qp1 = vld1q_u8(wb1[b].qs + chunk * 32 + h * 16);
                        const uint8x16_t w0_lo = vandq_u8(qp0, m0f), w1_lo = vandq_u8(qp1, m0f);
                        const uint8x16_t w0_hi = vshrq_n_u8(qp0, 4), w1_hi = vshrq_n_u8(qp1, 4);

                        const int8x16_t x_lo = vld1q_s8(x_q8k[b].qs + chunk * 64 + h * 16);
                        const int8x16_t x_hi = vld1q_s8(x_q8k[b].qs + chunk * 64 + 32 + h * 16);

                        acc_lo = vusmmlaq_s32(acc_lo, vcombine_u8(vget_low_u8(w0_lo), vget_low_u8(w1_lo)),
                                              vcombine_s8(vget_low_s8(x_lo), vget_low_s8(x_lo)));
                        acc_lo = vusmmlaq_s32(acc_lo, vcombine_u8(vget_high_u8(w0_lo), vget_high_u8(w1_lo)),
                                              vcombine_s8(vget_high_s8(x_lo), vget_high_s8(x_lo)));

                        acc_hi = vusmmlaq_s32(acc_hi, vcombine_u8(vget_low_u8(w0_hi), vget_low_u8(w1_hi)),
                                              vcombine_s8(vget_low_s8(x_hi), vget_low_s8(x_hi)));
                        acc_hi = vusmmlaq_s32(acc_hi, vcombine_u8(vget_high_u8(w0_hi), vget_high_u8(w1_hi)),
                                              vcombine_s8(vget_high_s8(x_hi), vget_high_s8(x_hi)));
                    }

                    sum_sc0  += s0a * vgetq_lane_s32(acc_lo, 0) + s0b * vgetq_lane_s32(acc_hi, 0);
                    sum_sc1  += s1a * vgetq_lane_s32(acc_lo, 2) + s1b * vgetq_lane_s32(acc_hi, 2);
                    const int32_t bs0 = x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1];
                    const int32_t bs1 = x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3];
                    sum_min0 += m0a * bs0 + m0b * bs1;
                    sum_min1 += m1a * bs0 + m1b * bs1;
                }
                tot0 += (fp16_to_fp32(wb0[b].d) * x_q8k[b].d) * static_cast<float>(sum_sc0) -
                        (fp16_to_fp32(wb0[b].dmin) * x_q8k[b].d) * static_cast<float>(sum_min0);
                tot1 += (fp16_to_fp32(wb1[b].d) * x_q8k[b].d) * static_cast<float>(sum_sc1) -
                        (fp16_to_fp32(wb1[b].dmin) * x_q8k[b].d) * static_cast<float>(sum_min1);
            }
            y_out[r + 0] = tot0;
            y_out[r + 1] = tot1;
        }
    }

    if (r < n_rows) {
        KernelTable dp{};
        fill_arm_dotprod_kernels(&dp);
        dp.gemv_rows(w_type, w_base + r * row_bytes, x_f32, x_q8k, x_q80,
                     y_out + r, n_rows - r, k, exact_zero_mask, is_cold_stream);
    }
}

} // namespace

void fill_arm_i8mm_kernels(KernelTable* tbl) noexcept {
    fill_arm_dotprod_kernels(tbl);
    tbl->backend_name = "arm64_neon_i8mm_smmla";
    tbl->gemv_rows    = &neon_i8mm_gemv_rows;
}

} // namespace moksha

#endif // __aarch64__ || _M_ARM64
