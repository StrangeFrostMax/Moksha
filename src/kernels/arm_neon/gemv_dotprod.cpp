#if defined(__aarch64__) || defined(_M_ARM64)

#include "src/kernels/dispatch.h"
#include <arm_neon.h>
#include <cstring>

namespace moksha {

void neon_rmsnorm(float* dst, const float* x, const float* weight, size_t d, float eps) noexcept;
void neon_rope_inplace(float* qk, uint32_t n_heads, uint32_t head_dim, uint32_t rope_dim,
                       uint32_t pos, float freq_base, bool neox_style) noexcept;
void neon_act_fused(ActKind kind, const float* gate, const float* up, float* out, size_t n,
                    float swiglu_limit) noexcept;
void neon_fused_gate_up(const KernelTable& kt, GgmlType gate_t, const void* w_gate,
                        GgmlType up_t, const void* w_up,
                        const float* x_f32, const block_q8_K* x_q8k, const block_q8_0* x_q80,
                        ActKind act, float* hidden_out, size_t ffn_dim, size_t n_embd,
                        uint64_t x_zero_mask, bool is_cold_stream) noexcept;

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_TARGET_DOTPROD __attribute__((target("+dotprod")))
#else
#define MOKSHA_TARGET_DOTPROD
#endif

MOKSHA_FORCE_INLINE void unpack_k4_arm(int j, const uint8_t* q, uint8_t* d, uint8_t* m) noexcept {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

MOKSHA_TARGET_DOTPROD void arm_dotprod_gemv_rows(GgmlType w_type, const void* w_rows,
                                                 const float* x_f32, const block_q8_K* x_q8k,
                                                 const block_q8_0* x_q80, float* y_out,
                                                 size_t n_rows, size_t k,
                                                 uint64_t exact_zero_mask, bool is_cold) noexcept {
    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);

    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* wr = w_base + r * row_bytes;

        if (w_type == GgmlType::Q8_0) {
            const auto* wb = reinterpret_cast<const block_q8_0*>(wr);
            float sum = 0.0f;
            for (size_t b = 0; b < k / 32; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                int32x4_t acc0 = vdupq_n_s32(0);
                int32x4_t acc1 = vdupq_n_s32(0);
                acc0 = vdotq_s32(acc0, vld1q_s8(wb[b].qs + 0),  vld1q_s8(x_q80[b].qs + 0));
                acc1 = vdotq_s32(acc1, vld1q_s8(wb[b].qs + 16), vld1q_s8(x_q80[b].qs + 16));
                sum += d * static_cast<float>(vaddvq_s32(vaddq_s32(acc0, acc1)));
            }
            y_out[r] = sum;
            continue;
        }

        if (w_type == GgmlType::IQ4_NL) {
            const auto* wb = reinterpret_cast<const block_iq4_nl*>(wr);
            const int8x16_t lut = vld1q_s8(kValuesIQ4NL);
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            float sum = 0.0f;
            for (size_t b = 0; b < k / 32; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const uint8x16_t q = vld1q_u8(wb[b].qs);
                // 1-cycle NEON vqtbl1q_s8 codebook lookup!
                const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(q, m0f));
                const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x_q80[b].qs + 0));
                acc           = vdotq_s32(acc,            w1, vld1q_s8(x_q80[b].qs + 16));
                sum += d * static_cast<float>(vaddvq_s32(acc));
            }
            y_out[r] = sum;
            continue;
        }

        if (w_type == GgmlType::IQ4_XS) {
            const auto* wb = reinterpret_cast<const block_iq4_xs*>(wr);
            const int8x16_t lut  = vld1q_s8(kValuesIQ4NL);
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            float sum = 0.0f;
            for (size_t b = 0; b < k / 256; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((wb[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((wb[b].scales_h >> (2 * ib)) & 3) << 4);
                    const uint8x16_t q = vld1q_u8(wb[b].qs + ib * 16);
                    const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(q, m0f));
                    const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x_q8k[b].qs + ib * 32 + 0));
                    acc           = vdotq_s32(acc,            w1, vld1q_s8(x_q8k[b].qs + ib * 32 + 16));
                    isum += (ls - 32) * vaddvq_s32(acc);
                }
                sum += d * static_cast<float>(isum);
            }
            y_out[r] = sum;
            continue;
        }

        if (w_type == GgmlType::Q4_K) {
            const auto* wb = reinterpret_cast<const block_q4_K*>(wr);
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            float total = 0.0f;
            for (size_t b = 0; b < k / 256; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                int32_t sum_sc = 0, sum_min = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, mn0, sc1, mn1;
                    unpack_k4_arm(2 * chunk + 0, wb[b].scales, &sc0, &mn0);
                    unpack_k4_arm(2 * chunk + 1, wb[b].scales, &sc1, &mn1);
                    const uint8x16_t q0 = vld1q_u8(wb[b].qs + chunk * 32 + 0);
                    const uint8x16_t q1 = vld1q_u8(wb[b].qs + chunk * 32 + 16);
                    int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m0f)), vld1q_s8(x_q8k[b].qs + chunk * 64 + 0));
                    a0           = vdotq_s32(a0,             vreinterpretq_s8_u8(vandq_u8(q1, m0f)), vld1q_s8(x_q8k[b].qs + chunk * 64 + 16));
                    int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), vld1q_s8(x_q8k[b].qs + chunk * 64 + 32));
                    a1           = vdotq_s32(a1,             vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), vld1q_s8(x_q8k[b].qs + chunk * 64 + 48));
                    sum_sc  += sc0 * vaddvq_s32(a0) + sc1 * vaddvq_s32(a1);
                    sum_min += mn0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                               mn1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
            continue;
        }

        if (w_type == GgmlType::Q1_0 || w_type == GgmlType::PQ1_0) {
            const size_t blck_q8 = (w_type == GgmlType::Q1_0) ? 4 : 2;
            const size_t n_wb    = k / (blck_q8 * 32);
            const size_t wb_sz   = (w_type == GgmlType::Q1_0) ? sizeof(block_q1_0) : sizeof(block_pq1_0);
            const uint8x16_t bmask = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
            const int8x16_t pos1   = vdupq_n_s8(1);
            const int8x16_t neg1   = vdupq_n_s8(-1);
            float sum = 0.0f;
            for (size_t b = 0; b < n_wb; ++b) {
                const size_t q8_base = b * blck_q8;
                if ((q8_base / 8) < 64 && ((exact_zero_mask >> (q8_base / 8)) & 1ULL)) continue;
                const uint8_t* bp = wr + b * wb_sz;
                uint16_t d_bits;
                std::memcpy(&d_bits, bp, sizeof(uint16_t));
                const float dw = fp16_to_fp32(d_bits);
                const uint8_t* qs = bp + 2;
                float bsum = 0.0f;
                for (size_t sub = 0; sub < blck_q8; ++sub) {
                    const block_q8_0& xb = x_q80[q8_base + sub];
                    const uint8_t* qsub  = qs + sub * 4;
                    const uint8x16_t r0 = vcombine_u8(vdup_n_u8(qsub[0]), vdup_n_u8(qsub[1]));
                    const uint8x16_t r1 = vcombine_u8(vdup_n_u8(qsub[2]), vdup_n_u8(qsub[3]));
                    const int8x16_t w0  = vbslq_s8(vtstq_u8(r0, bmask), pos1, neg1);
                    const int8x16_t w1  = vbslq_s8(vtstq_u8(r1, bmask), pos1, neg1);
                    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xb.qs + 0));
                    acc           = vdotq_s32(acc,            w1, vld1q_s8(xb.qs + 16));
                    bsum += fp16_to_fp32(xb.d) * static_cast<float>(vaddvq_s32(acc));
                }
                sum += dw * bsum;
            }
            y_out[r] = sum;
            continue;
        }

        if (w_type == GgmlType::Q2_0 || w_type == GgmlType::PQ2_0) {
            const size_t blck_q8 = (w_type == GgmlType::PQ2_0) ? 4 : 2;
            const size_t n_wb    = k / (blck_q8 * 32);
            const size_t wb_sz   = (w_type == GgmlType::PQ2_0) ? sizeof(block_pq2_0) : sizeof(block_q2_0);
            const uint8x8_t m03  = vdup_n_u8(0x03);
            const int8x16_t one  = vdupq_n_s8(1);
            float sum = 0.0f;
            for (size_t b = 0; b < n_wb; ++b) {
                const size_t q8_base = b * blck_q8;
                if ((q8_base / 8) < 64 && ((exact_zero_mask >> (q8_base / 8)) & 1ULL)) continue;
                const uint8_t* bp = wr + b * wb_sz;
                uint16_t d_bits;
                std::memcpy(&d_bits, bp, sizeof(uint16_t));
                const float dw = fp16_to_fp32(d_bits);
                const uint8_t* qs = bp + 2;
                float bsum = 0.0f;
                for (size_t sub = 0; sub < blck_q8; ++sub) {
                    const block_q8_0& xb = x_q80[q8_base + sub];
                    const uint8x8_t raw  = vld1_u8(qs + sub * 8);
                    const uint8x8_t c0   = vand_u8(raw, m03);
                    const uint8x8_t c1   = vand_u8(vshr_n_u8(raw, 2), m03);
                    const uint8x8_t c2   = vand_u8(vshr_n_u8(raw, 4), m03);
                    const uint8x8_t c3   = vshr_n_u8(raw, 6);
                    const uint8x8x2_t z01 = vzip_u8(c0, c1);
                    const uint8x8x2_t z23 = vzip_u8(c2, c3);
                    const uint16x4x2_t p0 = vzip_u16(vreinterpret_u16_u8(z01.val[0]), vreinterpret_u16_u8(z23.val[0]));
                    const uint16x4x2_t p1 = vzip_u16(vreinterpret_u16_u8(z01.val[1]), vreinterpret_u16_u8(z23.val[1]));
                    const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u16(vcombine_u16(p0.val[0], p0.val[1])), one);
                    const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u16(vcombine_u16(p1.val[0], p1.val[1])), one);
                    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xb.qs + 0));
                    acc           = vdotq_s32(acc,            w1, vld1q_s8(xb.qs + 16));
                    bsum += fp16_to_fp32(xb.d) * static_cast<float>(vaddvq_s32(acc));
                }
                sum += dw * bsum;
            }
            y_out[r] = sum;
            continue;
        }

        if (w_type == GgmlType::PTQ1_0) {
            const auto* wb = reinterpret_cast<const block_ptq1_0*>(wr);
            static constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
            const uint8x8_t v3  = vdup_n_u8(3);
            const int8x16_t one = vdupq_n_s8(1);
            float sum = 0.0f;
            for (size_t b = 0; b < k / 128; ++b) {
                const size_t q8_base = b * 4;
                if ((q8_base / 8) < 64 && ((exact_zero_mask >> (q8_base / 8)) & 1ULL)) continue;
                const float dw = fp16_to_fp32(wb[b].d);
                alignas(16) int8_t w128[128];
                const uint8x16_t qs0 = vld1q_u8(wb[b].qs);
                for (int n = 0; n < 5; ++n) {
                    const uint8x16_t q8 = vmulq_u8(qs0, vdupq_n_u8(pow3[n]));
                    const uint8x8_t  lo = vshrn_n_u16(vmull_u8(vget_low_u8(q8),  v3), 8);
                    const uint8x8_t  hi = vshrn_n_u16(vmull_u8(vget_high_u8(q8), v3), 8);
                    vst1q_s8(w128 + n * 16, vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(lo, hi)), one));
                }
                const uint8x8_t qs1 = vld1_u8(wb[b].qs + 16);
                for (int n = 0; n < 5; ++n) {
                    const uint8x8_t q8 = vmul_u8(qs1, vdup_n_u8(pow3[n]));
                    const uint8x8_t xi = vshrn_n_u16(vmull_u8(q8, v3), 8);
                    vst1_s8(w128 + 80 + n * 8, vsub_s8(vreinterpret_s8_u8(xi), vget_low_s8(one)));
                }
                for (int n = 0; n < 4; ++n) {
                    for (int h = 0; h < 2; ++h) {
                        const uint8_t q  = static_cast<uint8_t>(wb[b].qh[h] * pow3[n]);
                        const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                        w128[120 + n * 2 + h] = static_cast<int8_t>(xi - 1);
                    }
                }
                float bsum = 0.0f;
                for (int sub = 0; sub < 4; ++sub) {
                    const block_q8_0& xb = x_q80[q8_base + sub];
                    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w128 + sub * 32 + 0),  vld1q_s8(xb.qs + 0));
                    acc           = vdotq_s32(acc,            vld1q_s8(w128 + sub * 32 + 16), vld1q_s8(xb.qs + 16));
                    bsum += fp16_to_fp32(xb.d) * static_cast<float>(vaddvq_s32(acc));
                }
                sum += dw * bsum;
            }
            y_out[r] = sum;
            continue;
        }

        get_scalar_kernels().gemv_rows(w_type, wr, x_f32, x_q8k, x_q80, &y_out[r], 1, k,
                                       exact_zero_mask, is_cold);
    }
}

} // namespace

void fill_arm_dotprod_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name  = "arm64_neon_dotprod_vtbl";
    tbl->gemv_rows     = &arm_dotprod_gemv_rows;
    tbl->rmsnorm       = &neon_rmsnorm;
    tbl->rope_inplace  = &neon_rope_inplace;
    tbl->act_fused     = &neon_act_fused;
    tbl->fused_gate_up = &neon_fused_gate_up;
}

} // namespace moksha

#endif // __aarch64__ || _M_ARM64
