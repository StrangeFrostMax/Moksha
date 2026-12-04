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

void neon_base_gemv_rows(GgmlType w_type, const void* w_rows, const float* x_f32,
                         const block_q8_K* x_q8k, const block_q8_0* x_q80,
                         float* y_out, size_t n_rows, size_t k,
                         uint64_t exact_zero_mask, bool is_cold_stream) noexcept;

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

        if (w_type == GgmlType::TQ1_0) {
            static_assert(sizeof(block_tq1_0) == 54, "TQ1_0 block layout changed");
            static_assert(QK_K == 256, "TQ1_0 grouping assumes 256-value blocks");
            const auto* wb = reinterpret_cast<const block_tq1_0*>(wr);
            static constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
            const uint8x8_t v3  = vdup_n_u8(3);
            const int8x16_t one = vdupq_n_s8(1);
            float sum = 0.0f;
            for (size_t b = 0; b < k / 256; ++b) {
                const size_t q8_base = b * 8;
                if ((q8_base / 8) < 64 && ((exact_zero_mask >> (q8_base / 8)) & 1ULL)) continue;
                const float dw = fp16_to_fp32(wb[b].d);
                alignas(16) int8_t w256[256];
                // qs[0..31] -> group n, 32 trits at n*32 (same bytes reused for
                // all five groups, which is why the block is 54 B and not 80).
                const uint8x16_t qs0 = vld1q_u8(wb[b].qs + 0);
                const uint8x16_t qs1 = vld1q_u8(wb[b].qs + 16);
                for (int n = 0; n < 5; ++n) {
                    // The shift operand of vshrn_n_u16 is a compile-time immediate,
                    // so `n` must not appear inside it; it is always 8 here.
                    const uint8x16_t p = vdupq_n_u8(pow3[n]);
                    const uint8x16_t a = vmulq_u8(qs0, p);
                    const uint8x16_t c = vmulq_u8(qs1, p);
                    // vmulq_u8 above is the TRUNCATING byte multiply; the vmull_u8(x,3)
                    // below is the WIDENING one, so the two-step is exact. Operand
                    // order deliberately mirrors the PTQ1_0 branch directly beneath
                    // this one, which is known good on this runner: any difference
                    // between them would be in this code, not in the ISA.
                    const uint8x8_t alo = vshrn_n_u16(vmull_u8(vget_low_u8(a),  v3), 8);
                    const uint8x8_t ahi = vshrn_n_u16(vmull_u8(vget_high_u8(a), v3), 8);
                    const uint8x8_t clo = vshrn_n_u16(vmull_u8(vget_low_u8(c),  v3), 8);
                    const uint8x8_t chi = vshrn_n_u16(vmull_u8(vget_high_u8(c), v3), 8);
                    vst1q_s8(w256 + n * 32 + 0,
                             vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(alo, ahi)), one));
                    vst1q_s8(w256 + n * 32 + 16,
                             vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(clo, chi)), one));
                }
                // qs[32..47] -> group n, 16 trits at 160 + n*16.
                const uint8x16_t qt = vld1q_u8(wb[b].qs + 32);
                for (int n = 0; n < 5; ++n) {
                    const uint8x16_t t = vmulq_u8(qt, vdupq_n_u8(pow3[n]));
                    const uint8x8_t tlo = vshrn_n_u16(vmull_u8(vget_low_u8(t),  v3), 8);
                    const uint8x8_t thi = vshrn_n_u16(vmull_u8(vget_high_u8(t), v3), 8);
                    vst1q_s8(w256 + 160 + n * 16,
                             vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(tlo, thi)), one));
                }
                // qh[0..3] -> group n<4, 4 trits at 240 + n*4.
                for (int n = 0; n < 4; ++n) {
                    for (int h = 0; h < 4; ++h) {
                        const uint8_t q  = static_cast<uint8_t>(wb[b].qh[h] * pow3[n]);
                        const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                        w256[240 + n * 4 + h] = static_cast<int8_t>(xi - 1);
                    }
                }
                float bsum = 0.0f;
                for (int sub = 0; sub < 8; ++sub) {
                    const block_q8_0& xb = x_q80[q8_base + sub];
                    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w256 + sub * 32 + 0),  vld1q_s8(xb.qs + 0));
                    acc           = vdotq_s32(acc,            vld1q_s8(w256 + sub * 32 + 16), vld1q_s8(xb.qs + 16));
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

        if (w_type == GgmlType::Q4_0) {
            const auto* wb      = reinterpret_cast<const block_q4_0*>(wr);
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            const int8x16_t  b8  = vdupq_n_s8(8);
            float sum = 0.0f;
            for (size_t b = 0; b < k / 32; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d      = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const uint8x16_t q = vld1q_u8(wb[b].qs);
                const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m0f)), b8);
                const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), b8);
                int32x4_t acc      = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x_q80[b].qs + 0));
                acc                = vdotq_s32(acc,            w1, vld1q_s8(x_q80[b].qs + 16));
                sum += d * static_cast<float>(vaddvq_s32(acc));
            }
            y_out[r] = sum;
            continue;
        }

        if (w_type == GgmlType::Q5_K) {
            const auto* wb       = reinterpret_cast<const block_q5_K*>(wr);
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            const uint8x16_t b16 = vdupq_n_u8(16);
            float total = 0.0f;
            for (size_t b = 0; b < k / 256; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                const uint8x16_t qh0 = vld1q_u8(wb[b].qh + 0);
                const uint8x16_t qh1 = vld1q_u8(wb[b].qh + 16);
                int32_t sum_sc = 0, sum_min = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, mn0, sc1, mn1;
                    unpack_k4_arm(2 * chunk + 0, wb[b].scales, &sc0, &mn0);
                    unpack_k4_arm(2 * chunk + 1, wb[b].scales, &sc1, &mn1);
                    const uint8x16_t q0 = vld1q_u8(wb[b].qs + chunk * 32 + 0);
                    const uint8x16_t q1 = vld1q_u8(wb[b].qs + chunk * 32 + 16);
                    const uint8x16_t mk0 = vdupq_n_u8(static_cast<uint8_t>(1u << (2 * chunk + 0)));
                    const uint8x16_t mk1 = vdupq_n_u8(static_cast<uint8_t>(1u << (2 * chunk + 1)));
                    const uint8x16_t w0_lo = vorrq_u8(vandq_u8(q0, m0f), vandq_u8(vtstq_u8(qh0, mk0), b16));
                    const uint8x16_t w0_hi = vorrq_u8(vandq_u8(q1, m0f), vandq_u8(vtstq_u8(qh1, mk0), b16));
                    const uint8x16_t w1_lo = vorrq_u8(vshrq_n_u8(q0, 4), vandq_u8(vtstq_u8(qh0, mk1), b16));
                    const uint8x16_t w1_hi = vorrq_u8(vshrq_n_u8(q1, 4), vandq_u8(vtstq_u8(qh1, mk1), b16));

                    int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(w0_lo), vld1q_s8(x_q8k[b].qs + chunk * 64 + 0));
                    a0           = vdotq_s32(a0,             vreinterpretq_s8_u8(w0_hi), vld1q_s8(x_q8k[b].qs + chunk * 64 + 16));
                    int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(w1_lo), vld1q_s8(x_q8k[b].qs + chunk * 64 + 32));
                    a1           = vdotq_s32(a1,             vreinterpretq_s8_u8(w1_hi), vld1q_s8(x_q8k[b].qs + chunk * 64 + 48));
                    sum_sc  += sc0 * vaddvq_s32(a0) + sc1 * vaddvq_s32(a1);
                    sum_min += mn0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                               mn1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
            continue;
        }

        if (w_type == GgmlType::Q6_K) {
            const auto* wb       = reinterpret_cast<const block_q6_K*>(wr);
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            const uint8x16_t m30 = vdupq_n_u8(0x30);
            const int8x16_t  b32 = vdupq_n_s8(32);
            float total = 0.0f;
            for (size_t b = 0; b < k / 256; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum  = 0;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql = wb[b].ql + half * 64;
                    const uint8_t* qh = wb[b].qh + half * 32;
                    const int8_t*  sc = wb[b].scales + half * 8;
                    const int8_t*  xq = x_q8k[b].qs + half * 128;
                    for (int g = 0; g < 2; ++g) {
                        const uint8x16_t ql0 = vld1q_u8(ql + g * 16);
                        const uint8x16_t ql1 = vld1q_u8(ql + 32 + g * 16);
                        const uint8x16_t qhv = vld1q_u8(qh + g * 16);

                        const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m0f), vandq_u8(vshlq_n_u8(qhv, 4), m30))), b32);
                        const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m0f), vandq_u8(vshlq_n_u8(qhv, 2), m30))), b32);
                        const int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qhv, m30))), b32);
                        const int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(vshrq_n_u8(qhv, 2), m30))), b32);

                        const int32_t d0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq + g * 16)));
                        const int32_t d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(xq + 32 + g * 16)));
                        const int32_t d2 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w2, vld1q_s8(xq + 64 + g * 16)));
                        const int32_t d3 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w3, vld1q_s8(xq + 96 + g * 16)));
                        isum += sc[g] * d0 + sc[2 + g] * d1 + sc[4 + g] * d2 + sc[6 + g] * d3;
                    }
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
            continue;
        }

        neon_base_gemv_rows(w_type, wr, x_f32, x_q8k, x_q80, &y_out[r], 1, k,
                            exact_zero_mask, is_cold);
    }
}

MOKSHA_TARGET_DOTPROD void arm_dotprod_gemm_batch_rows(
    const KernelTable& kt, GgmlType w_type, const void* w_rows,
    const float* x_f32_batch, size_t x_f32_stride,
    const block_q8_K* x_q8k_batch, const block_q8_0* x_q80_batch,
    float* y_batch, size_t y_stride, size_t batch_m,
    size_t n_rows, size_t k, const uint64_t* zero_masks) noexcept {
    const size_t row_bytes  = ggml_row_bytes(w_type, k);
    const auto*  w_base     = static_cast<const uint8_t*>(w_rows);
    const size_t q8k_stride = (k % QK_K == 0) ? (k / QK_K) : 0;
    const size_t q80_stride = (k % QK8_0 == 0) ? (k / QK8_0) : 0;

    if (w_type == GgmlType::Q4_K && x_q8k_batch != nullptr) {
        const size_t nb      = k / 256;
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q4_K*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;

            for (size_t sb = 0; sb < nb; ++sb) {
                const float dw  = fp16_to_fp32(wb[sb].d);
                const float dmw = fp16_to_fp32(wb[sb].dmin);
                if (dw == 0.0f && dmw == 0.0f) continue;

                uint8_t sc[8], mn[8];
                int8x16_t wu_lo[8], wu_hi[8];
                for (int chunk = 0; chunk < 4; ++chunk) {
                    unpack_k4_arm(2 * chunk + 0, wb[sb].scales, &sc[2 * chunk + 0], &mn[2 * chunk + 0]);
                    unpack_k4_arm(2 * chunk + 1, wb[sb].scales, &sc[2 * chunk + 1], &mn[2 * chunk + 1]);
                    const uint8x16_t q0      = vld1q_u8(wb[sb].qs + chunk * 32 + 0);
                    const uint8x16_t q1      = vld1q_u8(wb[sb].qs + chunk * 32 + 16);
                    wu_lo[2 * chunk + 0]     = vreinterpretq_s8_u8(vandq_u8(q0, m0f));
                    wu_hi[2 * chunk + 0]     = vreinterpretq_s8_u8(vandq_u8(q1, m0f));
                    wu_lo[2 * chunk + 1]     = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                    wu_hi[2 * chunk + 1]     = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                }

                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    int32_t sum_sc = 0, sum_min = 0;
                    for (int sub = 0; sub < 8; ++sub) {
                        int32x4_t a = vdotq_s32(vdupq_n_s32(0), wu_lo[sub], vld1q_s8(xb.qs + sub * 32 + 0));
                        a           = vdotq_s32(a,             wu_hi[sub], vld1q_s8(xb.qs + sub * 32 + 16));
                        sum_sc  += sc[sub] * vaddvq_s32(a);
                        sum_min += mn[sub] * (xb.bsums[2 * sub + 0] + xb.bsums[2 * sub + 1]);
                    }
                    y_batch[t * y_stride + r] += (dw * xb.d) * static_cast<float>(sum_sc) -
                                                 (dmw * xb.d) * static_cast<float>(sum_min);
                }
            }
        }
        return;
    }

    if (w_type == GgmlType::Q8_0 && x_q80_batch != nullptr) {
        const size_t nb = k / 32;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q8_0*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const float dw = fp16_to_fp32(wb[b].d);
                if (dw == 0.0f) continue;
                const int8x16_t w0 = vld1q_s8(wb[b].qs + 0);
                const int8x16_t w1 = vld1q_s8(wb[b].qs + 16);
                const size_t sb    = b >> 3;
                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    int32x4_t a = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xb.qs + 0));
                    a           = vdotq_s32(a,             w1, vld1q_s8(xb.qs + 16));
                    y_batch[t * y_stride + r] += (dw * fp16_to_fp32(xb.d)) * static_cast<float>(vaddvq_s32(a));
                }
            }
        }
        return;
    }

    if (w_type == GgmlType::Q6_K && x_q8k_batch != nullptr) {
        const size_t nb      = k / 256;
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        const uint8x16_t m30 = vdupq_n_u8(0x30);
        const int8x16_t  b32 = vdupq_n_s8(32);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q6_K*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;
            for (size_t sb = 0; sb < nb; ++sb) {
                const float dw = fp16_to_fp32(wb[sb].d);
                if (dw == 0.0f) continue;
                int8x16_t w6[16];
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql = wb[sb].ql + half * 64;
                    const uint8_t* qh = wb[sb].qh + half * 32;
                    for (int g = 0; g < 2; ++g) {
                        const uint8x16_t ql0 = vld1q_u8(ql + g * 16);
                        const uint8x16_t ql1 = vld1q_u8(ql + 32 + g * 16);
                        const uint8x16_t qhv = vld1q_u8(qh + g * 16);
                        w6[half * 8 + g]     = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m0f), vandq_u8(vshlq_n_u8(qhv, 4), m30))), b32);
                        w6[half * 8 + 2 + g] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m0f), vandq_u8(vshlq_n_u8(qhv, 2), m30))), b32);
                        w6[half * 8 + 4 + g] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qhv, m30))), b32);
                        w6[half * 8 + 6 + g] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(vshrq_n_u8(qhv, 2), m30))), b32);
                    }
                }
                const int8_t* sc = wb[sb].scales;
                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    int32_t isum = 0;
                    for (int sub = 0; sub < 16; ++sub) {
                        const int32_t d = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w6[sub], vld1q_s8(xb.qs + sub * 16)));
                        isum += sc[sub] * d;
                    }
                    y_batch[t * y_stride + r] += (dw * xb.d) * static_cast<float>(isum);
                }
            }
        }
        return;
    }

    for (size_t b = 0; b < batch_m; ++b) {
        kt.gemv_rows(w_type, w_rows,
                     x_f32_batch ? (x_f32_batch + b * x_f32_stride) : nullptr,
                     x_q8k_batch ? (x_q8k_batch + b * q8k_stride) : nullptr,
                     x_q80_batch ? (x_q80_batch + b * q80_stride) : nullptr,
                     y_batch + b * y_stride, n_rows, k,
                     zero_masks ? zero_masks[b] : 0ULL, false);
    }
}

} // namespace

void arm_gemm_batch_rows(const KernelTable& kt, GgmlType w_type, const void* w_rows,
                         const float* x_f32_batch, size_t x_f32_stride,
                         const block_q8_K* x_q8k_batch, const block_q8_0* x_q80_batch,
                         float* y_batch, size_t y_stride, size_t batch_m,
                         size_t n_rows, size_t k, const uint64_t* zero_masks) noexcept {
    if (kt.gemv_rows == &neon_base_gemv_rows) {
        const size_t q8k_stride = (k % QK_K == 0) ? (k / QK_K) : 0;
        const size_t q80_stride = (k % QK8_0 == 0) ? (k / QK8_0) : 0;
        for (size_t b = 0; b < batch_m; ++b) {
            kt.gemv_rows(w_type, w_rows,
                         x_f32_batch ? (x_f32_batch + b * x_f32_stride) : nullptr,
                         x_q8k_batch ? (x_q8k_batch + b * q8k_stride) : nullptr,
                         x_q80_batch ? (x_q80_batch + b * q80_stride) : nullptr,
                         y_batch + b * y_stride, n_rows, k,
                         zero_masks ? zero_masks[b] : 0ULL, false);
        }
        return;
    }
    arm_dotprod_gemm_batch_rows(kt, w_type, w_rows, x_f32_batch, x_f32_stride,
                                x_q8k_batch, x_q80_batch, y_batch, y_stride,
                                batch_m, n_rows, k, zero_masks);
}

void fill_arm_dotprod_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name   = "arm64_neon_dotprod_vtbl";
    tbl->quantize_q8_K  = &neon_quantize_row_q8_K;
    tbl->quantize_q8_0  = &neon_quantize_row_q8_0;
    tbl->gemv_rows      = &arm_dotprod_gemv_rows;
    tbl->rmsnorm        = &neon_rmsnorm;
    tbl->rope_inplace   = &neon_rope_inplace;
    tbl->act_fused      = &neon_act_fused;
    tbl->fused_gate_up  = &neon_fused_gate_up;
}

} // namespace moksha

#endif // __aarch64__ || _M_ARM64
