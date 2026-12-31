#if defined(__x86_64__) || defined(_M_X64)

#include "src/kernels/dispatch.h"
#include "src/kernels/ggml_iq_tables.h"
#include <immintrin.h>

namespace moksha {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_TARGET_AVX2 __attribute__((target("avx2,fma,f16c,bmi2")))
#else
#define MOKSHA_TARGET_AVX2
#endif

MOKSHA_TARGET_AVX2 inline int32_t hsum256_i32(__m256i v) noexcept {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s  = _mm_add_epi32(lo, hi);
    s          = _mm_hadd_epi32(s, s);
    s          = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// ---------------------------------------------------------------------------
// TQ1_0 trit LUT.
//
// A TQ1_0 byte holds five base-3 digits, so digit n of a byte is a pure
// function of (n, byte):
//
//     q          = (uint8_t)(byte * 3^n)      // deliberate uint8_t wrap
//     magnitude  = ((uint16_t)q * 3u) >> 8    // 0..2
//
// Precomputing it turns two multiplies and a shift per weight into a gather --
// and, more importantly, the table IS the reference expression evaluated once,
// so the kernel cannot disagree with ref_scalar by a rounding differently
// computed digit. The table is built once on first use and never written again.
// ---------------------------------------------------------------------------
MOKSHA_FORCE_INLINE const uint8_t (*trit_byte_lut() noexcept)[256] {
    struct Table {
        uint8_t v[5][256];
        Table() noexcept {
            static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
            for (int n = 0; n < 5; ++n) {
                for (int byte = 0; byte < 256; ++byte) {
                    const uint8_t  q = static_cast<uint8_t>(byte * kPow3[n]);
                    v[n][byte]       = static_cast<uint8_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                }
            }
        }
    };
    static const Table table{};
    return table.v;
}

MOKSHA_FORCE_INLINE void unpack_q3_sc(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
    for (int j = 0; j < 8; ++j) {
        const uint8_t lo0 = scales[j] & 0x0F;
        const uint8_t lo1 = scales[j] >> 4;
        const uint8_t hi0 = (scales[8 + (j % 4)] >> (2 * (j / 4))) & 3;
        const uint8_t hi1 = (scales[8 + (j % 4)] >> (2 * (j / 4 + 2))) & 3;
        out_sc[j]     = static_cast<int8_t>((lo0 | (hi0 << 4)) - 32);
        out_sc[j + 8] = static_cast<int8_t>((lo1 | (hi1 << 4)) - 32);
    }
}

} // namespace

// ============================================================================
// Demoscene In-Register _mm256_shuffle_epi8 (vpshufb) LUT Kernels
// Decodes 32 non-linear IQ4_NL codebook weights in 1 single clock cycle, and
// vectorizes Q2_K / Q3_K sub-4-bit bitplane unpacking + dot products!
// ============================================================================
MOKSHA_TARGET_AVX2 bool avx2_lut_gemv_rows(GgmlType w_type, const void* w_rows,
                                           const block_q8_K* x_q8k, const block_q8_0* x_q80,
                                           float* y_out, size_t n_rows, size_t k,
                                           uint64_t exact_zero_mask) noexcept {
    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);
    const __m256i ones16   = _mm256_set1_epi16(1);

    if (w_type == GgmlType::IQ4_NL) {
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL));
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
        const size_t nb      = k / 32;

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_iq4_nl*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d     = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                const __m256i idx = _mm256_set_m128i(qhi, qlo);

                // 1-cycle 32-way parallel codebook lookup via vpshufb!
                const __m256i w_s8 = _mm256_shuffle_epi8(lut256, idx);
                const __m256i x_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));

                // Exact saturation-free s8 * s8 dot product (|kValuesIQ4NL| <= 127, |x_s8| <= 127)
                const __m256i aw  = _mm256_abs_epi8(w_s8);
                const __m256i sx  = _mm256_sign_epi8(x_s8, w_s8);
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
                total += d * static_cast<float>(hsum256_i32(p32));
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::IQ4_XS) {
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL));
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
        const size_t nb      = k / 256;

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_iq4_xs*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d  = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum   = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((wb[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((wb[b].scales_h >> (2 * ib)) & 3) << 4);
                    const int sc = ls - 32;
                    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs + ib * 16));
                    const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                    const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                    const __m256i idx = _mm256_set_m128i(qhi, qlo);

                    const __m256i w_s8 = _mm256_shuffle_epi8(lut256, idx);
                    const __m256i x_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + ib * 32));
                    const __m256i aw   = _mm256_abs_epi8(w_s8);
                    const __m256i sx   = _mm256_sign_epi8(x_s8, w_s8);
                    const __m256i p32  = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
                    isum += sc * hsum256_i32(p32);
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q4_1) {
        const __m256i ones8 = _mm256_set1_epi8(1);
        const size_t nb     = k / 32;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q4_1*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float dw    = fp16_to_fp32(wb[b].d);
                const float mw    = fp16_to_fp32(wb[b].m);
                const float dx    = fp16_to_fp32(x_q80[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                const __m256i wu  = _mm256_set_m128i(qhi, qlo);
                const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));

                const int32_t u_dot = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, xv), ones16));
                const int32_t x_sum = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
                total += (dw * dx) * static_cast<float>(u_dot) + (mw * dx) * static_cast<float>(x_sum);
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q5_0 || w_type == GgmlType::Q5_1) {
        const __m256i shuf_qh = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
        const __m256i bit_sel = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
        const __m256i bit16 = _mm256_set1_epi8(0x10);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const size_t nb     = k / 32;

        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_base + r * row_bytes;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                float dw = 0.0f, mw = 0.0f;
                uint32_t qh_u32 = 0;
                const uint8_t* qs_ptr = nullptr;
                if (w_type == GgmlType::Q5_0) {
                    const auto* wb = reinterpret_cast<const block_q5_0*>(wr) + b;
                    dw = fp16_to_fp32(wb->d);
                    std::memcpy(&qh_u32, wb->qh, sizeof(uint32_t));
                    qs_ptr = wb->qs;
                } else {
                    const auto* wb = reinterpret_cast<const block_q5_1*>(wr) + b;
                    dw = fp16_to_fp32(wb->d);
                    mw = fp16_to_fp32(wb->m);
                    std::memcpy(&qh_u32, wb->qh, sizeof(uint32_t));
                    qs_ptr = wb->qs;
                }
                const float dx    = fp16_to_fp32(x_q80[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_ptr));
                const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                const __m256i wu4 = _mm256_set_m128i(qhi, qlo);

                const __m256i qhv  = _mm256_set1_epi32(static_cast<int32_t>(qh_u32));
                const __m256i qhb  = _mm256_shuffle_epi8(qhv, shuf_qh);
                const __m256i hi5  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhb, bit_sel), bit_sel), bit16);
                const __m256i wu5  = _mm256_or_si256(wu4, hi5);
                const __m256i xv   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));

                const int32_t u_dot = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu5, xv), ones16));
                const int32_t x_sum = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
                if (w_type == GgmlType::Q5_0) {
                    total += (dw * dx) * static_cast<float>(u_dot - 16 * x_sum);
                } else {
                    total += (dw * dx) * static_cast<float>(u_dot) + (mw * dx) * static_cast<float>(x_sum);
                }
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::TQ2_0) {
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        const size_t nb     = k / 256;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_tq2_0*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum = 0;
                for (int chunk = 0; chunk < 2; ++chunk) {
                    const __m256i qp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    for (int shift = 0; shift < 4; ++shift) {
                        const int sb0    = chunk * 8 + shift * 2;
                        const __m256i wu = _mm256_and_si256(_mm256_srli_epi16(qp, 2 * shift), mask2);
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + sb0 * 16));
                        const int32_t ud = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, xv), ones16));
                        isum += ud - (x_q8k[b].bsums[sb0] + x_q8k[b].bsums[sb0 + 1]);
                    }
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q2_K) {
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        const size_t nb     = k / 256;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q2_K*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                int32_t sum_sc = 0, sum_min = 0;

                for (int chunk = 0; chunk < 2; ++chunk) {
                    const __m256i qp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    for (int shift = 0; shift < 4; ++shift) {
                        const int sb0 = chunk * 8 + shift * 2 + 0;
                        const int sb1 = chunk * 8 + shift * 2 + 1;
                        const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(qp, 2 * shift), mask2);
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + sb0 * 16));
                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv), ones16);

                        __m128i plo = _mm256_castsi256_si128(p32);
                        __m128i phi = _mm256_extracti128_si256(p32, 1);
                        plo = _mm_hadd_epi32(plo, plo);
                        plo = _mm_hadd_epi32(plo, plo);
                        phi = _mm_hadd_epi32(phi, phi);
                        phi = _mm_hadd_epi32(phi, phi);

                        sum_sc  += (wb[b].scales[sb0] & 0x0F) * _mm_cvtsi128_si32(plo) +
                                   (wb[b].scales[sb1] & 0x0F) * _mm_cvtsi128_si32(phi);
                        sum_min += (wb[b].scales[sb0] >> 4) * x_q8k[b].bsums[sb0] +
                                   (wb[b].scales[sb1] >> 4) * x_q8k[b].bsums[sb1];
                    }
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q3_K) {
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        const __m256i val4  = _mm256_set1_epi8(4);
        const size_t nb     = k / 256;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q3_K*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int8_t sc[16];
                unpack_q3_sc(wb[b].scales, sc);
                const __m256i hmv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].hmask));
                int32_t isum = 0;

                for (int chunk = 0; chunk < 2; ++chunk) {
                    const __m256i qp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    for (int shift = 0; shift < 4; ++shift) {
                        const int sb0 = chunk * 8 + shift * 2 + 0;
                        const int sb1 = chunk * 8 + shift * 2 + 1;
                        const __m256i hbit = _mm256_set1_epi8(static_cast<char>(1u << (chunk * 4 + shift)));
                        const __m256i hi   = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hmv, hbit), hbit), val4);
                        const __m256i wu3  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qp, 2 * shift), mask2), hi);
                        const __m256i xv   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + sb0 * 16));
                        const __m256i p32  = _mm256_madd_epi16(_mm256_maddubs_epi16(wu3, xv), ones16);

                        __m128i plo = _mm256_castsi256_si128(p32);
                        __m128i phi = _mm256_extracti128_si256(p32, 1);
                        plo = _mm_hadd_epi32(plo, plo);
                        plo = _mm_hadd_epi32(plo, plo);
                        phi = _mm_hadd_epi32(phi, phi);
                        phi = _mm_hadd_epi32(phi, phi);

                        const int32_t d0 = _mm_cvtsi128_si32(plo) - 4 * x_q8k[b].bsums[sb0];
                        const int32_t d1 = _mm_cvtsi128_si32(phi) - 4 * x_q8k[b].bsums[sb1];
                        isum += sc[sb0] * d0 + sc[sb1] * d1;
                    }
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
        }
        return true;
    }

    // ========================================================================
    // PrismML Bonsai 1-bit / 2-bit / Ternary Quantized Kernels (Q1_0, PQ1_0, Q2_0, PQ2_0, PTQ1_0)
    // ========================================================================
    if (w_type == GgmlType::Q1_0 || w_type == GgmlType::PQ1_0) {
        const __m256i shuf_b = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
        const __m256i bit_sel = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
        const __m256i zero8 = _mm256_setzero_si256();
        const __m256i ones8 = _mm256_set1_epi8(1);
        const size_t blck   = (w_type == GgmlType::Q1_0) ? 128 : 64;
        const size_t n_sub  = blck / 32;
        const size_t nb     = k / blck;

        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_base + r * row_bytes;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const size_t sb256 = (b * blck) / 256;
                if (sb256 < 64 && ((exact_zero_mask >> sb256) & 1ULL)) continue;
                uint16_t d_bits = 0;
                const uint8_t* qs_base = nullptr;
                if (w_type == GgmlType::Q1_0) {
                    const auto* wb = reinterpret_cast<const block_q1_0*>(wr) + b;
                    d_bits  = wb->d;
                    qs_base = wb->qs;
                } else {
                    const auto* wb = reinterpret_cast<const block_pq1_0*>(wr) + b;
                    d_bits  = wb->d;
                    qs_base = wb->qs;
                }
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits)));

                for (size_t sub = 0; sub < n_sub; ++sub) {
                    const block_q8_0& xb = x_q80[b * n_sub + sub];
                    const float dx       = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    uint16_t b_lo = 0, b_hi = 0;
                    std::memcpy(&b_lo, qs_base + sub * 4 + 0, 2);
                    std::memcpy(&b_hi, qs_base + sub * 4 + 2, 2);
                    const __m256i raw = _mm256_set_m128i(_mm_cvtsi32_si128(b_hi), _mm_cvtsi32_si128(b_lo));
                    const __m256i rep = _mm256_shuffle_epi8(raw, shuf_b);
                    // bit == 0 -> cmpeq == 0xFF (-1), (-1)|1 == -1; bit == 1 -> cmpeq == 0, 0|1 == +1!
                    const __m256i w_s8 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep, bit_sel), zero8), ones8);
                    const __m256i xv   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const __m256i p32  = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, _mm256_sign_epi8(xv, w_s8)), ones16);
                    total += (dw * dx) * static_cast<float>(hsum256_i32(p32));
                }
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q2_0 || w_type == GgmlType::PQ2_0) {
        const __m128i m03   = _mm_set1_epi8(0x03);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const size_t blck   = (w_type == GgmlType::PQ2_0) ? 128 : 64;
        const size_t n_sub  = blck / 32;
        const size_t nb     = k / blck;

        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_base + r * row_bytes;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const size_t sb256 = (b * blck) / 256;
                if (sb256 < 64 && ((exact_zero_mask >> sb256) & 1ULL)) continue;
                uint16_t d_bits = 0;
                const uint8_t* qs_base = nullptr;
                if (w_type == GgmlType::PQ2_0) {
                    const auto* wb = reinterpret_cast<const block_pq2_0*>(wr) + b;
                    d_bits  = wb->d;
                    qs_base = wb->qs;
                } else {
                    const auto* wb = reinterpret_cast<const block_q2_0*>(wr) + b;
                    d_bits  = wb->d;
                    qs_base = wb->qs;
                }
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits)));

                for (size_t sub = 0; sub < n_sub; ++sub) {
                    const block_q8_0& xb = x_q80[b * n_sub + sub];
                    const float dx       = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    const __m128i q8     = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_base + sub * 8));
                    const __m128i s0     = _mm_and_si128(q8, m03);
                    const __m128i s1     = _mm_and_si128(_mm_srli_epi16(q8, 2), m03);
                    const __m128i s2     = _mm_and_si128(_mm_srli_epi16(q8, 4), m03);
                    const __m128i s3     = _mm_and_si128(_mm_srli_epi16(q8, 6), m03);
                    const __m128i p01    = _mm_unpacklo_epi8(s0, s1);
                    const __m128i p23    = _mm_unpacklo_epi8(s2, s3);
                    const __m256i wu2    = _mm256_set_m128i(_mm_unpackhi_epi16(p01, p23),
                                                            _mm_unpacklo_epi16(p01, p23));
                    const __m256i xv     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));

                    const int32_t u_dot = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu2, xv), ones16));
                    const int32_t x_sum = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
                    total += (dw * dx) * static_cast<float>(u_dot - x_sum);
                }
            }
            y_out[r] = total;
        }
        return true;
    }

    // ========================================================================
    // TQ1_0 — BitNet's 256-value ternary block, and the only format in the type
    // enum with no vector dot at all. It fell through to ref_scalar, which
    // dequantises all 256 weights to f32 and multiplies them: the exact
    // anti-pattern this file exists to delete, on the format whose dot is the
    // cheapest of any here (one f16 scale, no bias term, no auxiliary sum(x)
    // sidecar, and no multiply in the inner loop).
    //
    // Layout (54 B) — note the 48 base-3 bytes are REUSED across digit groups,
    // which is what makes the block fit in 54 bytes:
    //
    //   qs[0..31]  -> group n, 32 trits each, at n*32          (160 trits)
    //   qs[32..47] -> group n, 16 trits each, at 160 + n*16     ( 80 trits)
    //   qh[0..3]   -> group n<4, 4 trits each, at 240 + n*4     ( 16 trits)
    //
    // x_q8_K supplies 256 int8 values with ONE scale per block, so the whole
    // block reduces to one integer sum and a single multiply — bit-identical to
    // the reference, whose per-element `xi = u - 1` sum is the same integer
    // value computed in a different order (both fit int32: |xi*x| <= 128, and
    // 256 of those is 32768).
    //
    // x is never negated: `maddubs` takes an UNSIGNED first operand, so the 0..2
    // magnitude rides there and subtracting sum(x) applies the -1. That also
    // keeps x = -128 exact, which a sign_epi8 trick cannot.
    // ========================================================================
    if (w_type == GgmlType::TQ1_0) {
        static_assert(sizeof(block_tq1_0) == 54, "TQ1_0 block layout changed");
        static_assert(QK_K == 256, "TQ1_0 grouping assumes 256-value blocks");
        static constexpr uint16_t kPow3[5] = {1, 3, 9, 27, 81};
        const __m256i ones8      = _mm256_set1_epi8(1);
        const uint8_t (*lut)[256] = trit_byte_lut();
        const size_t nb           = k / 256;
        alignas(32) uint8_t u_trits[256];

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_tq1_0*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[b].d)));
                const float dx = x_q8k[b].d;
                const int8_t* xq = x_q8k[b].qs;

                // SIMD base-3 unpack, the same two-step the PTQ1_0 path above
                // uses: widen to 16-bit lanes, multiply by 3^n, mask to a byte,
                // multiply by 3 and take the high half. That is exactly
                // ((uint8_t)(byte*3^n) * 3) >> 8, i.e. the reference magnitude,
                // computed 16 lanes at a time instead of 1.
                {
                    // _mm_cvtepu8_epi16 widens EIGHT bytes to eight i16 lanes, so
                    // the 32 bytes of qs[0..31] need four loads and two packus.
                    const __m128i m_byte = _mm_set1_epi16(0x00FF);
                    const __m128i mul3   = _mm_set1_epi16(3);
                    const __m128i q0 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 0)));
                    const __m128i q1 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 8)));
                    const __m128i q2 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 16)));
                    const __m128i q3 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 24)));
                    const __m128i q4 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 32)));
                    const __m128i q5 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 40)));
                    for (int n = 0; n < 5; ++n) {
                        const __m128i p = _mm_set1_epi16(static_cast<short>(kPow3[n]));
                        const auto mag = [&](const __m128i q) {
                            return _mm_srli_epi16(
                                _mm_mullo_epi16(
                                    _mm_and_si128(_mm_mullo_epi16(q, p), m_byte), mul3), 8);
                        };
                        _mm_store_si128(reinterpret_cast<__m128i*>(u_trits + n * 32 + 0),
                                        _mm_packus_epi16(mag(q0), mag(q1)));
                        _mm_store_si128(reinterpret_cast<__m128i*>(u_trits + n * 32 + 16),
                                        _mm_packus_epi16(mag(q2), mag(q3)));
                        _mm_store_si128(reinterpret_cast<__m128i*>(u_trits + 160 + n * 16),
                                        _mm_packus_epi16(mag(q4), mag(q5)));
                    }
                    for (int n = 0; n < 4; ++n) {
                        const uint8_t g = lut[n][wb[b].qh[0]];
                        const uint8_t h = lut[n][wb[b].qh[1]];
                        const uint8_t i = lut[n][wb[b].qh[2]];
                        const uint8_t j = lut[n][wb[b].qh[3]];
                        u_trits[240 + n * 4 + 0] = g;
                        u_trits[240 + n * 4 + 1] = h;
                        u_trits[240 + n * 4 + 2] = i;
                        u_trits[240 + n * 4 + 3] = j;
                    }
                }

                __m256i acc = _mm256_setzero_si256();
                __m256i xs  = _mm256_setzero_si256();
                for (int c = 0; c < 8; ++c) {
                    const __m256i u = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(u_trits + c * 32));
                    const __m256i x = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(xq + c * 32));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), ones16));
                    xs  = _mm256_add_epi32(xs,  _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x), ones16));
                }
                const int32_t isum = hsum256_i32(acc) - hsum256_i32(xs);
                total += (dw * dx) * static_cast<float>(isum);
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::PTQ1_0) {
        const __m256i ones8 = _mm256_set1_epi8(1);
        static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
        const size_t nb = k / 128;
        alignas(32) uint8_t u_trits[128];

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_ptq1_0*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 2) < 64 && ((exact_zero_mask >> (b / 2)) & 1ULL)) continue;
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[b].d)));

                // Stage 1: 16 bytes -> 80 trits in [0..2] via 128-bit SIMD base-3 unpack!
                const __m128i q16_lo = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 0)));
                const __m128i q16_hi = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 8)));
                const __m128i q8_s2  = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 16)));
                const __m128i m_byte = _mm_set1_epi16(0x00FF);
                const __m128i mul3   = _mm_set1_epi16(3);

                for (int n = 0; n < 5; ++n) {
                    const __m128i p = _mm_set1_epi16(kPow3[n]);
                    const __m128i t0 = _mm_srli_epi16(_mm_mullo_epi16(_mm_and_si128(_mm_mullo_epi16(q16_lo, p), m_byte), mul3), 8);
                    const __m128i t1 = _mm_srli_epi16(_mm_mullo_epi16(_mm_and_si128(_mm_mullo_epi16(q16_hi, p), m_byte), mul3), 8);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(u_trits + n * 16), _mm_packus_epi16(t0, t1));

                    const __m128i t2 = _mm_srli_epi16(_mm_mullo_epi16(_mm_and_si128(_mm_mullo_epi16(q8_s2, p), m_byte), mul3), 8);
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(u_trits + 80 + n * 8), _mm_packus_epi16(t2, t2));
                }
                for (int n = 0; n < 4; ++n) {
                    const uint8_t q0 = static_cast<uint8_t>(wb[b].qh[0] * kPow3[n]);
                    const uint8_t q1 = static_cast<uint8_t>(wb[b].qh[1] * kPow3[n]);
                    u_trits[120 + n * 2 + 0] = static_cast<uint8_t>((static_cast<uint16_t>(q0) * 3u) >> 8);
                    u_trits[120 + n * 2 + 1] = static_cast<uint8_t>((static_cast<uint16_t>(q1) * 3u) >> 8);
                }

                for (size_t sub = 0; sub < 4; ++sub) {
                    const block_q8_0& xb = x_q80[b * 4 + sub];
                    const float dx       = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    const __m256i wu     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_trits + sub * 32));
                    const __m256i xv     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const __m256i ud     = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xv), ones16);
                    const __m256i xs     = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16);
                    const int32_t dot    = hsum256_i32(_mm256_sub_epi32(ud, xs));
                    total += (dw * dx) * static_cast<float>(dot);
                }
            }
            y_out[r] = total;
        }
        return true;
    }

    return false;
}

} // namespace moksha

#endif // __x86_64__ || _M_X64
