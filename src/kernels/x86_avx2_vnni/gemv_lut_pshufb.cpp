#if defined(__x86_64__) || defined(_M_X64)

#include "src/kernels/dispatch.h"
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

    return false;
}

} // namespace moksha

#endif // __x86_64__ || _M_X64
