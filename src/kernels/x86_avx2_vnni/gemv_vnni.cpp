#if defined(__x86_64__) || defined(_M_X64)

#include "src/kernels/dispatch.h"
#include <immintrin.h>

namespace moksha {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_TARGET_AVX2     __attribute__((target("avx2,fma,f16c,bmi2")))
#define MOKSHA_TARGET_AVX_VNNI __attribute__((target("avx2,fma,f16c,avxvnni,bmi2")))
#else
#define MOKSHA_TARGET_AVX2
#define MOKSHA_TARGET_AVX_VNNI
#endif

MOKSHA_TARGET_AVX2 inline float hsum256_ps(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s  = _mm_add_ps(lo, hi);
    s         = _mm_hadd_ps(s, s);
    s         = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

MOKSHA_TARGET_AVX2 inline int32_t hsum256_epi32(__m256i v) noexcept {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s  = _mm_add_epi32(lo, hi);
    s          = _mm_hadd_epi32(s, s);
    s          = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

MOKSHA_FORCE_INLINE void unpack_k4_sc_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) noexcept {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

MOKSHA_TARGET_AVX2 inline __m256i load256_maybe_stream(const void* ptr, bool cold_stream) noexcept {
    if (cold_stream && ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0)) {
        _mm_prefetch(static_cast<const char*>(ptr) + 256, _MM_HINT_NTA);
        return _mm256_stream_load_si256(static_cast<const __m256i*>(ptr));
    }
    return _mm256_loadu_si256(static_cast<const __m256i*>(ptr));
}

// Pure AVX2 unsigned u8 (<=63) * signed s8 (in [-127..127]) -> int32 accumulate (zero saturation!)
MOKSHA_TARGET_AVX2 inline __m256i avx2_dpbusd_u6_s8(__m256i acc, __m256i u8_w, __m256i s8_x) noexcept {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i p16  = _mm256_maddubs_epi16(u8_w, s8_x);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
}

// Pure AVX2 signed s8 (in [-127..127]) * signed s8 (in [-127..127]) -> int32 accumulate (zero saturation!)
MOKSHA_TARGET_AVX2 inline __m256i avx2_dpbssd_s8(__m256i acc, __m256i s8_w, __m256i s8_x) noexcept {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i aw   = _mm256_abs_epi8(s8_w);
    const __m256i sx   = _mm256_sign_epi8(s8_x, s8_w);
    const __m256i p16  = _mm256_maddubs_epi16(aw, sx);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
}

// ============================================================================
// Pure AVX2 + FMA3 + F16C GEMV Implementation (Fallback when VEX AVX-VNNI absent)
// ============================================================================
MOKSHA_TARGET_AVX2 void avx2_gemv_rows(GgmlType w_type, const void* MOKSHA_RESTRICT w_rows,
                                       const float* MOKSHA_RESTRICT x_f32,
                                       const block_q8_K* MOKSHA_RESTRICT x_q8k,
                                       const block_q8_0* MOKSHA_RESTRICT x_q80,
                                       float* MOKSHA_RESTRICT y_out,
                                       size_t n_rows, size_t k,
                                       uint64_t exact_zero_mask, bool is_cold_stream) noexcept {
    if (w_type == GgmlType::IQ4_NL || w_type == GgmlType::IQ4_XS ||
        w_type == GgmlType::Q4_1   || w_type == GgmlType::Q5_0   || w_type == GgmlType::Q5_1 ||
        w_type == GgmlType::TQ2_0  || w_type == GgmlType::Q2_K   || w_type == GgmlType::Q3_K) {
        if (avx2_lut_gemv_rows(w_type, w_rows, x_q8k, x_q80, y_out, n_rows, k, exact_zero_mask)) {
            return;
        }
    }

    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* wr = w_base + r * row_bytes;

        if (w_type == GgmlType::F32) {
            const auto* wf = reinterpret_cast<const float*>(wr);
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            size_t i = 0;
            if (k % 256 == 0) {
                for (size_t sb = 0; sb < k / 256; ++sb) {
                    if (sb < 64 && ((exact_zero_mask >> sb) & 1ULL)) continue;
                    for (size_t j = 0; j < 256; j += 16) {
                        const size_t idx = sb * 256 + j;
                        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wf + idx), _mm256_loadu_ps(x_f32 + idx), acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wf + idx + 8), _mm256_loadu_ps(x_f32 + idx + 8), acc1);
                    }
                }
                y_out[r] = hsum256_ps(_mm256_add_ps(acc0, acc1));
                continue;
            }
            for (; i + 16 <= k; i += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i), _mm256_loadu_ps(x_f32 + i), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i + 8), _mm256_loadu_ps(x_f32 + i + 8), acc1);
            }
            float tail = hsum256_ps(_mm256_add_ps(acc0, acc1));
            for (; i < k; ++i) tail += wf[i] * x_f32[i];
            y_out[r] = tail;
            continue;
        }

        if (w_type == GgmlType::F16) {
            const auto* wh = reinterpret_cast<const uint16_t*>(wr);
            __m256 acc = _mm256_setzero_ps();
            size_t i = 0;
            for (; i + 8 <= k; i += 8) {
                if ((i % 256 == 0) && (i / 256) < 64 && ((exact_zero_mask >> (i / 256)) & 1ULL)) {
                    i += 248;
                    continue;
                }
                __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wh + i));
                acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h8), _mm256_loadu_ps(x_f32 + i), acc);
            }
            float sum = hsum256_ps(acc);
            for (; i < k; ++i) sum += fp16_to_fp32(wh[i]) * x_f32[i];
            y_out[r] = sum;
            continue;
        }

        if (w_type == GgmlType::Q8_0) {
            const auto* wb = reinterpret_cast<const block_q8_0*>(wr);
            const size_t nb = k / 32;
            __m256 accf = _mm256_setzero_ps();
            float sum_s = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const __m256i wv = load256_maybe_stream(wb[b].qs, is_cold_stream);
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const __m256i p32 = avx2_dpbssd_s8(_mm256_setzero_si256(), wv, xv);
                accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d), accf);
            }
            sum_s += hsum256_ps(accf);
            y_out[r] = sum_s;
            continue;
        }

        if (w_type == GgmlType::Q4_0) {
            const auto* wb = reinterpret_cast<const block_q4_0*>(wr);
            const size_t nb = k / 32;
            const __m256i ones8 = _mm256_set1_epi8(1);
            float sum_s = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                const __m256i w_u4 = _mm256_set_m128i(qhi, qlo);
                const __m256i xv   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const int32_t u_dot = hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w_u4, xv));
                const int32_t x_sum = hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), ones8, xv));
                sum_s += d * static_cast<float>(u_dot - 8 * x_sum);
            }
            y_out[r] = sum_s;
            continue;
        }

        if (w_type == GgmlType::Q4_K) {
            const auto* wb = reinterpret_cast<const block_q4_K*>(wr);
            const size_t nb = k / 256;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                int32_t sum_sc = 0, sum_min = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_k4_sc_min(2 * chunk + 0, wb[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb[b].scales, &sc1, &m1);
                    const __m256i qp = load256_maybe_stream(wb[b].qs + chunk * 32, is_cold_stream);
                    const __m256i w0 = _mm256_and_si256(qp, low_mask);
                    const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask);
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));
                    const int32_t dot0 = hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w0, x0));
                    const int32_t dot1 = hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w1, x1));
                    sum_sc  += sc0 * dot0 + sc1 * dot1;
                    sum_min += m0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                               m1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
            continue;
        }

        if (w_type == GgmlType::Q5_K) {
            const auto* wb = reinterpret_cast<const block_q5_K*>(wr);
            const size_t nb = k / 256;
            const __m256i bit4_val = _mm256_set1_epi8(16);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qh));
                int32_t sum_sc = 0, sum_min = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_k4_sc_min(2 * chunk + 0, wb[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb[b].scales, &sc1, &m1);
                    const __m256i qp = load256_maybe_stream(wb[b].qs + chunk * 32, is_cold_stream);
                    const __m256i m_u0 = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk)));
                    const __m256i m_u1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk + 1)));
                    const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, m_u0), m_u0), bit4_val);
                    const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, m_u1), m_u1), bit4_val);
                    const __m256i w0 = _mm256_or_si256(_mm256_and_si256(qp, low_mask), h0);
                    const __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask), h1);
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));
                    const int32_t dot0 = hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w0, x0));
                    const int32_t dot1 = hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w1, x1));
                    sum_sc  += sc0 * dot0 + sc1 * dot1;
                    sum_min += m0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                               m1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
            continue;
        }

        if (w_type == GgmlType::Q6_K) {
            const auto* wb = reinterpret_cast<const block_q6_K*>(wr);
            const size_t nb = k / 256;
            const __m256i mask_hi2 = _mm256_set1_epi8(0x30);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum = 0;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql = wb[b].ql + half * 64;
                    const uint8_t* qh = wb[b].qh + half * 32;
                    const int8_t*  sc = wb[b].scales + half * 8;
                    const int8_t*  xq = x_q8k[b].qs + half * 128;
                    const int16_t* bs = x_q8k[b].bsums + half * 8;

                    const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
                    const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

                    const __m256i w1 = _mm256_or_si256(_mm256_and_si256(ql0, low_mask),
                                                       _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_hi2));
                    const __m256i w2 = _mm256_or_si256(_mm256_and_si256(ql1, low_mask),
                                                       _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_hi2));
                    const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), low_mask),
                                                       _mm256_and_si256(qhv, mask_hi2));
                    const __m256i w4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), low_mask),
                                                       _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2));

                    auto dot_16x2 = [&](__m256i wu6, const int8_t* xp, int s_lo, int s_hi, int b_lo, int b_hi) MOKSHA_TARGET_AVX2 -> int32_t {
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp));
                        const __m256i p32 = avx2_dpbusd_u6_s8(_mm256_setzero_si256(), wu6, xv);
                        const __m128i plo = _mm256_castsi256_si128(p32);
                        const __m128i phi = _mm256_extracti128_si256(p32, 1);
                        __m128i slo = _mm_hadd_epi32(plo, plo);
                        slo         = _mm_hadd_epi32(slo, slo);
                        __m128i shi = _mm_hadd_epi32(phi, phi);
                        shi         = _mm_hadd_epi32(shi, shi);
                        const int32_t d_lo = _mm_cvtsi128_si32(slo) - 32 * b_lo;
                        const int32_t d_hi = _mm_cvtsi128_si32(shi) - 32 * b_hi;
                        return s_lo * d_lo + s_hi * d_hi;
                    };

                    isum += dot_16x2(w1, xq + 0,  sc[0], sc[1], bs[0], bs[1]);
                    isum += dot_16x2(w2, xq + 32, sc[2], sc[3], bs[2], bs[3]);
                    isum += dot_16x2(w3, xq + 64, sc[4], sc[5], bs[4], bs[5]);
                    isum += dot_16x2(w4, xq + 96, sc[6], sc[7], bs[6], bs[7]);
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
            continue;
        }

        // Remaining types (BF16) delegate cleanly to reference single-row
        get_scalar_kernels().gemv_rows(w_type, wr, x_f32, x_q8k, x_q80, &y_out[r], 1, k,
                                       exact_zero_mask, is_cold_stream);
    }
}

// ============================================================================
// Intel Core Ultra 5 135H / 235U Native 256-bit VEX AVX-VNNI GEMV
// Uses _mm256_dpbusd_avx_epi32 (32 INT8 MACs/cycle, strictly NO AVX-512!)
// ============================================================================
MOKSHA_TARGET_AVX_VNNI void avx_vnni_gemv_rows(GgmlType w_type, const void* MOKSHA_RESTRICT w_rows,
                                               const float* MOKSHA_RESTRICT x_f32,
                                               const block_q8_K* MOKSHA_RESTRICT x_q8k,
                                               const block_q8_0* MOKSHA_RESTRICT x_q80,
                                               float* MOKSHA_RESTRICT y_out,
                                               size_t n_rows, size_t k,
                                               uint64_t exact_zero_mask, bool is_cold_stream) noexcept {
    if (w_type != GgmlType::Q4_K && w_type != GgmlType::Q5_K && w_type != GgmlType::Q6_K &&
        w_type != GgmlType::Q4_0 && w_type != GgmlType::Q8_0) {
        avx2_gemv_rows(w_type, w_rows, x_f32, x_q8k, x_q80, y_out, n_rows, k, exact_zero_mask, is_cold_stream);
        return;
    }

    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* wr = w_base + r * row_bytes;

        if (w_type == GgmlType::Q4_K) {
            const auto* wb = reinterpret_cast<const block_q4_K*>(wr);
            const size_t nb = k / 256;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                int32_t sum_sc = 0, sum_min = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_k4_sc_min(2 * chunk + 0, wb[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb[b].scales, &sc1, &m1);
                    const __m256i qp = (is_cold_stream && ((reinterpret_cast<uintptr_t>(wb[b].qs + chunk * 32) & 31u) == 0))
                                           ? _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32))
                                           : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    const __m256i w0 = _mm256_and_si256(qp, low_mask);
                    const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask);
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));

                    const __m256i p0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, x0);
                    const __m256i p1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1, x1);
                    sum_sc  += sc0 * hsum256_epi32(p0) + sc1 * hsum256_epi32(p1);
                    sum_min += m0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                               m1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
            continue;
        }

        if (w_type == GgmlType::Q8_0) {
            const auto* wb = reinterpret_cast<const block_q8_0*>(wr);
            const size_t nb = k / 32;
            const __m256i bias128 = _mm256_set1_epi8(-128);
            const __m256i ones8   = _mm256_set1_epi8(1);
            float sum_s = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const __m256i ws = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs));
                const __m256i wu = _mm256_xor_si256(ws, bias128); // s8 + 128 -> u8 [0..255]
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const int32_t u_dot = hsum256_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu, xv));
                const int32_t x_sum = hsum256_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones8, xv));
                sum_s += d * static_cast<float>(u_dot - 128 * x_sum);
            }
            y_out[r] = sum_s;
            continue;
        }

        if (w_type == GgmlType::Q4_0) {
            const auto* wb = reinterpret_cast<const block_q4_0*>(wr);
            const size_t nb = k / 32;
            const __m256i ones8 = _mm256_set1_epi8(1);
            float sum_s = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d     = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                const __m256i wu  = _mm256_set_m128i(qhi, qlo);
                const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const int32_t u_dot = hsum256_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu, xv));
                const int32_t x_sum = hsum256_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones8, xv));
                sum_s += d * static_cast<float>(u_dot - 8 * x_sum);
            }
            y_out[r] = sum_s;
            continue;
        }

        if (w_type == GgmlType::Q5_K) {
            const auto* wb = reinterpret_cast<const block_q5_K*>(wr);
            const size_t nb = k / 256;
            const __m256i bit16 = _mm256_set1_epi8(16);
            const __m256i zero8 = _mm256_setzero_si256();
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qh));
                int32_t sum_sc = 0, sum_min = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_k4_sc_min(2 * chunk + 0, wb[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb[b].scales, &sc1, &m1);
                    const __m256i qp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    const __m256i mask0 = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk + 0)));
                    const __m256i mask1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk + 1)));
                    const __m256i h0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mask0), zero8), bit16);
                    const __m256i h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mask1), zero8), bit16);
                    const __m256i w0 = _mm256_or_si256(_mm256_and_si256(qp, low_mask), h0);
                    const __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask), h1);
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));
                    const __m256i p0 = _mm256_dpbusd_avx_epi32(zero8, w0, x0);
                    const __m256i p1 = _mm256_dpbusd_avx_epi32(zero8, w1, x1);
                    sum_sc  += sc0 * hsum256_epi32(p0) + sc1 * hsum256_epi32(p1);
                    sum_min += m0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                               m1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
            continue;
        }

        // Q6_K via VEX AVX-VNNI _mm256_dpbusd_avx_epi32 (unsigned 6-bit [0..63] - 32 * bsums!)
        {
            const auto* wb = reinterpret_cast<const block_q6_K*>(wr);
            const size_t nb = k / 256;
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i m30 = _mm_set1_epi8(0x30);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum  = 0;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql     = wb[b].ql + half * 64;
                    const uint8_t* qh     = wb[b].qh + half * 32;
                    const int8_t*  sc     = wb[b].scales + half * 8;
                    const int8_t*  xq     = x_q8k[b].qs + half * 128;
                    const int16_t* bsums  = x_q8k[b].bsums + half * 8;
                    for (int g = 0; g < 2; ++g) {
                        const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + g * 16));
                        const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 32 + g * 16));
                        const __m128i qhv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + g * 16));

                        const __m128i u0 = _mm_or_si128(_mm_and_si128(ql0, m0f), _mm_and_si128(_mm_slli_epi16(qhv, 4), m30));
                        const __m128i u1 = _mm_or_si128(_mm_and_si128(ql1, m0f), _mm_and_si128(_mm_slli_epi16(qhv, 2), m30));
                        const __m128i u2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m0f), _mm_and_si128(qhv, m30));
                        const __m128i u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m0f), _mm_and_si128(_mm_srli_epi16(qhv, 2), m30));

                        const __m256i u01 = _mm256_set_m128i(u1, u0);
                        const __m256i u23 = _mm256_set_m128i(u3, u2);
                        const __m256i x01 = _mm256_set_m128i(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + 32 + g * 16)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + g * 16)));
                        const __m256i x23 = _mm256_set_m128i(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + 96 + g * 16)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + 64 + g * 16)));

                        const __m256i p01 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u01, x01);
                        const __m256i p23 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u23, x23);

                        alignas(32) int32_t v01[8], v23[8];
                        _mm256_store_si256(reinterpret_cast<__m256i*>(v01), p01);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(v23), p23);

                        const int32_t d0 = (v01[0] + v01[1] + v01[2] + v01[3]) - 32 * bsums[g];
                        const int32_t d1 = (v01[4] + v01[5] + v01[6] + v01[7]) - 32 * bsums[2 + g];
                        const int32_t d2 = (v23[0] + v23[1] + v23[2] + v23[3]) - 32 * bsums[4 + g];
                        const int32_t d3 = (v23[4] + v23[5] + v23[6] + v23[7]) - 32 * bsums[6 + g];

                        isum += sc[g] * d0 + sc[2 + g] * d1 + sc[4 + g] * d2 + sc[6 + g] * d3;
                    }
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
        }
    }
}

} // namespace

void fill_avx2_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name  = "x86_avx2_fma_f16c_lut";
    tbl->gemv_rows     = &avx2_gemv_rows;
    tbl->rmsnorm       = &avx2_rmsnorm;
    tbl->rope_inplace  = &avx2_rope_inplace;
    tbl->act_fused     = &avx2_act_fused;
    tbl->fused_gate_up = &avx2_fused_gate_up;
}

void fill_avx_vnni_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name  = "x86_avx_vnni_256_135H_235U";
    tbl->gemv_rows     = &avx_vnni_gemv_rows;
    tbl->rmsnorm       = &avx2_rmsnorm;
    tbl->rope_inplace  = &avx2_rope_inplace;
    tbl->act_fused     = &avx2_act_fused;
    tbl->fused_gate_up = &avx2_fused_gate_up;
}

} // namespace moksha

#endif // __x86_64__ || _M_X64
