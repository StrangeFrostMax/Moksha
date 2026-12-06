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

MOKSHA_TARGET_AVX2 inline void hsum4x256_epi32(__m256i a0, __m256i a1, __m256i a2, __m256i a3,
                                               __m128i* out4) noexcept {
    const __m256i s01 = _mm256_hadd_epi32(a0, a1);
    const __m256i s23 = _mm256_hadd_epi32(a2, a3);
    const __m256i s   = _mm256_hadd_epi32(s01, s23);
    *out4             = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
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
        w_type == GgmlType::Q4_1   || w_type == GgmlType::Q5_0   || w_type == GgmlType::Q5_1   ||
        w_type == GgmlType::TQ1_0  || w_type == GgmlType::TQ2_0  || w_type == GgmlType::Q2_K   ||
        w_type == GgmlType::Q3_K   ||
        w_type == GgmlType::Q1_0   || w_type == GgmlType::PQ1_0  || w_type == GgmlType::Q2_0   ||
        w_type == GgmlType::PQ2_0  || w_type == GgmlType::PTQ1_0) {
        if (avx2_lut_gemv_rows(w_type, w_rows, x_q8k, x_q80, y_out, n_rows, k, exact_zero_mask)) {
            return;
        }
    }

    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    // ------------------------------------------------------------------------
    // Fast 4-Row Simultaneous Q4_K Microkernel (4x L1D x_q8k reuse + F16C + 1x hadd/sb!)
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::Q4_K && n_rows >= 4) {
        const size_t nb = k / 256;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* wb0 = reinterpret_cast<const block_q4_K*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q4_K*>(w_base + (r + 1) * row_bytes);
            const auto* wb2 = reinterpret_cast<const block_q4_K*>(w_base + (r + 2) * row_bytes);
            const auto* wb3 = reinterpret_cast<const block_q4_K*>(w_base + (r + 3) * row_bytes);
            __m128 tot4 = _mm_setzero_ps();

            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                __m256i acc2 = _mm256_setzero_si256();
                __m256i acc3 = _mm256_setzero_si256();
                int32_t msum0 = 0, msum1 = 0, msum2 = 0, msum3 = 0;

                for (int chunk = 0; chunk < 4; ++chunk) {
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));
                    const int32_t bs_lo = x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1];
                    const int32_t bs_hi = x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3];

                    uint8_t sc0, m0, sc1, m1;

                    unpack_k4_sc_min(2 * chunk + 0, wb0[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb0[b].scales, &sc1, &m1);
                    const __m256i qp0 = load256_maybe_stream(wb0[b].qs + chunk * 32, is_cold_stream);
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp0, low_mask), x0), _mm256_set1_epi16(sc0)));
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp0, 4), low_mask), x1), _mm256_set1_epi16(sc1)));
                    msum0 += m0 * bs_lo + m1 * bs_hi;

                    unpack_k4_sc_min(2 * chunk + 0, wb1[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb1[b].scales, &sc1, &m1);
                    const __m256i qp1 = load256_maybe_stream(wb1[b].qs + chunk * 32, is_cold_stream);
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp1, low_mask), x0), _mm256_set1_epi16(sc0)));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp1, 4), low_mask), x1), _mm256_set1_epi16(sc1)));
                    msum1 += m0 * bs_lo + m1 * bs_hi;

                    unpack_k4_sc_min(2 * chunk + 0, wb2[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb2[b].scales, &sc1, &m1);
                    const __m256i qp2 = load256_maybe_stream(wb2[b].qs + chunk * 32, is_cold_stream);
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp2, low_mask), x0), _mm256_set1_epi16(sc0)));
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp2, 4), low_mask), x1), _mm256_set1_epi16(sc1)));
                    msum2 += m0 * bs_lo + m1 * bs_hi;

                    unpack_k4_sc_min(2 * chunk + 0, wb3[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb3[b].scales, &sc1, &m1);
                    const __m256i qp3 = load256_maybe_stream(wb3[b].qs + chunk * 32, is_cold_stream);
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp3, low_mask), x0), _mm256_set1_epi16(sc0)));
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp3, 4), low_mask), x1), _mm256_set1_epi16(sc1)));
                    msum3 += m0 * bs_lo + m1 * bs_hi;
                }

                __m128i dot4;
                hsum4x256_epi32(acc0, acc1, acc2, acc3, &dot4);
                const __m128i dm_h = _mm_setr_epi16(
                    wb0[b].d, wb1[b].d, wb2[b].d, wb3[b].d,
                    wb0[b].dmin, wb1[b].dmin, wb2[b].dmin, wb3[b].dmin);
                const __m256 dm_f = _mm256_mul_ps(_mm256_cvtph_ps(dm_h), _mm256_set1_ps(x_q8k[b].d));
                const __m128 d4   = _mm256_castps256_ps128(dm_f);
                const __m128 m4   = _mm256_extractf128_ps(dm_f, 1);
                const __m128 minv = _mm_cvtepi32_ps(_mm_setr_epi32(msum0, msum1, msum2, msum3));
                tot4              = _mm_add_ps(tot4, _mm_fmsub_ps(d4, _mm_cvtepi32_ps(dot4), _mm_mul_ps(m4, minv)));
            }
            _mm_storeu_ps(y_out + r, tot4);
        }
        if (r == n_rows) return;
        w_base += r * row_bytes;
        y_out  += r;
        n_rows -= r;
    }

    // ------------------------------------------------------------------------
    // Fast 4-Row Simultaneous Q8_0 Microkernel (4x L1D x_q80 reuse + F16C!)
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::Q8_0 && n_rows >= 4) {
        const size_t nb = k / 32;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* wb0 = reinterpret_cast<const block_q8_0*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q8_0*>(w_base + (r + 1) * row_bytes);
            const auto* wb2 = reinterpret_cast<const block_q8_0*>(w_base + (r + 2) * row_bytes);
            const auto* wb3 = reinterpret_cast<const block_q8_0*>(w_base + (r + 3) * row_bytes);
            __m128 tot4 = _mm_setzero_ps();

            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const __m256i p0 = avx2_dpbssd_s8(_mm256_setzero_si256(), load256_maybe_stream(wb0[b].qs, is_cold_stream), xv);
                const __m256i p1 = avx2_dpbssd_s8(_mm256_setzero_si256(), load256_maybe_stream(wb1[b].qs, is_cold_stream), xv);
                const __m256i p2 = avx2_dpbssd_s8(_mm256_setzero_si256(), load256_maybe_stream(wb2[b].qs, is_cold_stream), xv);
                const __m256i p3 = avx2_dpbssd_s8(_mm256_setzero_si256(), load256_maybe_stream(wb3[b].qs, is_cold_stream), xv);
                __m128i dot4;
                hsum4x256_epi32(p0, p1, p2, p3, &dot4);
                const __m128i dh = _mm_setr_epi16(wb0[b].d, wb1[b].d, wb2[b].d, wb3[b].d, x_q80[b].d, 0, 0, 0);
                const __m256 df  = _mm256_cvtph_ps(dh);
                const __m128 dw4 = _mm256_castps256_ps128(df);
                const __m128 dx  = _mm_broadcastss_ps(_mm256_extractf128_ps(df, 1));
                tot4             = _mm_fmadd_ps(_mm_mul_ps(dw4, dx), _mm_cvtepi32_ps(dot4), tot4);
            }
            _mm_storeu_ps(y_out + r, tot4);
        }
        if (r == n_rows) return;
        w_base += r * row_bytes;
        y_out  += r;
        n_rows -= r;
    }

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

        if (w_type == GgmlType::BF16) {
            const auto* wb = reinterpret_cast<const uint16_t*>(wr);
            __m256 acc0    = _mm256_setzero_ps();
            __m256 acc1    = _mm256_setzero_ps();
            size_t i = 0;
            for (; i + 16 <= k; i += 16) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) {
                    i = ((i >> 8) + 1) * 256 - 16;
                    continue;
                }
                const __m256 w0 = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i))), 16));
                const __m256 w1 = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i + 8))), 16));
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_f32 + i), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_f32 + i + 8), acc1);
            }
            const __m256 sum256 = _mm256_add_ps(acc0, acc1);
            const __m128 lo     = _mm256_castps256_ps128(sum256);
            const __m128 hi     = _mm256_extractf128_ps(sum256, 1);
            __m128 s            = _mm_add_ps(lo, hi);
            s                   = _mm_hadd_ps(s, s);
            s                   = _mm_hadd_ps(s, s);
            float total         = _mm_cvtss_f32(s);
            for (; i < k; ++i) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) continue;
                total += bf16_to_fp32(wb[i]) * x_f32[i];
            }
            y_out[r] = total;
            continue;
        }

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

    if (w_type == GgmlType::Q4_K && n_rows >= 4) {
        const size_t nb = k / 256;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* wb0 = reinterpret_cast<const block_q4_K*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q4_K*>(w_base + (r + 1) * row_bytes);
            const auto* wb2 = reinterpret_cast<const block_q4_K*>(w_base + (r + 2) * row_bytes);
            const auto* wb3 = reinterpret_cast<const block_q4_K*>(w_base + (r + 3) * row_bytes);
            __m128 tot4 = _mm_setzero_ps();

            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                int32_t s_sc0 = 0, s_sc1 = 0, s_sc2 = 0, s_sc3 = 0;
                int32_t msum0 = 0, msum1 = 0, msum2 = 0, msum3 = 0;

                for (int chunk = 0; chunk < 4; ++chunk) {
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));
                    const int32_t bs_lo = x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1];
                    const int32_t bs_hi = x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3];
                    const __m256i z = _mm256_setzero_si256();

                    uint8_t m0, m1;
                    uint8_t sc0_r0, sc1_r0, sc0_r1, sc1_r1, sc0_r2, sc1_r2, sc0_r3, sc1_r3;

                    unpack_k4_sc_min(2 * chunk + 0, wb0[b].scales, &sc0_r0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb0[b].scales, &sc1_r0, &m1);
                    const __m256i qp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb0[b].qs + chunk * 32));
                    const __m256i p0a = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(qp0, low_mask), x0);
                    const __m256i p0b = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(_mm256_srli_epi16(qp0, 4), low_mask), x1);
                    msum0 += m0 * bs_lo + m1 * bs_hi;

                    unpack_k4_sc_min(2 * chunk + 0, wb1[b].scales, &sc0_r1, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb1[b].scales, &sc1_r1, &m1);
                    const __m256i qp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb1[b].qs + chunk * 32));
                    const __m256i p1a = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(qp1, low_mask), x0);
                    const __m256i p1b = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(_mm256_srli_epi16(qp1, 4), low_mask), x1);
                    msum1 += m0 * bs_lo + m1 * bs_hi;

                    unpack_k4_sc_min(2 * chunk + 0, wb2[b].scales, &sc0_r2, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb2[b].scales, &sc1_r2, &m1);
                    const __m256i qp2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb2[b].qs + chunk * 32));
                    const __m256i p2a = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(qp2, low_mask), x0);
                    const __m256i p2b = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(_mm256_srli_epi16(qp2, 4), low_mask), x1);
                    msum2 += m0 * bs_lo + m1 * bs_hi;

                    unpack_k4_sc_min(2 * chunk + 0, wb3[b].scales, &sc0_r3, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb3[b].scales, &sc1_r3, &m1);
                    const __m256i qp3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb3[b].qs + chunk * 32));
                    const __m256i p3a = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(qp3, low_mask), x0);
                    const __m256i p3b = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(_mm256_srli_epi16(qp3, 4), low_mask), x1);
                    msum3 += m0 * bs_lo + m1 * bs_hi;

                    __m128i da, db;
                    hsum4x256_epi32(p0a, p1a, p2a, p3a, &da);
                    hsum4x256_epi32(p0b, p1b, p2b, p3b, &db);
                    s_sc0 += sc0_r0 * _mm_cvtsi128_si32(da)    + sc1_r0 * _mm_cvtsi128_si32(db);
                    s_sc1 += sc0_r1 * _mm_extract_epi32(da, 1) + sc1_r1 * _mm_extract_epi32(db, 1);
                    s_sc2 += sc0_r2 * _mm_extract_epi32(da, 2) + sc1_r2 * _mm_extract_epi32(db, 2);
                    s_sc3 += sc0_r3 * _mm_extract_epi32(da, 3) + sc1_r3 * _mm_extract_epi32(db, 3);
                }

                const __m128i dm_h = _mm_setr_epi16(
                    wb0[b].d, wb1[b].d, wb2[b].d, wb3[b].d,
                    wb0[b].dmin, wb1[b].dmin, wb2[b].dmin, wb3[b].dmin);
                const __m256 dm_f = _mm256_mul_ps(_mm256_cvtph_ps(dm_h), _mm256_set1_ps(x_q8k[b].d));
                const __m128 d4   = _mm256_castps256_ps128(dm_f);
                const __m128 m4   = _mm256_extractf128_ps(dm_f, 1);
                const __m128 scv  = _mm_cvtepi32_ps(_mm_setr_epi32(s_sc0, s_sc1, s_sc2, s_sc3));
                const __m128 minv = _mm_cvtepi32_ps(_mm_setr_epi32(msum0, msum1, msum2, msum3));
                tot4              = _mm_add_ps(tot4, _mm_fmsub_ps(d4, scv, _mm_mul_ps(m4, minv)));
            }
            _mm_storeu_ps(y_out + r, tot4);
        }
        if (r == n_rows) return;
        w_base += r * row_bytes;
        y_out  += r;
        n_rows -= r;
    }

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

// ============================================================================
// Register-Blocked Multi-Token AVX2 + FMA3 + F16C Batched GEMM Microkernel
// Unpacks each quantized weight superblock ONCE into YMM registers and sweeps
// 4 tokens at a time from L1D-resident x_q8k_batch / x_q80_batch!
// ============================================================================
MOKSHA_TARGET_AVX2 void avx2_gemm_batch_rows(const KernelTable& kt, GgmlType w_type, const void* w_rows,
                                             const float* x_f32_batch, size_t x_f32_stride,
                                             const block_q8_K* x_q8k_batch, const block_q8_0* x_q80_batch,
                                             float* y_batch, size_t y_stride, size_t batch_m,
                                             size_t n_rows, size_t k, const uint64_t* zero_masks) noexcept {
    const size_t row_bytes  = ggml_row_bytes(w_type, k);
    const auto*  w_base     = static_cast<const uint8_t*>(w_rows);
    const size_t q8k_stride = (k % QK_K == 0) ? (k / QK_K) : 0;
    const size_t q80_stride = (k % QK8_0 == 0) ? (k / QK8_0) : 0;

    if (w_type == GgmlType::Q4_K && x_q8k_batch != nullptr) {
        const size_t nb        = k / 256;
        const __m256i low_mask = _mm256_set1_epi8(0x0F);

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q4_K*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                y_batch[t * y_stride + r] = 0.0f;
            }

            for (size_t sb = 0; sb < nb; ++sb) {
                // Unpack entire 256-dim Q4_K superblock ONCE across ALL batch_m tokens!
                const __m128 df_pair = _mm256_castps256_ps128(
                    _mm256_cvtph_ps(_mm_setr_epi16(wb[sb].d, wb[sb].dmin, 0, 0, 0, 0, 0, 0)));
                const float dw   = _mm_cvtss_f32(df_pair);
                const float dmw  = _mm_cvtss_f32(_mm_shuffle_ps(df_pair, df_pair, 1));
                if (dw == 0.0f && dmw == 0.0f) continue;

                uint8_t sc[8], mn[8];
                __m256i wu[8];
                __m256i sc_v[8];
                for (int chunk = 0; chunk < 4; ++chunk) {
                    unpack_k4_sc_min(2 * chunk + 0, wb[sb].scales, &sc[2 * chunk + 0], &mn[2 * chunk + 0]);
                    unpack_k4_sc_min(2 * chunk + 1, wb[sb].scales, &sc[2 * chunk + 1], &mn[2 * chunk + 1]);
                    const __m256i qp    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[sb].qs + chunk * 32));
                    wu[2 * chunk + 0]   = _mm256_and_si256(qp, low_mask);
                    wu[2 * chunk + 1]   = _mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask);
                    sc_v[2 * chunk + 0] = _mm256_set1_epi16(sc[2 * chunk + 0]);
                    sc_v[2 * chunk + 1] = _mm256_set1_epi16(sc[2 * chunk + 1]);
                }

                size_t t = 0;
                for (; t + 4 <= batch_m; t += 4) {
                    if (sb < 64 && zero_masks) {
                        const uint64_t all_z = zero_masks[t + 0] & zero_masks[t + 1] &
                                               zero_masks[t + 2] & zero_masks[t + 3];
                        if ((all_z >> sb) & 1ULL) continue;
                    }
                    const block_q8_K& xb0 = x_q8k_batch[(t + 0) * q8k_stride + sb];
                    const block_q8_K& xb1 = x_q8k_batch[(t + 1) * q8k_stride + sb];
                    const block_q8_K& xb2 = x_q8k_batch[(t + 2) * q8k_stride + sb];
                    const block_q8_K& xb3 = x_q8k_batch[(t + 3) * q8k_stride + sb];

                    __m256i a0 = _mm256_setzero_si256();
                    __m256i a1 = _mm256_setzero_si256();
                    __m256i a2 = _mm256_setzero_si256();
                    __m256i a3 = _mm256_setzero_si256();
                    int32_t ms0 = 0, ms1 = 0, ms2 = 0, ms3 = 0;

                    for (int sub = 0; sub < 8; ++sub) {
                        const __m256i wv = wu[sub];
                        const __m256i sv = sc_v[sub];
                        const int32_t m_sub = mn[sub];

                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs + sub * 32))), sv));
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs + sub * 32))), sv));
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb2.qs + sub * 32))), sv));
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb3.qs + sub * 32))), sv));

                        ms0 += m_sub * (xb0.bsums[2 * sub + 0] + xb0.bsums[2 * sub + 1]);
                        ms1 += m_sub * (xb1.bsums[2 * sub + 0] + xb1.bsums[2 * sub + 1]);
                        ms2 += m_sub * (xb2.bsums[2 * sub + 0] + xb2.bsums[2 * sub + 1]);
                        ms3 += m_sub * (xb3.bsums[2 * sub + 0] + xb3.bsums[2 * sub + 1]);
                    }

                    __m128i dot4;
                    hsum4x256_epi32(a0, a1, a2, a3, &dot4);
                    const __m128 xb_d4 = _mm_setr_ps(xb0.d, xb1.d, xb2.d, xb3.d);
                    const __m128 d4    = _mm_mul_ps(_mm_set1_ps(dw), xb_d4);
                    const __m128 dmin4 = _mm_mul_ps(_mm_set1_ps(dmw), xb_d4);
                    const __m128 ms4   = _mm_cvtepi32_ps(_mm_setr_epi32(ms0, ms1, ms2, ms3));
                    const __m128 cur4  = _mm_setr_ps(y_batch[(t + 0) * y_stride + r],
                                                     y_batch[(t + 1) * y_stride + r],
                                                     y_batch[(t + 2) * y_stride + r],
                                                     y_batch[(t + 3) * y_stride + r]);
                    const __m128 res4  = _mm_add_ps(cur4, _mm_fmsub_ps(d4, _mm_cvtepi32_ps(dot4), _mm_mul_ps(dmin4, ms4)));
                    alignas(16) float r_arr[4];
                    _mm_store_ps(r_arr, res4);
                    y_batch[(t + 0) * y_stride + r] = r_arr[0];
                    y_batch[(t + 1) * y_stride + r] = r_arr[1];
                    y_batch[(t + 2) * y_stride + r] = r_arr[2];
                    y_batch[(t + 3) * y_stride + r] = r_arr[3];
                }

                for (; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    __m256i a0 = _mm256_setzero_si256();
                    int32_t ms0 = 0;
                    for (int sub = 0; sub < 8; ++sub) {
                        a0   = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wu[sub], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub * 32))), sc_v[sub]));
                        ms0 += mn[sub] * (xb.bsums[2 * sub + 0] + xb.bsums[2 * sub + 1]);
                    }
                    const __m128 dv  = _mm_set_ss(dw * xb.d);
                    const __m128 dmv = _mm_set_ss(dmw * xb.d);
                    const __m128 cv  = _mm_set_ss(y_batch[t * y_stride + r]);
                    y_batch[t * y_stride + r] = _mm_cvtss_f32(
                        _mm_add_ss(cv, _mm_fmsub_ss(dv, _mm_set_ss(static_cast<float>(hsum256_epi32(a0))),
                                                    _mm_mul_ss(dmv, _mm_set_ss(static_cast<float>(ms0))))));
                }
            }
        }
        return;
    }

    if (w_type == GgmlType::Q8_0 && x_q80_batch != nullptr) {
        const size_t nb       = k / 32;
        const __m256i ones16  = _mm256_set1_epi16(1);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q8_0*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;

            for (size_t b = 0; b < nb; ++b) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[b].d)));
                if (dw == 0.0f) continue;
                const __m256i ws = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs));
                const __m256i aw = _mm256_abs_epi8(ws);

                const size_t sb = b >> 3;
                size_t t = 0;
                for (; t + 4 <= batch_m; t += 4) {
                    if (sb < 64 && zero_masks) {
                        const uint64_t all_z = zero_masks[t + 0] & zero_masks[t + 1] &
                                               zero_masks[t + 2] & zero_masks[t + 3];
                        if ((all_z >> sb) & 1ULL) continue;
                    }
                    const block_q8_0& xb0 = x_q80_batch[(t + 0) * q80_stride + b];
                    const block_q8_0& xb1 = x_q80_batch[(t + 1) * q80_stride + b];
                    const block_q8_0& xb2 = x_q80_batch[(t + 2) * q80_stride + b];
                    const block_q8_0& xb3 = x_q80_batch[(t + 3) * q80_stride + b];

                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs)), ws)), ones16);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs)), ws)), ones16);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb2.qs)), ws)), ones16);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb3.qs)), ws)), ones16);

                    __m128i dot4;
                    hsum4x256_epi32(p0, p1, p2, p3, &dot4);
                    const __m128 dx4  = _mm256_castps256_ps128(_mm256_cvtph_ps(_mm_setr_epi16(xb0.d, xb1.d, xb2.d, xb3.d, 0, 0, 0, 0)));
                    const __m128 prod = _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(dw), dx4), _mm_cvtepi32_ps(dot4));
                    alignas(16) float p_arr[4];
                    _mm_store_ps(p_arr, prod);
                    y_batch[(t + 0) * y_stride + r] += p_arr[0];
                    y_batch[(t + 1) * y_stride + r] += p_arr[1];
                    y_batch[(t + 2) * y_stride + r] += p_arr[2];
                    y_batch[(t + 3) * y_stride + r] += p_arr[3];
                }
                for (; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    const float dx       = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    const __m256i p      = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs)), ws)), ones16);
                    y_batch[t * y_stride + r] += (dw * dx) * static_cast<float>(hsum256_epi32(p));
                }
            }
        }
        return;
    }

    if (w_type == GgmlType::Q4_0 && x_q80_batch != nullptr) {
        const size_t nb      = k / 32;
        const __m128i m0f    = _mm_set1_epi8(0x0F);
        const __m256i ones8  = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q4_0*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;

            for (size_t b = 0; b < nb; ++b) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[b].d)));
                if (dw == 0.0f) continue;
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m256i wu  = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16, 4), m0f),
                                                     _mm_and_si128(q16, m0f));
                const size_t sb   = b >> 3;
                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    const float dx       = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    const __m256i xv     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const int32_t u_dot  = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, xv), ones16));
                    const int32_t x_sum  = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
                    y_batch[t * y_stride + r] += (dw * dx) * static_cast<float>(u_dot - 8 * x_sum);
                }
            }
        }
        return;
    }

    if (w_type == GgmlType::Q6_K && x_q8k_batch != nullptr) {
        const size_t nb       = k / 256;
        const __m256i m0f     = _mm256_set1_epi8(0x0F);
        const __m256i m30     = _mm256_set1_epi8(0x30);
        const __m256i ones16  = _mm256_set1_epi16(1);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q6_K*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;

            for (size_t sb = 0; sb < nb; ++sb) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[sb].d)));
                if (dw == 0.0f) continue;

                // Unpack all 8 32-element unsigned 6-bit sub-blocks of Q6_K ONCE across all batch_m tokens!
                __m256i wu6[8];
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql = wb[sb].ql + half * 64;
                    const uint8_t* qh = wb[sb].qh + half * 32;
                    const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
                    const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                    wu6[half * 4 + 0] = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30));
                    wu6[half * 4 + 1] = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30));
                    wu6[half * 4 + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_and_si256(qhv, m30));
                    wu6[half * 4 + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30));
                }
                const int8_t* sc = wb[sb].scales;

                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    int32_t isum = 0;
                    for (int sub = 0; sub < 8; ++sub) {
                        const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub * 32));
                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu6[sub], xv), ones16);
                        const __m128i plo = _mm256_castsi256_si128(p32);
                        const __m128i phi = _mm256_extracti128_si256(p32, 1);
                        __m128i slo = _mm_hadd_epi32(plo, plo); slo = _mm_hadd_epi32(slo, slo);
                        __m128i shi = _mm_hadd_epi32(phi, phi); shi = _mm_hadd_epi32(shi, shi);
                        const int32_t d_lo = _mm_cvtsi128_si32(slo) - 32 * xb.bsums[2 * sub + 0];
                        const int32_t d_hi = _mm_cvtsi128_si32(shi) - 32 * xb.bsums[2 * sub + 1];
                        isum += sc[2 * sub + 0] * d_lo + sc[2 * sub + 1] * d_hi;
                    }
                    y_batch[t * y_stride + r] += (dw * xb.d) * static_cast<float>(isum);
                }
            }
        }
        return;
    }

    if ((w_type == GgmlType::F16 || w_type == GgmlType::BF16) && x_f32_batch != nullptr) {
        const bool is_bf16 = (w_type == GgmlType::BF16);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const uint16_t*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;

            size_t i = 0;
            for (; i + 8 <= k; i += 8) {
                const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i));
                const __m256  wf = is_bf16
                                       ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16))
                                       : _mm256_cvtph_ps(h8);
                for (size_t t = 0; t < batch_m; ++t) {
                    const __m256 xf = _mm256_loadu_ps(x_f32_batch + t * x_f32_stride + i);
                    const __m256 p  = _mm256_mul_ps(wf, xf);
                    const __m128 lo = _mm256_castps256_ps128(p);
                    const __m128 hi = _mm256_extractf128_ps(p, 1);
                    __m128 s = _mm_add_ps(lo, hi);
                    s = _mm_hadd_ps(s, s);
                    s = _mm_hadd_ps(s, s);
                    y_batch[t * y_stride + r] += _mm_cvtss_f32(s);
                }
            }
            for (; i < k; ++i) {
                const float wv = is_bf16 ? bf16_to_fp32(wb[i]) : fp16_to_fp32(wb[i]);
                for (size_t t = 0; t < batch_m; ++t) {
                    y_batch[t * y_stride + r] += wv * x_f32_batch[t * x_f32_stride + i];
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

void fill_avx2_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name   = "x86_avx2_fma_f16c_lut";
    tbl->quantize_q8_K  = &avx2_quantize_row_q8_K;
    tbl->quantize_q8_0  = &avx2_quantize_row_q8_0;
    tbl->gemv_rows      = &avx2_gemv_rows;
    tbl->rmsnorm        = &avx2_rmsnorm;
    tbl->rmsnorm_zc     = &avx2_rmsnorm_zc;
    tbl->rope_inplace   = &avx2_rope_inplace;
    tbl->act_fused      = &avx2_act_fused;
    tbl->fused_gate_up  = &avx2_fused_gate_up;
}

void fill_avx_vnni_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name   = "x86_avx_vnni_256_135H_235U";
    tbl->quantize_q8_K  = &avx2_quantize_row_q8_K;
    tbl->quantize_q8_0  = &avx2_quantize_row_q8_0;
    tbl->gemv_rows      = &avx_vnni_gemv_rows;
    tbl->rmsnorm        = &avx2_rmsnorm;
    tbl->rmsnorm_zc     = &avx2_rmsnorm_zc;
    tbl->rope_inplace   = &avx2_rope_inplace;
    tbl->act_fused      = &avx2_act_fused;
    tbl->fused_gate_up  = &avx2_fused_gate_up;
}

} // namespace moksha

#endif // __x86_64__ || _M_X64
