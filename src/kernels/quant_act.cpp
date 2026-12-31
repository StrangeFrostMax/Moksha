#include "src/kernels/dispatch.h"
#include "src/kernels/iq_quantize.h"
#include "src/core/topology.h"
#include <cmath>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace moksha {

// ============================================================================
// One-Shot Activation Quantizers (FP32 -> Q8_K & Q8_0) with Fused Track-A
// Exact-Zero Superblock Bitmask & L2 Norm Extraction (Zero Extra Memory Scans!)
// ============================================================================

void quantize_row_q8_K_ref(const float* MOKSHA_RESTRICT x, block_q8_K* MOKSHA_RESTRICT out_q8,
                           size_t k, uint64_t* out_exact_zero_mask, float* out_l2_norm) noexcept {
    MOKSHA_ASSERT(k % QK_K == 0, "quantize_row_q8_K requires k multiple of 256");
    const size_t nb = k / QK_K;
    uint64_t zero_mask = 0;
    double sum_sq_total = 0.0;

    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * QK_K;
        float max_abs   = 0.0f;
        float max_val   = 0.0f;
        double b_sq     = 0.0;

        for (size_t i = 0; i < QK_K; ++i) {
            const float v  = xb[i];
            const float av = std::fabs(v);
            b_sq += static_cast<double>(v) * static_cast<double>(v);
            if (av > max_abs) {
                max_abs = av;
                max_val = v;
            }
        }
        sum_sq_total += b_sq;

        // Track A Exact-Zero Check: strictly max_abs == 0.0f (no threshold approximation!)
        if (max_abs == 0.0f) {
            out_q8[b].d = 0.0f;
            std::memset(out_q8[b].qs, 0, sizeof(out_q8[b].qs));
            std::memset(out_q8[b].bsums, 0, sizeof(out_q8[b].bsums));
            if (b < 64) {
                zero_mask |= (1ULL << b);
            }
            continue;
        }

        const float iscale = -127.0f / max_val;
        out_q8[b].d        = 1.0f / iscale;
        for (size_t j = 0; j < QK_K / 16; ++j) {
            int32_t bsum = 0;
            for (size_t l = 0; l < 16; ++l) {
                int32_t q = static_cast<int32_t>(std::nearbyintf(iscale * xb[j * 16 + l]));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                out_q8[b].qs[j * 16 + l] = static_cast<int8_t>(q);
                bsum += q;
            }
            out_q8[b].bsums[j] = static_cast<int16_t>(bsum);
        }
    }

    if (out_exact_zero_mask) *out_exact_zero_mask = zero_mask;
    if (out_l2_norm) *out_l2_norm = static_cast<float>(std::sqrt(sum_sq_total));
}

void quantize_row_q8_0_ref(const float* MOKSHA_RESTRICT x, block_q8_0* MOKSHA_RESTRICT out_q8,
                           size_t k, uint64_t* out_exact_zero_mask) noexcept {
    MOKSHA_ASSERT(k % QK8_0 == 0, "quantize_row_q8_0 requires k multiple of 32");
    const size_t nb = k / QK8_0;
    uint64_t sb_zero_mask = 0; // Bit per 256-dim superblock (8 Q8_0 blocks)

    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * QK8_0;
        float amax = 0.0f;
        for (size_t i = 0; i < QK8_0; ++i) {
            const float av = std::fabs(xb[i]);
            if (av > amax) amax = av;
        }
        if (amax == 0.0f) {
            out_q8[b].d = 0;
            std::memset(out_q8[b].qs, 0, QK8_0);
            continue;
        }
        const float d  = amax / 127.0f;
        const float id = 1.0f / d;
        out_q8[b].d    = fp32_to_fp16(d);
        for (size_t i = 0; i < QK8_0; ++i) {
            int32_t q = static_cast<int32_t>(std::nearbyintf(xb[i] * id));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out_q8[b].qs[i] = static_cast<int8_t>(q);
        }
    }

    if (out_exact_zero_mask) {
        const size_t n_sb = k / QK_K;
        for (size_t sb = 0; sb < n_sb && sb < 64; ++sb) {
            bool all_z = true;
            for (size_t sub = 0; sub < 8; ++sub) {
                if (out_q8[sb * 8 + sub].d != 0) {
                    all_z = false;
                    break;
                }
            }
            if (all_z) sb_zero_mask |= (1ULL << sb);
        }
        *out_exact_zero_mask = sb_zero_mask;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_QACT_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define MOKSHA_QACT_AVX2
#endif

MOKSHA_QACT_AVX2 void avx2_quantize_row_q8_K(const float* x, block_q8_K* out_q8,
                                             size_t k, uint64_t* out_exact_zero_mask,
                                             float* out_l2_norm) noexcept {
    MOKSHA_ASSERT(k % QK_K == 0, "avx2_quantize_row_q8_K requires k multiple of 256");
    const size_t nb = k / QK_K;
    uint64_t zero_mask = 0;
    double sum_sq_total = 0.0;

    const __m256 abs_mask   = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m128i min_s16   = _mm_set1_epi16(-127);
    const __m128i bias128   = _mm_set1_epi8(-128);
    const __m128i zero128   = _mm_setzero_si128();

    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * QK_K;
        __m256 best_abs = _mm256_setzero_ps();
        __m256 best_val = _mm256_setzero_ps();
        __m256 sq_acc   = _mm256_setzero_ps();

        for (size_t i = 0; i < QK_K; i += 8) {
            const __m256 v  = _mm256_loadu_ps(xb + i);
            const __m256 av = _mm256_and_ps(v, abs_mask);
            const __m256 gt = _mm256_cmp_ps(av, best_abs, _CMP_GT_OQ);
            best_abs        = _mm256_blendv_ps(best_abs, av, gt);
            best_val        = _mm256_blendv_ps(best_val, v, gt);
            if (out_l2_norm) {
                sq_acc = _mm256_fmadd_ps(v, v, sq_acc);
            }
        }

        if (out_l2_norm) {
            __m128 hi = _mm256_extractf128_ps(sq_acc, 1);
            __m128 lo = _mm256_castps256_ps128(sq_acc);
            __m128 s  = _mm_add_ps(lo, hi);
            s         = _mm_hadd_ps(s, s);
            s         = _mm_hadd_ps(s, s);
            sum_sq_total += static_cast<double>(_mm_cvtss_f32(s));
        }

        alignas(32) float a_lanes[8];
        alignas(32) float v_lanes[8];
        _mm256_store_ps(a_lanes, best_abs);
        _mm256_store_ps(v_lanes, best_val);

        float max_abs = 0.0f;
        float max_val = 0.0f;
        for (int l = 0; l < 8; ++l) {
            if (a_lanes[l] > max_abs) {
                max_abs = a_lanes[l];
                max_val = v_lanes[l];
            }
        }

        if (max_abs == 0.0f) {
            out_q8[b].d = 0.0f;
            std::memset(out_q8[b].qs, 0, sizeof(out_q8[b].qs));
            std::memset(out_q8[b].bsums, 0, sizeof(out_q8[b].bsums));
            if (b < 64) zero_mask |= (1ULL << b);
            continue;
        }

        const float iscale   = -127.0f / max_val;
        out_q8[b].d          = 1.0f / iscale;
        const __m256 viscale = _mm256_set1_ps(iscale);

        for (size_t j = 0; j < QK_K / 16; ++j) {
            const __m256 v0  = _mm256_mul_ps(_mm256_loadu_ps(xb + j * 16 + 0), viscale);
            const __m256 v1  = _mm256_mul_ps(_mm256_loadu_ps(xb + j * 16 + 8), viscale);
            const __m256i i0 = _mm256_cvtps_epi32(v0);
            const __m256i i1 = _mm256_cvtps_epi32(v1);

            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            p0         = _mm_max_epi16(p0, min_s16);
            p1         = _mm_max_epi16(p1, min_s16);

            const __m128i q8 = _mm_packs_epi16(p0, p1); // clamped [-127, 127]
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_q8[b].qs + j * 16), q8);

            // 1-cycle unsigned SAD sum over 16 signed bytes: sum(q8 + 128) - 2048
            const __m128i sad = _mm_sad_epu8(_mm_xor_si128(q8, bias128), zero128);
            const int32_t s16 = _mm_cvtsi128_si32(sad) + _mm_extract_epi32(sad, 2) - 2048;
            out_q8[b].bsums[j] = static_cast<int16_t>(s16);
        }
    }

    if (out_exact_zero_mask) *out_exact_zero_mask = zero_mask;
    if (out_l2_norm) *out_l2_norm = static_cast<float>(std::sqrt(sum_sq_total));
}

MOKSHA_QACT_AVX2 void avx2_quantize_row_q8_0(const float* x, block_q8_0* out_q8,
                                             size_t k, uint64_t* out_exact_zero_mask) noexcept {
    MOKSHA_ASSERT(k % QK8_0 == 0, "avx2_quantize_row_q8_0 requires k multiple of 32");
    const size_t nb     = k / QK8_0;
    const __m256 absm   = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m128i min16 = _mm_set1_epi16(-127);

    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * QK8_0;
        const __m256 v0 = _mm256_loadu_ps(xb + 0);
        const __m256 v1 = _mm256_loadu_ps(xb + 8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16);
        const __m256 v3 = _mm256_loadu_ps(xb + 24);

        __m256 m0 = _mm256_max_ps(_mm256_and_ps(v0, absm), _mm256_and_ps(v1, absm));
        __m256 m1 = _mm256_max_ps(_mm256_and_ps(v2, absm), _mm256_and_ps(v3, absm));
        __m256 mv = _mm256_max_ps(m0, m1);

        __m128 hi  = _mm256_extractf128_ps(mv, 1);
        __m128 lo  = _mm256_castps256_ps128(mv);
        __m128 mx4 = _mm_max_ps(lo, hi);
        mx4        = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
        mx4        = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1));
        const float amax = _mm_cvtss_f32(mx4);

        if (amax == 0.0f) {
            out_q8[b].d = 0;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_q8[b].qs), _mm256_setzero_si256());
            continue;
        }

        const float d   = amax / 127.0f;
        const __m256 id = _mm256_set1_ps(1.0f / d);
        out_q8[b].d     = static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT), 0));

        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, id));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, id));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, id));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, id));

        const __m128i p0 = _mm_max_epi16(_mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1)), min16);
        const __m128i p1 = _mm_max_epi16(_mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1)), min16);
        const __m128i p2 = _mm_max_epi16(_mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1)), min16);
        const __m128i p3 = _mm_max_epi16(_mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1)), min16);

        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_q8[b].qs + 0),  _mm_packs_epi16(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_q8[b].qs + 16), _mm_packs_epi16(p2, p3));
    }

    if (out_exact_zero_mask) {
        uint64_t sb_zero_mask = 0;
        const size_t n_sb = k / QK_K;
        for (size_t sb = 0; sb < n_sb && sb < 64; ++sb) {
            bool all_z = true;
            for (size_t sub = 0; sub < 8; ++sub) {
                if (out_q8[sb * 8 + sub].d != 0) {
                    all_z = false;
                    break;
                }
            }
            if (all_z) sb_zero_mask |= (1ULL << sb);
        }
        *out_exact_zero_mask = sb_zero_mask;
    }
}
#endif // __x86_64__ || _M_X64

// ============================================================================
// Reference Weight Encoders (FP32 -> Any GgmlType, for Synthetic GGUF & Packing)
// ============================================================================
void quantize_f32_to_ggml_row(GgmlType dst_type, const float* src, void* dst, size_t k) noexcept {
    switch (dst_type) {
        case GgmlType::F32:
            std::memcpy(dst, src, k * sizeof(float));
            return;
        case GgmlType::F16: {
            auto* out = static_cast<uint16_t*>(dst);
            for (size_t i = 0; i < k; ++i) out[i] = fp32_to_fp16(src[i]);
            return;
        }
        case GgmlType::BF16: {
            auto* out = static_cast<uint16_t*>(dst);
            for (size_t i = 0; i < k; ++i) {
                uint32_t bits = 0;
                std::memcpy(&bits, &src[i], 4);
                bits += 0x7FFFu + ((bits >> 16) & 1u);
                out[i] = static_cast<uint16_t>(bits >> 16);
            }
            return;
        }
        case GgmlType::Q8_0:
            quantize_row_q8_0_ref(src, static_cast<block_q8_0*>(dst), k, nullptr);
            return;
        case GgmlType::Q4_0: {
            auto* out = static_cast<block_q4_0*>(dst);
            const size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 32;
                float amax = 0.0f;
                for (size_t i = 0; i < 32; ++i) {
                    const float av = std::fabs(xb[i]);
                    if (av > amax) amax = av;
                }
                const float d  = amax / 7.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out[b].d       = fp32_to_fp16(d);
                for (size_t j = 0; j < 16; ++j) {
                    int q0 = static_cast<int>(std::nearbyintf(xb[j] * id)) + 8;
                    int q1 = static_cast<int>(std::nearbyintf(xb[j + 16] * id)) + 8;
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    out[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
            return;
        }
        case GgmlType::Q4_1: {
            auto* out = static_cast<block_q4_1*>(dst);
            const size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 32;
                float mn = xb[0], mx = xb[0];
                for (size_t i = 1; i < 32; ++i) {
                    if (xb[i] < mn) mn = xb[i];
                    if (xb[i] > mx) mx = xb[i];
                }
                const float d  = (mx - mn) / 15.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out[b].d       = fp32_to_fp16(d);
                out[b].m       = fp32_to_fp16(mn);
                for (size_t j = 0; j < 16; ++j) {
                    int q0 = static_cast<int>(std::nearbyintf((xb[j] - mn) * id));
                    int q1 = static_cast<int>(std::nearbyintf((xb[j + 16] - mn) * id));
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    out[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
            return;
        }
        case GgmlType::Q5_0: {
            auto* out = static_cast<block_q5_0*>(dst);
            const size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 32;
                float amax = 0.0f;
                for (size_t i = 0; i < 32; ++i) {
                    const float av = std::fabs(xb[i]);
                    if (av > amax) amax = av;
                }
                const float d  = amax / 15.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out[b].d       = fp32_to_fp16(d);
                uint32_t qh    = 0;
                for (size_t j = 0; j < 16; ++j) {
                    int q0 = static_cast<int>(std::nearbyintf(xb[j] * id)) + 16;
                    int q1 = static_cast<int>(std::nearbyintf(xb[j + 16] * id)) + 16;
                    if (q0 < 0) q0 = 0; else if (q0 > 31) q0 = 31;
                    if (q1 < 0) q1 = 0; else if (q1 > 31) q1 = 31;
                    if (q0 & 16) qh |= (1u << j);
                    if (q1 & 16) qh |= (1u << (j + 16));
                    out[b].qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
                std::memcpy(out[b].qh, &qh, sizeof(uint32_t));
            }
            return;
        }
        case GgmlType::Q5_1: {
            auto* out = static_cast<block_q5_1*>(dst);
            const size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 32;
                float mn = xb[0], mx = xb[0];
                for (size_t i = 1; i < 32; ++i) {
                    if (xb[i] < mn) mn = xb[i];
                    if (xb[i] > mx) mx = xb[i];
                }
                const float d  = (mx - mn) / 31.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out[b].d       = fp32_to_fp16(d);
                out[b].m       = fp32_to_fp16(mn);
                uint32_t qh    = 0;
                for (size_t j = 0; j < 16; ++j) {
                    int q0 = static_cast<int>(std::nearbyintf((xb[j] - mn) * id));
                    int q1 = static_cast<int>(std::nearbyintf((xb[j + 16] - mn) * id));
                    if (q0 < 0) q0 = 0; else if (q0 > 31) q0 = 31;
                    if (q1 < 0) q1 = 0; else if (q1 > 31) q1 = 31;
                    if (q0 & 16) qh |= (1u << j);
                    if (q1 & 16) qh |= (1u << (j + 16));
                    out[b].qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
                std::memcpy(out[b].qh, &qh, sizeof(uint32_t));
            }
            return;
        }
        case GgmlType::IQ4_XS: {
            auto* out = static_cast<block_iq4_xs*>(dst);
            const size_t nb = k / 256;
            auto nearest_nl = [](float sv) -> uint8_t {
                int best_idx = 0;
                float best_err = std::fabs(sv - static_cast<float>(kValuesIQ4NL[0]));
                for (int c = 1; c < 16; ++c) {
                    const float err = std::fabs(sv - static_cast<float>(kValuesIQ4NL[c]));
                    if (err < best_err) {
                        best_err = err;
                        best_idx = c;
                    }
                }
                return static_cast<uint8_t>(best_idx);
            };
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 256;
                float sc_f[8], max_sc = 0.0f;
                for (int ib = 0; ib < 8; ++ib) {
                    float amx = 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        const float av = std::fabs(xb[ib * 32 + l]);
                        if (av > amx) amx = av;
                    }
                    sc_f[ib] = amx / 127.0f;
                    if (sc_f[ib] > max_sc) max_sc = sc_f[ib];
                }
                out[b].d       = fp32_to_fp16(max_sc / 31.0f);
                const float rd = fp16_to_fp32(out[b].d);
                uint16_t sh    = 0;
                std::memset(out[b].scales_l, 0, sizeof(out[b].scales_l));
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = (rd > 0.0f) ? (static_cast<int>(std::nearbyintf(sc_f[ib] / rd)) + 32) : 32;
                    if (ls < 0) ls = 0; else if (ls > 63) ls = 63;
                    out[b].scales_l[ib / 2] |= static_cast<uint8_t>((ls & 0x0F) << (4 * (ib % 2)));
                    sh |= static_cast<uint16_t>(((ls >> 4) & 3) << (2 * ib));
                    const float dl = rd * static_cast<float>(ls - 32);
                    const float id = (dl != 0.0f) ? (1.0f / dl) : 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t i0 = nearest_nl(xb[ib * 32 + j] * id);
                        const uint8_t i1 = nearest_nl(xb[ib * 32 + j + 16] * id);
                        out[b].qs[ib * 16 + j] = static_cast<uint8_t>(i0 | (i1 << 4));
                    }
                }
                out[b].scales_h = sh;
            }
            return;
        }
        case GgmlType::TQ1_0: {
            auto* out = static_cast<block_tq1_0*>(dst);
            const size_t nb = k / 256;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 256;
                float amx = 0.0f;
                for (int i = 0; i < 256; ++i) {
                    const float av = std::fabs(xb[i]);
                    if (av > amx) amx = av;
                }
                out[b].d       = fp32_to_fp16(amx);
                const float rd = fp16_to_fp32(out[b].d);
                const float id = (rd > 0.0f) ? (1.0f / rd) : 0.0f;
                auto trit = [&](float v) -> uint32_t {
                    int q = static_cast<int>(std::nearbyintf(v * id)) + 1;
                    return static_cast<uint32_t>(q < 0 ? 0 : (q > 2 ? 2 : q));
                };
                for (int m = 0; m < 32; ++m) {
                    const uint32_t r5 = trit(xb[0 * 32 + m]) * 81u + trit(xb[1 * 32 + m]) * 27u +
                                        trit(xb[2 * 32 + m]) * 9u  + trit(xb[3 * 32 + m]) * 3u +
                                        trit(xb[4 * 32 + m]);
                    out[b].qs[m] = static_cast<uint8_t>((r5 * 256u + 242u) / 243u);
                }
                for (int m = 0; m < 16; ++m) {
                    const uint32_t r5 = trit(xb[160 + 0 * 16 + m]) * 81u + trit(xb[160 + 1 * 16 + m]) * 27u +
                                        trit(xb[160 + 2 * 16 + m]) * 9u  + trit(xb[160 + 3 * 16 + m]) * 3u +
                                        trit(xb[160 + 4 * 16 + m]);
                    out[b].qs[32 + m] = static_cast<uint8_t>((r5 * 256u + 242u) / 243u);
                }
                for (int m = 0; m < 4; ++m) {
                    const uint32_t r4 = trit(xb[240 + 0 * 4 + m]) * 27u + trit(xb[240 + 1 * 4 + m]) * 9u +
                                        trit(xb[240 + 2 * 4 + m]) * 3u  + trit(xb[240 + 3 * 4 + m]);
                    out[b].qh[m] = static_cast<uint8_t>((r4 * 256u + 80u) / 81u);
                }
            }
            return;
        }
        case GgmlType::TQ2_0: {
            auto* out = static_cast<block_tq2_0*>(dst);
            const size_t nb = k / 256;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 256;
                float amx = 0.0f;
                for (int i = 0; i < 256; ++i) {
                    const float av = std::fabs(xb[i]);
                    if (av > amx) amx = av;
                }
                out[b].d       = fp32_to_fp16(amx);
                const float rd = fp16_to_fp32(out[b].d);
                const float id = (rd > 0.0f) ? (1.0f / rd) : 0.0f;
                std::memset(out[b].qs, 0, sizeof(out[b].qs));
                for (int chunk = 0; chunk < 2; ++chunk) {
                    for (int shift = 0; shift < 4; ++shift) {
                        for (int l = 0; l < 32; ++l) {
                            int q = static_cast<int>(std::nearbyintf(xb[chunk * 128 + shift * 32 + l] * id)) + 1;
                            if (q < 0) q = 0; else if (q > 2) q = 2;
                            out[b].qs[chunk * 32 + l] |= static_cast<uint8_t>(q << (2 * shift));
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            auto* out = static_cast<block_iq4_nl*>(dst);
            const size_t nb = k / 32;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 32;
                float amax = 0.0f;
                for (size_t i = 0; i < 32; ++i) {
                    const float av = std::fabs(xb[i]);
                    if (av > amax) amax = av;
                }
                const float d  = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out[b].d       = fp32_to_fp16(d);
                auto nearest_nl = [](float sv) -> uint8_t {
                    int best_idx = 0;
                    float best_err = std::fabs(sv - static_cast<float>(kValuesIQ4NL[0]));
                    for (int c = 1; c < 16; ++c) {
                        const float err = std::fabs(sv - static_cast<float>(kValuesIQ4NL[c]));
                        if (err < best_err) {
                            best_err = err;
                            best_idx = c;
                        }
                    }
                    return static_cast<uint8_t>(best_idx);
                };
                for (size_t j = 0; j < 16; ++j) {
                    const uint8_t i0 = nearest_nl(xb[j] * id);
                    const uint8_t i1 = nearest_nl(xb[j + 16] * id);
                    out[b].qs[j]     = static_cast<uint8_t>(i0 | (i1 << 4));
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            auto* out = static_cast<block_q4_K*>(dst);
            const size_t nb = k / 256;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 256;
                float scales_f[8], mins_f[8];
                float max_scale = 0.0f, max_min = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float mn = xb[j * 32], mx = xb[j * 32];
                    for (int l = 1; l < 32; ++l) {
                        const float v = xb[j * 32 + l];
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    const float pos_min = (mn < 0.0f) ? -mn : 0.0f;
                    const float eff_min = (mn < 0.0f) ? mn : 0.0f;
                    scales_f[j] = (mx - eff_min) / 15.0f;
                    mins_f[j]   = pos_min;
                    if (scales_f[j] > max_scale) max_scale = scales_f[j];
                    if (mins_f[j] > max_min) max_min = mins_f[j];
                }
                const float d    = max_scale / 63.0f;
                const float dmin = max_min / 63.0f;
                out[b].d         = fp32_to_fp16(d);
                out[b].dmin      = fp32_to_fp16(dmin);
                const float rd   = fp16_to_fp32(out[b].d);
                const float rdm  = fp16_to_fp32(out[b].dmin);

                uint8_t sc_q[8], m_q[8];
                for (int j = 0; j < 8; ++j) {
                    int sq = (rd > 0.0f) ? static_cast<int>(std::nearbyintf(scales_f[j] / rd)) : 0;
                    int mq = (rdm > 0.0f) ? static_cast<int>(std::nearbyintf(mins_f[j] / rdm)) : 0;
                    if (sq < 0) sq = 0; else if (sq > 63) sq = 63;
                    if (mq < 0) mq = 0; else if (mq > 63) mq = 63;
                    sc_q[j] = static_cast<uint8_t>(sq);
                    m_q[j]  = static_cast<uint8_t>(mq);
                }
                for (int j = 0; j < 4; ++j) {
                    out[b].scales[j]     = static_cast<uint8_t>((sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6));
                    out[b].scales[j + 4] = static_cast<uint8_t>((m_q[j] & 63) | ((m_q[j + 4] >> 4) << 6));
                    out[b].scales[j + 8] = static_cast<uint8_t>((sc_q[j + 4] & 0xF) | ((m_q[j + 4] & 0xF) << 4));
                }
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const float s0 = rd * sc_q[2 * chunk + 0];
                    const float m0 = rdm * m_q[2 * chunk + 0];
                    const float s1 = rd * sc_q[2 * chunk + 1];
                    const float m1 = rdm * m_q[2 * chunk + 1];
                    for (int l = 0; l < 32; ++l) {
                        int q0 = (s0 > 0.0f) ? static_cast<int>(std::nearbyintf((xb[chunk * 64 + l] + m0) / s0)) : 0;
                        int q1 = (s1 > 0.0f) ? static_cast<int>(std::nearbyintf((xb[chunk * 64 + 32 + l] + m1) / s1)) : 0;
                        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                        out[b].qs[chunk * 32 + l] = static_cast<uint8_t>(q0 | (q1 << 4));
                    }
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            auto* out = static_cast<block_q5_K*>(dst);
            const size_t nb = k / 256;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 256;
                float scales_f[8], mins_f[8], max_scale = 0.0f, max_min = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float mn = xb[j * 32], mx = xb[j * 32];
                    for (int l = 1; l < 32; ++l) {
                        const float v = xb[j * 32 + l];
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    const float eff_min = (mn < 0.0f) ? mn : 0.0f;
                    scales_f[j] = (mx - eff_min) / 31.0f;
                    mins_f[j]   = -eff_min;
                    if (scales_f[j] > max_scale) max_scale = scales_f[j];
                    if (mins_f[j] > max_min) max_min = mins_f[j];
                }
                out[b].d    = fp32_to_fp16(max_scale / 63.0f);
                out[b].dmin = fp32_to_fp16(max_min / 63.0f);
                const float rd  = fp16_to_fp32(out[b].d);
                const float rdm = fp16_to_fp32(out[b].dmin);
                uint8_t sc_q[8], m_q[8];
                for (int j = 0; j < 8; ++j) {
                    int sq = (rd > 0.0f) ? static_cast<int>(std::nearbyintf(scales_f[j] / rd)) : 0;
                    int mq = (rdm > 0.0f) ? static_cast<int>(std::nearbyintf(mins_f[j] / rdm)) : 0;
                    sc_q[j] = static_cast<uint8_t>(sq < 0 ? 0 : (sq > 63 ? 63 : sq));
                    m_q[j]  = static_cast<uint8_t>(mq < 0 ? 0 : (mq > 63 ? 63 : mq));
                }
                for (int j = 0; j < 4; ++j) {
                    out[b].scales[j]     = static_cast<uint8_t>((sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6));
                    out[b].scales[j + 4] = static_cast<uint8_t>((m_q[j] & 63) | ((m_q[j + 4] >> 4) << 6));
                    out[b].scales[j + 8] = static_cast<uint8_t>((sc_q[j + 4] & 0xF) | ((m_q[j + 4] & 0xF) << 4));
                }
                std::memset(out[b].qh, 0, 32);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const float s0 = rd * sc_q[2 * chunk], m0 = rdm * m_q[2 * chunk];
                    const float s1 = rd * sc_q[2 * chunk + 1], m1 = rdm * m_q[2 * chunk + 1];
                    for (int l = 0; l < 32; ++l) {
                        int q0 = (s0 > 0.0f) ? static_cast<int>(std::nearbyintf((xb[chunk * 64 + l] + m0) / s0)) : 0;
                        int q1 = (s1 > 0.0f) ? static_cast<int>(std::nearbyintf((xb[chunk * 64 + 32 + l] + m1) / s1)) : 0;
                        q0 = q0 < 0 ? 0 : (q0 > 31 ? 31 : q0);
                        q1 = q1 < 0 ? 0 : (q1 > 31 ? 31 : q1);
                        out[b].qs[chunk * 32 + l] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                        if (q0 & 16) out[b].qh[l] |= static_cast<uint8_t>(1u << (2 * chunk));
                        if (q1 & 16) out[b].qh[l] |= static_cast<uint8_t>(1u << (2 * chunk + 1));
                    }
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            auto* out = static_cast<block_q6_K*>(dst);
            const size_t nb = k / 256;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 256;
                float sc_f[16], max_abs_sc = 0.0f;
                for (int s = 0; s < 16; ++s) {
                    float amx = 0.0f;
                    for (int l = 0; l < 16; ++l) {
                        const float av = std::fabs(xb[s * 16 + l]);
                        if (av > amx) amx = av;
                    }
                    sc_f[s] = amx / 31.0f;
                    if (sc_f[s] > max_abs_sc) max_abs_sc = sc_f[s];
                }
                out[b].d = fp32_to_fp16(max_abs_sc / 127.0f);
                const float rd = fp16_to_fp32(out[b].d);
                for (int s = 0; s < 16; ++s) {
                    int sq = (rd > 0.0f) ? static_cast<int>(std::nearbyintf(sc_f[s] / rd)) : 0;
                    out[b].scales[s] = static_cast<int8_t>(sq > 127 ? 127 : sq);
                }
                for (int half = 0; half < 2; ++half) {
                    const float* xh = xb + half * 128;
                    uint8_t* ql = out[b].ql + half * 64;
                    uint8_t* qh = out[b].qh + half * 32;
                    const int8_t* sc = out[b].scales + half * 8;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        auto q6 = [&](float v, int8_t s_i) -> uint8_t {
                            const float step = rd * static_cast<float>(s_i);
                            int q = (step != 0.0f) ? (static_cast<int>(std::nearbyintf(v / step)) + 32) : 32;
                            return static_cast<uint8_t>(q < 0 ? 0 : (q > 63 ? 63 : q));
                        };
                        const uint8_t v1 = q6(xh[l + 0], sc[is + 0]);
                        const uint8_t v2 = q6(xh[l + 32], sc[is + 2]);
                        const uint8_t v3 = q6(xh[l + 64], sc[is + 4]);
                        const uint8_t v4 = q6(xh[l + 96], sc[is + 6]);
                        ql[l + 0]  = static_cast<uint8_t>((v1 & 0xF) | ((v3 & 0xF) << 4));
                        ql[l + 32] = static_cast<uint8_t>((v2 & 0xF) | ((v4 & 0xF) << 4));
                        qh[l] = static_cast<uint8_t>(((v1 >> 4) & 3) | (((v2 >> 4) & 3) << 2) |
                                                     (((v3 >> 4) & 3) << 4) | (((v4 >> 4) & 3) << 6));
                    }
                }
            }
            return;
        }
        case GgmlType::Q2_K: {
            auto* out = static_cast<block_q2_K*>(dst);
            const size_t nb = k / 256;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 256;
                float sc_f[16], m_f[16], max_sc = 0.0f, max_m = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    float mn = xb[j * 16], mx = xb[j * 16];
                    for (int l = 1; l < 16; ++l) {
                        const float v = xb[j * 16 + l];
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    const float eff_mn = (mn < 0.0f) ? mn : 0.0f;
                    sc_f[j] = (mx - eff_mn) / 3.0f;
                    m_f[j]  = -eff_mn;
                    if (sc_f[j] > max_sc) max_sc = sc_f[j];
                    if (m_f[j] > max_m) max_m = m_f[j];
                }
                out[b].d    = fp32_to_fp16(max_sc / 15.0f);
                out[b].dmin = fp32_to_fp16(max_m / 15.0f);
                const float rd  = fp16_to_fp32(out[b].d);
                const float rdm = fp16_to_fp32(out[b].dmin);
                for (int j = 0; j < 16; ++j) {
                    int sq = (rd > 0.0f) ? static_cast<int>(std::nearbyintf(sc_f[j] / rd)) : 0;
                    int mq = (rdm > 0.0f) ? static_cast<int>(std::nearbyintf(m_f[j] / rdm)) : 0;
                    sq = sq < 0 ? 0 : (sq > 15 ? 15 : sq);
                    mq = mq < 0 ? 0 : (mq > 15 ? 15 : mq);
                    out[b].scales[j] = static_cast<uint8_t>(sq | (mq << 4));
                }
                for (int chunk = 0; chunk < 2; ++chunk) {
                    uint8_t* q = out[b].qs + chunk * 32;
                    std::memset(q, 0, 32);
                    for (int shift = 0; shift < 4; ++shift) {
                        for (int g = 0; g < 2; ++g) {
                            const int sb_idx = chunk * 8 + shift * 2 + g;
                            const float s = rd * (out[b].scales[sb_idx] & 0xF);
                            const float m = rdm * (out[b].scales[sb_idx] >> 4);
                            for (int l = 0; l < 16; ++l) {
                                const float v = xb[sb_idx * 16 + l];
                                int qv = (s > 0.0f) ? static_cast<int>(std::nearbyintf((v + m) / s)) : 0;
                                qv = qv < 0 ? 0 : (qv > 3 ? 3 : qv);
                                q[g * 16 + l] |= static_cast<uint8_t>(qv << (2 * shift));
                            }
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::Q3_K: {
            auto* out = static_cast<block_q3_K*>(dst);
            const size_t nb = k / 256;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 256;
                float sc_f[16], max_sc = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    float amx = 0.0f;
                    for (int l = 0; l < 16; ++l) {
                        const float av = std::fabs(xb[j * 16 + l]);
                        if (av > amx) amx = av;
                    }
                    sc_f[j] = amx / 3.5f;
                    if (sc_f[j] > max_sc) max_sc = sc_f[j];
                }
                out[b].d = fp32_to_fp16(max_sc / 31.0f);
                const float rd = fp16_to_fp32(out[b].d);
                uint8_t sq[16];
                for (int j = 0; j < 16; ++j) {
                    int s = (rd > 0.0f) ? (static_cast<int>(std::nearbyintf(sc_f[j] / rd)) + 32) : 32;
                    sq[j] = static_cast<uint8_t>(s < 0 ? 0 : (s > 63 ? 63 : s));
                }
                std::memset(out[b].scales, 0, 12);
                for (int j = 0; j < 8; ++j) {
                    out[b].scales[j] = static_cast<uint8_t>((sq[j] & 0xF) | ((sq[j + 8] & 0xF) << 4));
                }
                for (int j = 0; j < 4; ++j) {
                    out[b].scales[8 + j] = static_cast<uint8_t>(
                        ((sq[j] >> 4) & 3) | (((sq[j + 4] >> 4) & 3) << 2) |
                        (((sq[j + 8] >> 4) & 3) << 4) | (((sq[j + 12] >> 4) & 3) << 6));
                }
                std::memset(out[b].qs, 0, 64);
                std::memset(out[b].hmask, 0, 32);
                for (int chunk = 0; chunk < 2; ++chunk) {
                    for (int shift = 0; shift < 4; ++shift) {
                        const uint8_t hm_bit = static_cast<uint8_t>(1u << (chunk * 4 + shift));
                        for (int g = 0; g < 2; ++g) {
                            const int sb_idx = chunk * 8 + shift * 2 + g;
                            const float step = rd * (static_cast<int>(sq[sb_idx]) - 32);
                            for (int l = 0; l < 16; ++l) {
                                const float v = xb[sb_idx * 16 + l];
                                int qv = (step != 0.0f) ? (static_cast<int>(std::nearbyintf(v / step)) + 4) : 4;
                                qv = qv < 0 ? 0 : (qv > 7 ? 7 : qv);
                                out[b].qs[chunk * 32 + g * 16 + l] |= static_cast<uint8_t>((qv & 3) << (2 * shift));
                                if (qv & 4) out[b].hmask[g * 16 + l] |= hm_bit;
                            }
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::Q1_0: {
            auto* out = static_cast<block_q1_0*>(dst);
            const size_t nb = k / 128;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 128;
                float sum_abs = 0.0f;
                for (int j = 0; j < 128; ++j) sum_abs += std::fabs(xb[j]);
                out[b].d = fp32_to_fp16(sum_abs / 128.0f);
                std::memset(out[b].qs, 0, 16);
                for (int j = 0; j < 128; ++j) {
                    if (xb[j] >= 0.0f) {
                        out[b].qs[j >> 3] |= static_cast<uint8_t>(1u << (j & 7));
                    }
                }
            }
            return;
        }
        case GgmlType::PQ1_0: {
            auto* out = static_cast<block_pq1_0*>(dst);
            const size_t nb = k / 64;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 64;
                float sum_abs = 0.0f;
                for (int j = 0; j < 64; ++j) sum_abs += std::fabs(xb[j]);
                out[b].d = fp32_to_fp16(sum_abs / 64.0f);
                std::memset(out[b].qs, 0, 8);
                for (int j = 0; j < 64; ++j) {
                    if (xb[j] >= 0.0f) {
                        out[b].qs[j >> 3] |= static_cast<uint8_t>(1u << (j & 7));
                    }
                }
            }
            return;
        }
        case GgmlType::Q2_0: {
            auto* out = static_cast<block_q2_0*>(dst);
            const size_t nb = k / 64;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 64;
                float d_cand = 0.0f;
                for (int j = 0; j < 64; ++j) {
                    const float c = (xb[j] >= 0.0f) ? (xb[j] * 0.5f) : (-xb[j]);
                    if (c > d_cand) d_cand = c;
                }
                out[b].d = fp32_to_fp16(d_cand);
                const float rd = fp16_to_fp32(out[b].d);
                const float id = (rd > 0.0f) ? (1.0f / rd) : 0.0f;
                std::memset(out[b].qs, 0, 16);
                for (int j = 0; j < 64; ++j) {
                    int q = static_cast<int>(std::lround(xb[j] * id)) + 1;
                    q = (q < 0) ? 0 : ((q > 3) ? 3 : q);
                    out[b].qs[j >> 2] |= static_cast<uint8_t>(q << ((j & 3) * 2));
                }
            }
            return;
        }
        case GgmlType::PQ2_0: {
            auto* out = static_cast<block_pq2_0*>(dst);
            const size_t nb = k / 128;
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 128;
                float d_cand = 0.0f;
                for (int j = 0; j < 128; ++j) {
                    const float c = (xb[j] >= 0.0f) ? (xb[j] * 0.5f) : (-xb[j]);
                    if (c > d_cand) d_cand = c;
                }
                out[b].d = fp32_to_fp16(d_cand);
                const float rd = fp16_to_fp32(out[b].d);
                const float id = (rd > 0.0f) ? (1.0f / rd) : 0.0f;
                std::memset(out[b].qs, 0, 32);
                for (int j = 0; j < 128; ++j) {
                    int q = static_cast<int>(std::lround(xb[j] * id)) + 1;
                    q = (q < 0) ? 0 : ((q > 3) ? 3 : q);
                    out[b].qs[j >> 2] |= static_cast<uint8_t>(q << ((j & 3) * 2));
                }
            }
            return;
        }
        case GgmlType::PTQ1_0: {
            auto* out = static_cast<block_ptq1_0*>(dst);
            const size_t nb = k / 128;
            static constexpr size_t kStages[2] = {16, 8};
            for (size_t b = 0; b < nb; ++b) {
                const float* xb = src + b * 128;
                float amax = 0.0f;
                for (int j = 0; j < 128; ++j) {
                    const float av = std::fabs(xb[j]);
                    if (av > amax) amax = av;
                }
                out[b].d = fp32_to_fp16(amax);
                const float id = (amax > 0.0f) ? (1.0f / amax) : 0.0f;

                size_t j_off = 0;
                const float* xp = xb;
                for (size_t s = 0; s < 2; ++s) {
                    const size_t c = kStages[s];
                    for (size_t m = 0; m < c; ++m) {
                        uint16_t q = 0;
                        for (size_t n = 0; n < 5; ++n) {
                            int xi = static_cast<int>(std::lround(xp[m + n * c] * id)) + 1;
                            xi = (xi < 0) ? 0 : ((xi > 2) ? 2 : xi);
                            q = static_cast<uint16_t>(q * 3u + static_cast<uint16_t>(xi));
                        }
                        out[b].qs[j_off + m] = static_cast<uint8_t>((q * 256u + 242u) / 243u);
                    }
                    j_off += c;
                    xp    += 5 * c;
                }
                for (size_t h = 0; h < 2; ++h) {
                    uint16_t q = 0;
                    for (size_t m = 0; m < 4; ++m) {
                        int xi = static_cast<int>(std::lround(xp[h + m * 2] * id)) + 1;
                        xi = (xi < 0) ? 0 : ((xi > 2) ? 2 : xi);
                        q = static_cast<uint16_t>(q * 3u + static_cast<uint16_t>(xi));
                    }
                    q = static_cast<uint16_t>(q * 3u);
                    out[b].qh[h] = static_cast<uint8_t>((q * 256u + 242u) / 243u);
                }
            }
            return;
        }
        case GgmlType::IQ2_XXS: {
            quantize_row_iq2_xxs_ref(src, dst, k);
            return;
        }
        case GgmlType::IQ2_XS: {
            quantize_row_iq2_xs_ref(src, dst, k);
            return;
        }
        case GgmlType::IQ2_S: {
            quantize_row_iq2_s_ref(src, dst, k);
            return;
        }
        case GgmlType::IQ3_XXS: {
            quantize_row_iq3_xxs_ref(src, dst, k);
            return;
        }
        case GgmlType::IQ1_S: {
            quantize_row_iq1_s_ref(src, dst, k);
            return;
        }
        case GgmlType::IQ1_M: {
            quantize_row_iq1_m_ref(src, dst, k);
            return;
        }
        case GgmlType::IQ3_S: {
            quantize_row_iq3_s_ref(src, dst, k);
            return;
        }
        default:
            MOKSHA_ASSERT(false, "Unsupported GgmlType in quantize_f32_to_ggml_row");
    }
}

namespace {

void fwht_blocks_inplace_scalar(float* vec, uint32_t k, uint32_t block_size) noexcept {
    if (block_size <= 1 || (k % block_size) != 0) return;
    const float scale = 1.0f / std::sqrt(static_cast<float>(block_size));
    for (uint32_t base = 0; base < k; base += block_size) {
        float* b = vec + base;
        for (uint32_t len = 1; len < block_size; len <<= 1) {
            for (uint32_t i = 0; i < block_size; i += (len << 1)) {
                for (uint32_t j = 0; j < len; ++j) {
                    const float u      = b[i + j];
                    const float v      = b[i + len + j];
                    b[i + j]           = u + v;
                    b[i + len + j]     = u - v;
                }
            }
        }
        for (uint32_t i = 0; i < block_size; ++i) b[i] *= scale;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
MOKSHA_QACT_AVX2 void fwht_blocks_inplace_avx2(float* vec, uint32_t k, uint32_t block_size) noexcept {
    if (block_size < 8 || (block_size & (block_size - 1)) != 0 || (k % block_size) != 0) {
        fwht_blocks_inplace_scalar(vec, k, block_size);
        return;
    }
    const float scale    = 1.0f / std::sqrt(static_cast<float>(block_size));
    const __m256 v_scale = _mm256_set1_ps(scale);

    for (uint32_t base = 0; base < k; base += block_size) {
        float* b = vec + base;
        // Fuse stages len = 1, 2, 4 completely inside YMM registers!
        for (uint32_t i = 0; i < block_size; i += 8) {
            __m256 x = _mm256_loadu_ps(b + i);
            // len = 1: (0+1, 0-1, 2+3, 2-3, 4+5, 4-5, 6+7, 6-7)
            __m256 a1 = _mm256_permute_ps(x, 0xA0); // 0,0,2,2
            __m256 b1 = _mm256_permute_ps(x, 0xF5); // 1,1,3,3
            x         = _mm256_addsub_ps(a1, _mm256_xor_ps(b1, _mm256_setr_ps(-0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f)));
            // Wait: addsub computes even: a - b, odd: a + b; with -b -> even: a + b, odd: a - b! Exact!
            // len = 2: (0+2, 1+3, 0-2, 1-3)
            __m256 a2 = _mm256_shuffle_ps(x, x, 0x44); // 0,1,0,1
            __m256 b2 = _mm256_shuffle_ps(x, x, 0xEE); // 2,3,2,3
            b2        = _mm256_xor_ps(b2, _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f));
            x         = _mm256_add_ps(a2, b2);
            // len = 4: cross 128-bit lanes
            __m128 lo = _mm256_castps256_ps128(x);
            __m128 hi = _mm256_extractf128_ps(x, 1);
            x         = _mm256_set_m128(_mm_sub_ps(lo, hi), _mm_add_ps(lo, hi));
            if (block_size == 8) {
                x = _mm256_mul_ps(x, v_scale);
            }
            _mm256_storeu_ps(b + i, x);
        }

        for (uint32_t len = 8; len < block_size; len <<= 1) {
            const bool is_last = ((len << 1) == block_size);
            for (uint32_t i = 0; i < block_size; i += (len << 1)) {
                for (uint32_t j = 0; j < len; j += 8) {
                    const __m256 u = _mm256_loadu_ps(b + i + j);
                    const __m256 v = _mm256_loadu_ps(b + i + len + j);
                    __m256 s0      = _mm256_add_ps(u, v);
                    __m256 s1      = _mm256_sub_ps(u, v);
                    if (is_last) {
                        s0 = _mm256_mul_ps(s0, v_scale);
                        s1 = _mm256_mul_ps(s1, v_scale);
                    }
                    _mm256_storeu_ps(b + i + j,       s0);
                    _mm256_storeu_ps(b + i + len + j, s1);
                }
            }
        }
    }
}

MOKSHA_QACT_AVX2 void fwht_apply_signs_avx2(float* vec, const int32_t* signs, uint32_t k) noexcept {
    const __m256i sign_hi = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
    uint32_t i = 0;
    for (; i + 8 <= k; i += 8) {
        // Arithmetic shift-right or sign-bit mask: signs[i] < 0 has bit 31 == 1!
        const __m256i sv   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(signs + i));
        const __m256  flip = _mm256_castsi256_ps(_mm256_and_si256(sv, sign_hi));
        const __m256  xv   = _mm256_loadu_ps(vec + i);
        _mm256_storeu_ps(vec + i, _mm256_xor_ps(xv, flip));
    }
    for (; i < k; ++i) {
        if (signs[i] < 0) vec[i] = -vec[i];
    }
}
#elif defined(__aarch64__) || defined(_M_ARM64)
void fwht_blocks_inplace_neon(float* vec, uint32_t k, uint32_t block_size) noexcept {
    if (block_size < 4 || (block_size & (block_size - 1)) != 0 || (k % block_size) != 0) {
        fwht_blocks_inplace_scalar(vec, k, block_size);
        return;
    }
    const float scale        = 1.0f / std::sqrt(static_cast<float>(block_size));
    const float32x4_t vscale = vdupq_n_f32(scale);

    for (uint32_t base = 0; base < k; base += block_size) {
        float* b = vec + base;
        for (uint32_t i = 0; i < block_size; i += 4) {
            const float32x4_t x = vld1q_f32(b + i);
            const float x0 = vgetq_lane_f32(x, 0), x1 = vgetq_lane_f32(x, 1);
            const float x2 = vgetq_lane_f32(x, 2), x3 = vgetq_lane_f32(x, 3);
            const float a0 = x0 + x1, a1 = x0 - x1;
            const float a2 = x2 + x3, a3 = x2 - x3;
            float r[4]     = {a0 + a2, a1 + a3, a0 - a2, a1 - a3};
            float32x4_t y  = vld1q_f32(r);
            if (block_size == 4) y = vmulq_f32(y, vscale);
            vst1q_f32(b + i, y);
        }
        for (uint32_t len = 4; len < block_size; len <<= 1) {
            const bool is_last = ((len << 1) == block_size);
            for (uint32_t i = 0; i < block_size; i += (len << 1)) {
                for (uint32_t j = 0; j < len; j += 4) {
                    const float32x4_t u = vld1q_f32(b + i + j);
                    const float32x4_t v = vld1q_f32(b + i + len + j);
                    float32x4_t s0      = vaddq_f32(u, v);
                    float32x4_t s1      = vsubq_f32(u, v);
                    if (is_last) {
                        s0 = vmulq_f32(s0, vscale);
                        s1 = vmulq_f32(s1, vscale);
                    }
                    vst1q_f32(b + i + j,       s0);
                    vst1q_f32(b + i + len + j, s1);
                }
            }
        }
    }
}

void fwht_apply_signs_neon(float* vec, const int32_t* signs, uint32_t k) noexcept {
    const uint32x4_t sign_hi = vdupq_n_u32(0x80000000u);
    uint32_t i = 0;
    for (; i + 4 <= k; i += 4) {
        const uint32x4_t sv   = vreinterpretq_u32_s32(vld1q_s32(signs + i));
        const uint32x4_t flip = vandq_u32(sv, sign_hi);
        const uint32x4_t xv   = vreinterpretq_u32_f32(vld1q_f32(vec + i));
        vst1q_f32(vec + i, vreinterpretq_f32_u32(veorq_u32(xv, flip)));
    }
    for (; i < k; ++i) {
        if (signs[i] < 0) vec[i] = -vec[i];
    }
}
#endif

void fwht_apply_signs(float* vec, const int32_t* signs, uint32_t k) noexcept {
    if (!signs) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_features().has_avx2) {
        fwht_apply_signs_avx2(vec, signs, k);
        return;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    fwht_apply_signs_neon(vec, signs, k);
    return;
#endif
    for (uint32_t i = 0; i < k; ++i) {
        if (signs[i] < 0) vec[i] = -vec[i];
    }
}

} // namespace

void prism_fwht_forward(const float* src, float* dst, uint32_t k, uint32_t block_size,
                        const int32_t* signs, uint32_t perm_nk, uint32_t perm_nv) noexcept {
    if (k == 0) return;
    if (perm_nk > 0 && perm_nv > perm_nk && (perm_nv % perm_nk) == 0 && (k % perm_nv) == 0) {
        MOKSHA_ASSERT(src != dst, "prism_fwht_forward permutation requires distinct src and dst");
        const uint32_t hd  = k / perm_nv;
        const uint32_t rep = perm_nv / perm_nk;
        for (uint32_t ik = 0; ik < perm_nk; ++ik) {
            for (uint32_t ir = 0; ir < rep; ++ir) {
                const float* s = src + static_cast<size_t>(ir * perm_nk + ik) * hd;
                float*       d = dst + static_cast<size_t>(ik * rep + ir) * hd;
                std::memcpy(d, s, hd * sizeof(float));
            }
        }
    } else if (src != dst) {
        std::memcpy(dst, src, k * sizeof(float));
    }

    fwht_apply_signs(dst, signs, k);

#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_features().has_avx2) {
        fwht_blocks_inplace_avx2(dst, k, block_size);
        return;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    fwht_blocks_inplace_neon(dst, k, block_size);
    return;
#endif
    fwht_blocks_inplace_scalar(dst, k, block_size);
}

void prism_fwht_inverse_inplace(float* vec, uint32_t k, uint32_t block_size,
                                const int32_t* signs) noexcept {
    if (k == 0) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_features().has_avx2) {
        fwht_blocks_inplace_avx2(vec, k, block_size);
    } else {
        fwht_blocks_inplace_scalar(vec, k, block_size);
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    fwht_blocks_inplace_neon(vec, k, block_size);
#else
    fwht_blocks_inplace_scalar(vec, k, block_size);
#endif
    fwht_apply_signs(vec, signs, k);
}

} // namespace moksha
