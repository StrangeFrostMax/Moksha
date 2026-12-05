#include "src/kv/turbo_roto_kv.h"
#include "src/core/topology.h"
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace moksha {

namespace {

inline constexpr float kThresh3[7] = {
    -1.74793f, -1.04996f, -0.50055f, 0.0f, +0.50055f, +1.04996f, +1.74793f
};

inline constexpr float kThresh4[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.52245f, -0.25825f, 0.0f,
    +0.25825f, +0.52245f, +0.79955f, +1.09925f, +1.4371f, +1.8435f, +2.4008f
};

MOKSHA_FORCE_INLINE uint8_t quant_lloyd3(float z) noexcept {
    // Binary search in 3 branchless comparisons over 7 midpoints!
    uint8_t idx = (z >= kThresh3[3]) ? 4u : 0u;
    idx += (z >= kThresh3[idx + 1]) ? 2u : 0u;
    idx += (z >= kThresh3[idx]) ? 1u : 0u;
    return idx;
}

MOKSHA_FORCE_INLINE uint8_t quant_lloyd4(float z) noexcept {
    // Binary search in 4 branchless comparisons over 15 midpoints!
    uint8_t idx = (z >= kThresh4[7]) ? 8u : 0u;
    idx += (z >= kThresh4[idx + 3]) ? 4u : 0u;
    idx += (z >= kThresh4[idx + 1]) ? 2u : 0u;
    idx += (z >= kThresh4[idx]) ? 1u : 0u;
    return idx;
}

MOKSHA_FORCE_INLINE void pack_32x3bits(const uint8_t idx[32], uint8_t out[12]) noexcept {
    // Pack 8 indices (24 bits = 3 bytes) x 4 groups = 12 bytes
    for (int g = 0; g < 4; ++g) {
        const uint8_t* p = idx + g * 8;
        const uint32_t bits =
            static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 3) |
            (static_cast<uint32_t>(p[2]) << 6) | (static_cast<uint32_t>(p[3]) << 9) |
            (static_cast<uint32_t>(p[4]) << 12) | (static_cast<uint32_t>(p[5]) << 15) |
            (static_cast<uint32_t>(p[6]) << 18) | (static_cast<uint32_t>(p[7]) << 21);
        out[g * 3 + 0] = static_cast<uint8_t>(bits & 0xFFu);
        out[g * 3 + 1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
        out[g * 3 + 2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
    }
}

MOKSHA_FORCE_INLINE void unpack_32x3bits(const uint8_t in[12], uint8_t idx[32]) noexcept {
    for (int g = 0; g < 4; ++g) {
        const uint32_t bits = static_cast<uint32_t>(in[g * 3 + 0]) |
                              (static_cast<uint32_t>(in[g * 3 + 1]) << 8) |
                              (static_cast<uint32_t>(in[g * 3 + 2]) << 16);
        uint8_t* p = idx + g * 8;
        p[0] = static_cast<uint8_t>(bits & 7u);
        p[1] = static_cast<uint8_t>((bits >> 3) & 7u);
        p[2] = static_cast<uint8_t>((bits >> 6) & 7u);
        p[3] = static_cast<uint8_t>((bits >> 9) & 7u);
        p[4] = static_cast<uint8_t>((bits >> 12) & 7u);
        p[5] = static_cast<uint8_t>((bits >> 15) & 7u);
        p[6] = static_cast<uint8_t>((bits >> 18) & 7u);
        p[7] = static_cast<uint8_t>((bits >> 21) & 7u);
    }
}

uint32_t largest_pow2_le(uint32_t n) noexcept {
    uint32_t p = 1;
    while ((p << 1) <= n) p <<= 1;
    return p;
}

void fwht_pow2_inplace_scalar(float* buf, uint32_t c) noexcept {
    if (c <= 1) return;
    for (uint32_t len = 1; len < c; len <<= 1) {
        const uint32_t step = len << 1;
        for (uint32_t i = 0; i < c; i += step) {
            for (uint32_t j = 0; j < len; ++j) {
                const float u    = buf[i + j];
                const float v    = buf[i + len + j];
                buf[i + j]       = u + v;
                buf[i + len + j] = u - v;
            }
        }
    }
    const float norm = 1.0f / std::sqrt(static_cast<float>(c));
    for (uint32_t i = 0; i < c; ++i) buf[i] *= norm;
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_KV_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define MOKSHA_KV_AVX2
#endif

MOKSHA_KV_AVX2 void fwht_pow2_inplace_avx2(float* buf, uint32_t c) noexcept {
    if (c < 8) {
        fwht_pow2_inplace_scalar(buf, c);
        return;
    }
    const float  norm   = 1.0f / std::sqrt(static_cast<float>(c));
    const __m256 v_norm = _mm256_set1_ps(norm);
    const __m256 neg_all = _mm256_set1_ps(-0.0f);
    const __m256 neg_23  = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);

    // Unaligned SIMD loads/stores so arbitrary sub-block offsets (e.g. dim=80 -> 64+16) never fault!
    for (uint32_t i = 0; i < c; i += 8) {
        __m256 x  = _mm256_loadu_ps(buf + i);
        __m256 a1 = _mm256_permute_ps(x, 0xA0);
        __m256 b1 = _mm256_permute_ps(x, 0xF5);
        x         = _mm256_addsub_ps(a1, _mm256_xor_ps(b1, neg_all));

        __m256 a2 = _mm256_shuffle_ps(x, x, 0x44);
        __m256 b2 = _mm256_xor_ps(_mm256_shuffle_ps(x, x, 0xEE), neg_23);
        x         = _mm256_add_ps(a2, b2);

        __m128 lo = _mm256_castps256_ps128(x);
        __m128 hi = _mm256_extractf128_ps(x, 1);
        x         = _mm256_set_m128(_mm_sub_ps(lo, hi), _mm_add_ps(lo, hi));
        if (c == 8) x = _mm256_mul_ps(x, v_norm);
        _mm256_storeu_ps(buf + i, x);
    }

    for (uint32_t len = 8; len < c; len <<= 1) {
        const bool is_last = ((len << 1) == c);
        for (uint32_t i = 0; i < c; i += (len << 1)) {
            for (uint32_t j = 0; j < len; j += 8) {
                const __m256 u = _mm256_loadu_ps(buf + i + j);
                const __m256 v = _mm256_loadu_ps(buf + i + len + j);
                __m256 s0      = _mm256_add_ps(u, v);
                __m256 s1      = _mm256_sub_ps(u, v);
                if (is_last) {
                    s0 = _mm256_mul_ps(s0, v_norm);
                    s1 = _mm256_mul_ps(s1, v_norm);
                }
                _mm256_storeu_ps(buf + i + j,       s0);
                _mm256_storeu_ps(buf + i + len + j, s1);
            }
        }
    }
}

MOKSHA_KV_AVX2 void apply_seeded_signs_avx2(float* buf, uint32_t dim, uint64_t seed) noexcept {
    SplitMix64 rng(seed);
    const __m256i bit_sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i sign_hi = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
    uint32_t i = 0;
    while (i < dim) {
        const uint64_t mask = rng.next_u64();
        uint32_t b = 0;
        for (; b + 8 <= 64 && i + 8 <= dim; b += 8, i += 8) {
            const uint8_t byte_m  = static_cast<uint8_t>((mask >> b) & 0xFFu);
            const __m256i m_bcast = _mm256_set1_epi32(static_cast<int32_t>(byte_m));
            const __m256i active  = _mm256_cmpeq_epi32(_mm256_and_si256(m_bcast, bit_sel), bit_sel);
            const __m256  x_flip  = _mm256_castsi256_ps(_mm256_and_si256(active, sign_hi));
            const __m256  v       = _mm256_loadu_ps(buf + i);
            _mm256_storeu_ps(buf + i, _mm256_xor_ps(v, x_flip));
        }
        for (; b < 64 && i < dim; ++b, ++i) {
            if ((mask >> b) & 1ULL) buf[i] = -buf[i];
        }
    }
}
#elif defined(__aarch64__) || defined(_M_ARM64)
void fwht_pow2_inplace_neon(float* buf, uint32_t c) noexcept {
    if (c < 4) {
        fwht_pow2_inplace_scalar(buf, c);
        return;
    }
    const float norm        = 1.0f / std::sqrt(static_cast<float>(c));
    const float32x4_t vnorm = vdupq_n_f32(norm);

    for (uint32_t i = 0; i < c; i += 4) {
        float32x4_t x = vld1q_f32(buf + i); // [x0, x1, x2, x3]
        const float x0 = vgetq_lane_f32(x, 0), x1 = vgetq_lane_f32(x, 1);
        const float x2 = vgetq_lane_f32(x, 2), x3 = vgetq_lane_f32(x, 3);
        const float a0 = x0 + x1, a1 = x0 - x1;
        const float a2 = x2 + x3, a3 = x2 - x3;
        float r[4] = {a0 + a2, a1 + a3, a0 - a2, a1 - a3};
        float32x4_t y = vld1q_f32(r);
        if (c == 4) y = vmulq_f32(y, vnorm);
        vst1q_f32(buf + i, y);
    }

    for (uint32_t len = 4; len < c; len <<= 1) {
        const bool is_last = ((len << 1) == c);
        for (uint32_t i = 0; i < c; i += (len << 1)) {
            for (uint32_t j = 0; j < len; j += 4) {
                const float32x4_t u = vld1q_f32(buf + i + j);
                const float32x4_t v = vld1q_f32(buf + i + len + j);
                float32x4_t s0      = vaddq_f32(u, v);
                float32x4_t s1      = vsubq_f32(u, v);
                if (is_last) {
                    s0 = vmulq_f32(s0, vnorm);
                    s1 = vmulq_f32(s1, vnorm);
                }
                vst1q_f32(buf + i + j,       s0);
                vst1q_f32(buf + i + len + j, s1);
            }
        }
    }
}
#endif

void fwht_pow2_inplace(float* buf, uint32_t c) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_features().has_avx2) {
        fwht_pow2_inplace_avx2(buf, c);
        return;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    fwht_pow2_inplace_neon(buf, c);
    return;
#endif
    fwht_pow2_inplace_scalar(buf, c);
}

void apply_seeded_signs(float* buf, uint32_t dim, uint64_t seed) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_features().has_avx2) {
        apply_seeded_signs_avx2(buf, dim, seed);
        return;
    }
#endif
    SplitMix64 rng(seed);
    uint32_t i = 0;
    while (i < dim) {
        const uint64_t mask = rng.next_u64();
        for (uint32_t b = 0; b < 64 && i < dim; ++b, ++i) {
            if ((mask >> b) & 1ULL) {
                buf[i] = -buf[i];
            }
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
MOKSHA_KV_AVX2 float avx2_dot_roto4(const block_q8_0* q_q8, const BlockRoto4* k_r4, uint32_t nb) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLloydMax4_S8));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        const float dq     = fp16_to_fp32(q_q8[b].d);
        const float sigma  = fp16_to_fp32(k_r4[b].sigma_fp16);
        const __m128i q16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k_r4[b].nibbles));
        const __m128i qlo  = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
        const __m128i qhi  = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
        const __m256i idx  = _mm256_set_m128i(qhi, qlo);

        // 1-cycle 32-way Gaussian Lloyd-Max centroid decode via vpshufb!
        const __m256i k_s8 = _mm256_shuffle_epi8(lut256, idx);
        const __m256i q_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_q8[b].qs));

        const __m256i ak   = _mm256_abs_epi8(k_s8);
        const __m256i sq   = _mm256_sign_epi8(q_s8, k_s8);
        const __m256i p32  = _mm256_madd_epi16(_mm256_maddubs_epi16(ak, sq), ones16);

        __m128i hi = _mm256_extracti128_si256(p32, 1);
        __m128i lo = _mm256_castsi256_si128(p32);
        __m128i s  = _mm_add_epi32(lo, hi);
        s          = _mm_hadd_epi32(s, s);
        s          = _mm_hadd_epi32(s, s);
        total += (dq * sigma * kLloydMax4_S8Scale) * static_cast<float>(_mm_cvtsi128_si32(s));
    }
    return total;
}

// SealKV: <q, k> where k is coded as (mu + residual), mu being a per-channel block mean
// kept in int8 with one fp32 scale per block. <q, mu> is a short integer dot against a
// head_dim-sized table -- no per-token work at all -- and <q, residual> is the ROTO4 kernel
// unchanged. Costs 2 extra instructions per 32 dims at read time while removing most of the
// quantisation error; see docs/SEALKV_BLOCK_MEAN.md.
MOKSHA_KV_AVX2 float avx2_dot_seal4(const block_q8_0* q_q8, const int8_t* mu_i8, float mu_scale,
                                    const BlockRoto4* k_r4, uint32_t nb) noexcept {
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float   dq = fp16_to_fp32(q_q8[b].d);
        const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_q8[b].qs));
        const __m256i ml = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(mu_i8 + b * 32)));
        const __m256i mh = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(mu_i8 + b * 32 + 16)));
        const __m256i ql = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q8));
        const __m256i qh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q8, 1));
        const __m256i p  = _mm256_add_epi32(_mm256_madd_epi16(ql, ml),
                                            _mm256_madd_epi16(qh, mh));
        __m128i z = _mm_add_epi32(_mm256_extracti128_si256(p, 1), _mm256_castsi256_si128(p));
        z = _mm_hadd_epi32(z, z);
        z = _mm_hadd_epi32(z, z);
        total += dq * mu_scale * static_cast<float>(_mm_cvtsi128_si32(z));
    }
    return total + avx2_dot_roto4(q_q8, k_r4, nb);
}

MOKSHA_KV_AVX2 float avx2_dot_turbo4(const block_q8_0* q_q8, const uint8_t* k_t4, uint32_t nb) noexcept {
    uint16_t sig_h = 0;
    std::memcpy(&sig_h, k_t4, sizeof(uint16_t));
    const float sigma = fp16_to_fp32(sig_h) * kLloydMax4_S8Scale;
    const uint8_t* nibbles = k_t4 + sizeof(uint16_t);

    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLloydMax4_S8));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        const float dq     = fp16_to_fp32(q_q8[b].d);
        const __m128i q16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nibbles + b * 16));
        const __m128i qlo  = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
        const __m128i qhi  = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
        const __m256i idx  = _mm256_set_m128i(qhi, qlo);

        const __m256i k_s8 = _mm256_shuffle_epi8(lut256, idx);
        const __m256i q_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_q8[b].qs));

        const __m256i ak   = _mm256_abs_epi8(k_s8);
        const __m256i sq   = _mm256_sign_epi8(q_s8, k_s8);
        const __m256i p32  = _mm256_madd_epi16(_mm256_maddubs_epi16(ak, sq), ones16);

        __m128i hi = _mm256_extracti128_si256(p32, 1);
        __m128i lo = _mm256_castsi256_si128(p32);
        __m128i s  = _mm_add_epi32(lo, hi);
        s          = _mm_hadd_epi32(s, s);
        s          = _mm_hadd_epi32(s, s);
        total += dq * static_cast<float>(_mm_cvtsi128_si32(s));
    }
    return total * sigma;
}

MOKSHA_KV_AVX2 float avx2_dot_roto3(const block_q8_0* q_q8, const BlockRoto3* k_r3, uint32_t nb) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLloydMax3_S8));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i ones16 = _mm256_set1_epi16(1);
    uint8_t idx_buf[32];
    float total = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        const float dq    = fp16_to_fp32(q_q8[b].d);
        const float sigma = fp16_to_fp32(k_r3[b].sigma_fp16);
        unpack_32x3bits(k_r3[b].packed3, idx_buf);
        const __m256i idx  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx_buf));
        const __m256i k_s8 = _mm256_shuffle_epi8(lut256, idx);
        const __m256i q_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_q8[b].qs));

        const __m256i ak  = _mm256_abs_epi8(k_s8);
        const __m256i sq  = _mm256_sign_epi8(q_s8, k_s8);
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak, sq), ones16);

        __m128i hi = _mm256_extracti128_si256(p32, 1);
        __m128i lo = _mm256_castsi256_si128(p32);
        __m128i s  = _mm_add_epi32(lo, hi);
        s          = _mm_hadd_epi32(s, s);
        s          = _mm_hadd_epi32(s, s);
        total += (dq * sigma * kLloydMax3_S8Scale) * static_cast<float>(_mm_cvtsi128_si32(s));
    }
    return total;
}

MOKSHA_KV_AVX2 float avx2_dot_turbo3(const float* q_rot_f32, const uint8_t* k_bytes, uint32_t head_dim) noexcept {
    float sigma = 0.0f;
    std::memcpy(&sigma, k_bytes, sizeof(float));
    const uint8_t* p3 = k_bytes + sizeof(float);
    uint16_t r_norm_h = 0;
    std::memcpy(&r_norm_h, p3 + (head_dim * 3) / 8, sizeof(uint16_t));
    const float    r_norm = fp16_to_fp32(r_norm_h);
    const uint8_t* signs  = p3 + (head_dim * 3) / 8 + sizeof(uint16_t);

    const __m256 lut_f32  = _mm256_loadu_ps(kLloydMax3_F32);
    const __m256i bit_sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256  pos_one = _mm256_set1_ps(1.0f);
    const __m256  neg_one = _mm256_set1_ps(-1.0f);
    __m256 v_mse = _mm256_setzero_ps();
    __m256 v_qjl = _mm256_setzero_ps();

    uint8_t idx[32];
    for (uint32_t b = 0; b < head_dim / 32; ++b) {
        unpack_32x3bits(p3 + b * 12, idx);
        for (uint32_t sub = 0; sub < 4; ++sub) {
            const uint32_t gi      = b * 32 + sub * 8;
            const __m256   qv      = _mm256_loadu_ps(q_rot_f32 + gi);
            const __m128i  idx8    = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx + sub * 8));
            const __m256i  idx32   = _mm256_cvtepu8_epi32(idx8);
            const __m256   cent    = _mm256_permutevar8x32_ps(lut_f32, idx32);
            v_mse                  = _mm256_fmadd_ps(qv, cent, v_mse);

            const uint8_t  sbyte   = signs[b * 4 + sub];
            const __m256i  sb      = _mm256_set1_epi32(static_cast<int32_t>(sbyte));
            const __m256   is_pos  = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(sb, bit_sel), bit_sel));
            const __m256   sgn_vec = _mm256_blendv_ps(neg_one, pos_one, is_pos);
            v_qjl                  = _mm256_fmadd_ps(qv, sgn_vec, v_qjl);
        }
    }

    float mse_dot = 0.0f;
    {
        __m128 lo = _mm256_castps256_ps128(v_mse);
        __m128 hi = _mm256_extractf128_ps(v_mse, 1);
        __m128 s  = _mm_add_ps(lo, hi);
        s         = _mm_hadd_ps(s, s);
        s         = _mm_hadd_ps(s, s);
        mse_dot   = _mm_cvtss_f32(s);
    }
    float qjl_dot = 0.0f;
    {
        __m128 lo = _mm256_castps256_ps128(v_qjl);
        __m128 hi = _mm256_extractf128_ps(v_qjl, 1);
        __m128 s  = _mm_add_ps(lo, hi);
        s         = _mm_hadd_ps(s, s);
        s         = _mm_hadd_ps(s, s);
        qjl_dot   = _mm_cvtss_f32(s);
    }
    constexpr float kSqrtPiOver2 = 1.253314137f;
    // Exact unbiased QJL inner-product estimator under unit-norm orthogonal FWHT:
    // E[<q_rot, sign(r_rot)>] = sqrt(2 / pi) * sqrt(d) * (<q, r> / ||r||_2)
    // => <q, r>_hat = sqrt(pi / 2) * (||r||_2 / sqrt(d)) * <q_rot, sign(r_rot)>
    const float qjl_term = (r_norm > 0.0f)
                               ? (kSqrtPiOver2 * (r_norm / std::sqrt(static_cast<float>(head_dim))) * qjl_dot)
                               : 0.0f;
    return sigma * mse_dot + qjl_term;
}

MOKSHA_KV_AVX2 float avx2_dot_fp16(const float* q_f32, const uint16_t* kh, uint32_t head_dim) noexcept {
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= head_dim; i += 8) {
        const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + i));
        const __m256  kf = _mm256_cvtph_ps(h8);
        const __m256  qf = _mm256_loadu_ps(q_f32 + i);
        acc              = _mm256_fmadd_ps(qf, kf, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s         = _mm_hadd_ps(s, s);
    s         = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < head_dim; ++i) sum += q_f32[i] * fp16_to_fp32(kh[i]);
    return sum;
}

MOKSHA_KV_AVX2 void avx2_madd_fp16(float weight, const uint16_t* vh, uint32_t head_dim, float* acc) noexcept {
    const __m256 vw = _mm256_set1_ps(weight);
    uint32_t i = 0;
    for (; i + 8 <= head_dim; i += 8) {
        const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vh + i));
        const __m256  vf = _mm256_cvtph_ps(h8);
        const __m256  va = _mm256_loadu_ps(acc + i);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vw, vf, va));
    }
    for (; i < head_dim; ++i) acc[i] += weight * fp16_to_fp32(vh[i]);
}

MOKSHA_KV_AVX2 void avx2_madd_f32(float weight, const float* vf, uint32_t head_dim, float* acc) noexcept {
    const __m256 vw = _mm256_set1_ps(weight);
    uint32_t i = 0;
    for (; i + 8 <= head_dim; i += 8) {
        const __m256 v  = _mm256_loadu_ps(vf + i);
        const __m256 va = _mm256_loadu_ps(acc + i);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vw, v, va));
    }
    for (; i < head_dim; ++i) acc[i] += weight * vf[i];
}

MOKSHA_KV_AVX2 void avx2_madd_lloyd4_block32(float ws, const uint8_t* nib16, float* acc32,
                                             __m256 lut_lo, __m256 lut_hi) noexcept {
    const __m256  vws  = _mm256_set1_ps(ws);
    const __m128i q16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib16));
    const __m128i m0f  = _mm_set1_epi8(0x0F);
    const __m128i qlo  = _mm_and_si128(q16, m0f);
    const __m128i qhi  = _mm_and_si128(_mm_srli_epi16(q16, 4), m0f);

    auto madd8 = [&](__m128i idx8, float* dst) MOKSHA_KV_AVX2 {
        const __m256i idx32 = _mm256_cvtepu8_epi32(idx8);
        const __m256  clo   = _mm256_permutevar8x32_ps(lut_lo, idx32);
        const __m256  chi   = _mm256_permutevar8x32_ps(lut_hi, idx32);
        const __m256  sel   = _mm256_castsi256_ps(_mm256_slli_epi32(idx32, 28));
        const __m256  cent  = _mm256_blendv_ps(clo, chi, sel);
        _mm256_storeu_ps(dst, _mm256_fmadd_ps(vws, cent, _mm256_loadu_ps(dst)));
    };

    madd8(qlo,                        acc32 + 0);
    madd8(_mm_srli_si128(qlo, 8),     acc32 + 8);
    madd8(qhi,                        acc32 + 16);
    madd8(_mm_srli_si128(qhi, 8),     acc32 + 24);
}

MOKSHA_KV_AVX2 void avx2_madd_roto4(float weight, const BlockRoto4* v_r4, uint32_t nb, float* acc) noexcept {
    const __m256 lut_lo = _mm256_loadu_ps(kLloydMax4_F32 + 0);
    const __m256 lut_hi = _mm256_loadu_ps(kLloydMax4_F32 + 8);
    for (uint32_t b = 0; b < nb; ++b) {
        const float ws = weight * fp16_to_fp32(v_r4[b].sigma_fp16);
        avx2_madd_lloyd4_block32(ws, v_r4[b].nibbles, acc + b * 32, lut_lo, lut_hi);
    }
}

MOKSHA_KV_AVX2 void avx2_madd_turbo4(float weight, const uint8_t* v_t4, uint32_t nb, float* acc) noexcept {
    uint16_t sig_h = 0;
    std::memcpy(&sig_h, v_t4, sizeof(uint16_t));
    const float ws = weight * fp16_to_fp32(sig_h);
    const uint8_t* nib = v_t4 + sizeof(uint16_t);
    const __m256 lut_lo = _mm256_loadu_ps(kLloydMax4_F32 + 0);
    const __m256 lut_hi = _mm256_loadu_ps(kLloydMax4_F32 + 8);
    for (uint32_t b = 0; b < nb; ++b) {
        avx2_madd_lloyd4_block32(ws, nib + b * 16, acc + b * 32, lut_lo, lut_hi);
    }
}
#elif defined(__aarch64__) || defined(_M_ARM64)
inline int32_t neon_dot_s8x32(int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1) noexcept {
    int16x8_t p0 = vmull_s8(vget_low_s8(a0),  vget_low_s8(b0));
    p0           = vmlal_s8(p0, vget_high_s8(a0), vget_high_s8(b0));
    int16x8_t p1 = vmull_s8(vget_low_s8(a1),  vget_low_s8(b1));
    p1           = vmlal_s8(p1, vget_high_s8(a1), vget_high_s8(b1));
    return vaddlvq_s16(p0) + vaddlvq_s16(p1);
}

float neon_dot_roto4(const block_q8_0* q_q8, const BlockRoto4* k_r4, uint32_t nb) noexcept {
    const int8x16_t  lut = vld1q_s8(kLloydMax4_S8);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float dq        = fp16_to_fp32(q_q8[b].d);
        const float sigma     = fp16_to_fp32(k_r4[b].sigma_fp16);
        const uint8x16_t q16  = vld1q_u8(k_r4[b].nibbles);
        const int8x16_t k0    = vqtbl1q_s8(lut, vandq_u8(q16, m0f));
        const int8x16_t k1    = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
        const int32_t dot_i32 = neon_dot_s8x32(k0, k1, vld1q_s8(q_q8[b].qs + 0), vld1q_s8(q_q8[b].qs + 16));
        total += (dq * sigma * kLloydMax4_S8Scale) * static_cast<float>(dot_i32);
    }
    return total;
}

float neon_dot_turbo4(const block_q8_0* q_q8, const uint8_t* k_t4, uint32_t nb) noexcept {
    uint16_t sig_h = 0;
    std::memcpy(&sig_h, k_t4, sizeof(uint16_t));
    const float sigma     = fp16_to_fp32(sig_h) * kLloydMax4_S8Scale;
    const uint8_t* nib    = k_t4 + sizeof(uint16_t);
    const int8x16_t  lut  = vld1q_s8(kLloydMax4_S8);
    const uint8x16_t m0f  = vdupq_n_u8(0x0F);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float dq        = fp16_to_fp32(q_q8[b].d);
        const uint8x16_t q16  = vld1q_u8(nib + b * 16);
        const int8x16_t k0    = vqtbl1q_s8(lut, vandq_u8(q16, m0f));
        const int8x16_t k1    = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
        const int32_t dot_i32 = neon_dot_s8x32(k0, k1, vld1q_s8(q_q8[b].qs + 0), vld1q_s8(q_q8[b].qs + 16));
        total += dq * static_cast<float>(dot_i32);
    }
    return total * sigma;
}

#if !defined(_MSC_VER)
float neon_dot_fp16(const float* q_f32, const uint16_t* kh, uint32_t head_dim) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= head_dim; i += 8) {
        const uint16x8_t h8 = vld1q_u16(kh + i);
        acc0 = vfmaq_f32(acc0, vld1q_f32(q_f32 + i),     vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h8))));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q_f32 + i + 4), vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h8))));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < head_dim; ++i) sum += q_f32[i] * fp16_to_fp32(kh[i]);
    return sum;
}

void neon_madd_fp16(float weight, const uint16_t* vh, uint32_t head_dim, float* acc) noexcept {
    const float32x4_t vw = vdupq_n_f32(weight);
    uint32_t i = 0;
    for (; i + 8 <= head_dim; i += 8) {
        const uint16x8_t h8 = vld1q_u16(vh + i);
        vst1q_f32(acc + i,     vfmaq_f32(vld1q_f32(acc + i),     vw, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h8)))));
        vst1q_f32(acc + i + 4, vfmaq_f32(vld1q_f32(acc + i + 4), vw, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h8)))));
    }
    for (; i < head_dim; ++i) acc[i] += weight * fp16_to_fp32(vh[i]);
}
#endif

void neon_madd_f32(float weight, const float* vf, uint32_t head_dim, float* acc) noexcept {
    const float32x4_t vw = vdupq_n_f32(weight);
    uint32_t i = 0;
    for (; i + 4 <= head_dim; i += 4) {
        vst1q_f32(acc + i, vfmaq_f32(vld1q_f32(acc + i), vw, vld1q_f32(vf + i)));
    }
    for (; i < head_dim; ++i) acc[i] += weight * vf[i];
}

void neon_madd_lloyd4_block32(float ws_s8, const uint8_t* nib16, float* acc32, int8x16_t lut) noexcept {
    const float32x4_t vws = vdupq_n_f32(ws_s8);
    const uint8x16_t  q16 = vld1q_u8(nib16);
    const int8x16_t   v0  = vqtbl1q_s8(lut, vandq_u8(q16, vdupq_n_u8(0x0F)));
    const int8x16_t   v1  = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
    auto madd16 = [&](int8x16_t s8, float* dst) {
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(s8));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(s8));
        vst1q_f32(dst + 0,  vfmaq_f32(vld1q_f32(dst + 0),  vws, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)))));
        vst1q_f32(dst + 4,  vfmaq_f32(vld1q_f32(dst + 4),  vws, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)))));
        vst1q_f32(dst + 8,  vfmaq_f32(vld1q_f32(dst + 8),  vws, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)))));
        vst1q_f32(dst + 12, vfmaq_f32(vld1q_f32(dst + 12), vws, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)))));
    };
    madd16(v0, acc32 + 0);
    madd16(v1, acc32 + 16);
}
#endif

} // namespace

// Turbo3 Key layout per head_dim (multiple of 32):
//   [float sigma_head (4 B)] + [packed 3-bit centroids (head_dim * 3 / 8 B)]
//   + [uint16_t qjl_res_norm_fp16 (2 B)] + [1-bit QJL sign residual (head_dim / 8 B)]
size_t kv_vec_bytes(moksha_kv_mode_t mode, uint32_t head_dim) noexcept {
    if (mode == MOKSHA_KV_FP16 || (head_dim % 32 != 0)) {
        return static_cast<size_t>(head_dim) * sizeof(uint16_t);
    }
    switch (mode) {
        case MOKSHA_KV_ROTO4:  return (head_dim / 32) * sizeof(BlockRoto4);
        case MOKSHA_KV_SEAL4:  return (head_dim / 32) * sizeof(BlockRoto4);  // same bytes
        case MOKSHA_KV_TURBO4: return sizeof(uint16_t) + (head_dim / 2);
        case MOKSHA_KV_ROTO3:  return (head_dim / 32) * sizeof(BlockRoto3);
        case MOKSHA_KV_TURBO3: return sizeof(float) + (head_dim * 3) / 8 + sizeof(uint16_t) + (head_dim / 8);
        default:               return static_cast<size_t>(head_dim) * sizeof(uint16_t);
    }
}

// Turbo3 Value layout omits the Key-only QJL residual tail:
//   [float sigma_head (4 B)] + [packed 3-bit centroids (head_dim * 3 / 8 B)] (100 B = 3.125 bpw at d=256)
size_t kv_val_vec_bytes(moksha_kv_mode_t mode, uint32_t head_dim) noexcept {
    if (mode == MOKSHA_KV_FP16 || (head_dim % 32 != 0)) {
        return static_cast<size_t>(head_dim) * sizeof(uint16_t);
    }
    if (mode == MOKSHA_KV_TURBO3) {
        return sizeof(float) + (head_dim * 3) / 8;
    }
    return kv_vec_bytes(mode, head_dim);
}

uint64_t make_kv_head_seed(uint32_t layer, uint32_t kv_head) noexcept {
    uint64_t x = 0x545552424F524F54ULL ^ (static_cast<uint64_t>(layer) << 24) ^ kv_head;
    SplitMix64 rng(x);
    return rng.next_u64();
}

void turbo_rotate(const float* x, float* out, uint32_t dim, uint64_t seed) noexcept {
    if (x != out) std::memcpy(out, x, dim * sizeof(float));
    apply_seeded_signs(out, dim, seed);
    uint32_t off = 0;
    while (off < dim) {
        const uint32_t c = largest_pow2_le(dim - off);
        fwht_pow2_inplace(out + off, c);
        off += c;
    }
}

void turbo_unrotate(const float* y, float* out, uint32_t dim, uint64_t seed) noexcept {
    if (y != out) std::memcpy(out, y, dim * sizeof(float));
    uint32_t off = 0;
    while (off < dim) {
        const uint32_t c = largest_pow2_le(dim - off);
        fwht_pow2_inplace(out + off, c);
        off += c;
    }
    apply_seeded_signs(out, dim, seed);
}

void encode_rotated_kv_seal(const float* r_vec, uint32_t head_dim, void* dst,
                            const int8_t* mu_i8, float mu_scale) noexcept {
    if (!mu_i8 || mu_scale == 0.0f) {
        encode_rotated_kv(MOKSHA_KV_ROTO4, r_vec, head_dim, dst);
        return;
    }
    float residual[512];
    if (head_dim > 512) {   // unreachable for supported head dims; fall back rather than truncate
        encode_rotated_kv(MOKSHA_KV_ROTO4, r_vec, head_dim, dst);
        return;
    }
    for (uint32_t i = 0; i < head_dim; ++i) {
        residual[i] = r_vec[i] - static_cast<float>(mu_i8[i]) * mu_scale;
    }
    encode_rotated_kv(MOKSHA_KV_ROTO4, residual, head_dim, dst);
}

void seal_build_block_mean(SealMeanTable& t, uint32_t block, const float* rotated_rows,
                           uint32_t count) noexcept {
    if (!t.mu_i8 || !t.mu_scale || block >= t.n_blocks || !rotated_rows || count == 0 ||
        t.head_dim == 0) {
        return;
    }
    const uint32_t d = t.head_dim;
    float mean[512];
    if (d > 512) return;   // head dims this engine supports are far below this
    for (uint32_t i = 0; i < d; ++i) mean[i] = 0.0f;
    for (uint32_t r = 0; r < count; ++r) {
        const float* row = rotated_rows + static_cast<size_t>(r) * d;
        for (uint32_t i = 0; i < d; ++i) mean[i] += row[i];
    }
    float amax = 0.0f;
    for (uint32_t i = 0; i < d; ++i) {
        mean[i] /= static_cast<float>(count);
        const float a = std::fabs(mean[i]);
        if (a > amax) amax = a;
    }
    // One scale for the whole block: int8 holds the shape, the scale holds the magnitude.
    // A block whose mean is entirely zero stores scale 0 and a zero table, which the dot
    // then contributes nothing from -- correct, and exactly the no-op case.
    const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv   = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    int8_t* dst = t.mu_i8 + static_cast<size_t>(block) * d;
    for (uint32_t i = 0; i < d; ++i) {
        float q = mean[i] * inv;
        q = (q > 127.0f) ? 127.0f : ((q < -127.0f) ? -127.0f : q);
        dst[i] = static_cast<int8_t>(q + (q >= 0.0f ? 0.5f : -0.5f));
    }
    t.mu_scale[block] = scale;
}

float dot_rotated_q_key_seal(const float* q_rot_f32, const block_q8_0* q_rot_q8,
                             const void* k_compressed, uint32_t head_dim,
                             const int8_t* mu_i8, float mu_scale) noexcept {
    // An unsealed block (or a zero-scale one) has no offset to add back: fall through to the
    // plain kernel, so a partially-filled cache is always correct, merely less accurate for
    // the blocks that have not sealed yet.
    if (!mu_i8 || mu_scale == 0.0f || !q_rot_q8 || (head_dim % 32) != 0) {
        return dot_rotated_q_key(MOKSHA_KV_ROTO4, q_rot_f32, q_rot_q8, k_compressed, head_dim);
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_features().has_avx2) {
        return avx2_dot_seal4(q_rot_q8, mu_i8, mu_scale,
                              static_cast<const BlockRoto4*>(k_compressed), head_dim / 32);
    }
#endif
    // Portable path: <q, mu> then <q, residual>.
    float total = 0.0f;
    for (uint32_t b = 0; b < head_dim / 32; ++b) {
        const float dq = fp16_to_fp32(q_rot_q8[b].d);
        int32_t isum = 0;
        for (int i = 0; i < 32; ++i) {
            isum += static_cast<int32_t>(mu_i8[b * 32 + i]) *
                    static_cast<int32_t>(q_rot_q8[b].qs[i]);
        }
        total += dq * mu_scale * static_cast<float>(isum);
    }
    return total + dot_rotated_q_key(MOKSHA_KV_ROTO4, q_rot_f32, q_rot_q8, k_compressed, head_dim);
}

void encode_rotated_kv(moksha_kv_mode_t mode, const float* r_vec, uint32_t head_dim,
                       void* dst, bool is_key_for_qjl) noexcept {
    if (mode == MOKSHA_KV_FP16 || (head_dim % 32 != 0)) {
        auto* out = static_cast<uint16_t*>(dst);
        for (uint32_t i = 0; i < head_dim; ++i) out[i] = fp32_to_fp16(r_vec[i]);
        return;
    }

    if (mode == MOKSHA_KV_TURBO4) {
        auto* bytes = static_cast<uint8_t*>(dst);
        float sq    = 0.0f;
        for (uint32_t i = 0; i < head_dim; ++i) sq += r_vec[i] * r_vec[i];
        const uint16_t sig_h = fp32_to_fp16(std::sqrt(sq / static_cast<float>(head_dim)));
        std::memcpy(bytes, &sig_h, sizeof(uint16_t));
        const float r_sig  = fp16_to_fp32(sig_h);
        const float inv_s  = (r_sig > 1e-12f) ? (1.0f / r_sig) : 0.0f;
        uint8_t* nibbles   = bytes + sizeof(uint16_t);
        for (uint32_t b = 0; b < head_dim / 32; ++b) {
            const float* rb = r_vec + b * 32;
            uint8_t* nb_out = nibbles + b * 16;
            for (int j = 0; j < 16; ++j) {
                const uint8_t i0 = quant_lloyd4(rb[j] * inv_s);
                const uint8_t i1 = quant_lloyd4(rb[j + 16] * inv_s);
                nb_out[j]        = static_cast<uint8_t>(i0 | (i1 << 4));
            }
        }
        return;
    }

    if (mode == MOKSHA_KV_ROTO4 || mode == MOKSHA_KV_SEAL4) {
        auto* out = static_cast<BlockRoto4*>(dst);
        const uint32_t nb = head_dim / 32;
        for (uint32_t b = 0; b < nb; ++b) {
            const float* rb = r_vec + b * 32;
            float sq = 0.0f;
            for (int i = 0; i < 32; ++i) sq += rb[i] * rb[i];
            const float sigma = std::sqrt(sq * (1.0f / 32.0f));
            out[b].sigma_fp16 = fp32_to_fp16(sigma);
            const float r_sig = fp16_to_fp32(out[b].sigma_fp16);
            const float inv_s = (r_sig > 1e-12f) ? (1.0f / r_sig) : 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t i0 = quant_lloyd4(rb[j] * inv_s);
                const uint8_t i1 = quant_lloyd4(rb[j + 16] * inv_s);
                out[b].nibbles[j] = static_cast<uint8_t>(i0 | (i1 << 4));
            }
        }
        return;
    }

    if (mode == MOKSHA_KV_ROTO3) {
        auto* out = static_cast<BlockRoto3*>(dst);
        const uint32_t nb = head_dim / 32;
        uint8_t idx[32];
        for (uint32_t b = 0; b < nb; ++b) {
            const float* rb = r_vec + b * 32;
            float sq = 0.0f;
            for (int i = 0; i < 32; ++i) sq += rb[i] * rb[i];
            const float sigma = std::sqrt(sq * (1.0f / 32.0f));
            out[b].sigma_fp16 = fp32_to_fp16(sigma);
            const float r_sig = fp16_to_fp32(out[b].sigma_fp16);
            const float inv_s = (r_sig > 1e-12f) ? (1.0f / r_sig) : 0.0f;
            for (int i = 0; i < 32; ++i) idx[i] = quant_lloyd3(rb[i] * inv_s);
            pack_32x3bits(idx, out[b].packed3);
        }
        return;
    }

    // MOKSHA_KV_TURBO3: per-head float sigma + 3-bit Lloyd-Max (+ 1-bit QJL residual for Keys ONLY!)
    auto* bytes = static_cast<uint8_t*>(dst);
    float sq = 0.0f;
    for (uint32_t i = 0; i < head_dim; ++i) sq += r_vec[i] * r_vec[i];
    const float sigma = std::sqrt(sq / static_cast<float>(head_dim));
    std::memcpy(bytes, &sigma, sizeof(float));
    uint8_t* p3 = bytes + sizeof(float);

    const float inv_s = (sigma > 1e-12f) ? (1.0f / sigma) : 0.0f;
    uint8_t  idx[32];
    float    res_sq    = 0.0f;
    uint8_t* qjl_signs = is_key_for_qjl ? (p3 + (head_dim * 3) / 8 + sizeof(uint16_t)) : nullptr;
    if (qjl_signs) {
        std::memset(qjl_signs, 0, head_dim / 8);
    }

    for (uint32_t b = 0; b < head_dim / 32; ++b) {
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t gi = b * 32 + j;
            const uint8_t  c  = quant_lloyd3(r_vec[gi] * inv_s);
            idx[j]            = c;
            if (qjl_signs) {
                const float err = r_vec[gi] - sigma * kLloydMax3_F32[c];
                res_sq += err * err;
                if (err >= 0.0f) {
                    qjl_signs[gi >> 3] |= static_cast<uint8_t>(1u << (gi & 7u));
                }
            }
        }
        pack_32x3bits(idx, p3 + b * 12);
    }

    if (is_key_for_qjl) {
        const uint16_t res_norm_h = fp32_to_fp16(std::sqrt(res_sq));
        std::memcpy(p3 + (head_dim * 3) / 8, &res_norm_h, sizeof(uint16_t));
    }
}

void decode_rotated_kv(moksha_kv_mode_t mode, const void* src, uint32_t head_dim,
                       float* r_out) noexcept {
    if (mode == MOKSHA_KV_FP16 || (head_dim % 32 != 0)) {
        const auto* in = static_cast<const uint16_t*>(src);
        for (uint32_t i = 0; i < head_dim; ++i) r_out[i] = fp16_to_fp32(in[i]);
        return;
    }

    if (mode == MOKSHA_KV_TURBO4) {
        const auto* bytes = static_cast<const uint8_t*>(src);
        uint16_t sig_h    = 0;
        std::memcpy(&sig_h, bytes, sizeof(uint16_t));
        const float s          = fp16_to_fp32(sig_h);
        const uint8_t* nibbles = bytes + sizeof(uint16_t);
        for (uint32_t b = 0; b < head_dim / 32; ++b) {
            const uint8_t* nb = nibbles + b * 16;
            float* dst        = r_out + b * 32;
            for (int j = 0; j < 16; ++j) {
                dst[j]      = s * kLloydMax4_F32[nb[j] & 0x0F];
                dst[j + 16] = s * kLloydMax4_F32[nb[j] >> 4];
            }
        }
        return;
    }

    if (mode == MOKSHA_KV_ROTO4) {
        const auto* in = static_cast<const BlockRoto4*>(src);
        for (uint32_t b = 0; b < head_dim / 32; ++b) {
            const float s = fp16_to_fp32(in[b].sigma_fp16);
            float* dst = r_out + b * 32;
            for (int j = 0; j < 16; ++j) {
                dst[j]      = s * kLloydMax4_F32[in[b].nibbles[j] & 0x0F];
                dst[j + 16] = s * kLloydMax4_F32[in[b].nibbles[j] >> 4];
            }
        }
        return;
    }

    if (mode == MOKSHA_KV_ROTO3) {
        const auto* in = static_cast<const BlockRoto3*>(src);
        uint8_t idx[32];
        for (uint32_t b = 0; b < head_dim / 32; ++b) {
            const float s = fp16_to_fp32(in[b].sigma_fp16);
            unpack_32x3bits(in[b].packed3, idx);
            float* dst = r_out + b * 32;
            for (int i = 0; i < 32; ++i) dst[i] = s * kLloydMax3_F32[idx[i]];
        }
        return;
    }

    // MOKSHA_KV_TURBO3
    const auto* bytes = static_cast<const uint8_t*>(src);
    float sigma = 0.0f;
    std::memcpy(&sigma, bytes, sizeof(float));
    const uint8_t* p3 = bytes + sizeof(float);
    uint8_t idx[32];
    for (uint32_t b = 0; b < head_dim / 32; ++b) {
        unpack_32x3bits(p3 + b * 12, idx);
        float* dst = r_out + b * 32;
        for (int i = 0; i < 32; ++i) dst[i] = sigma * kLloydMax3_F32[idx[i]];
    }
}

float dot_rotated_q_key(moksha_kv_mode_t mode, const float* q_rot_f32,
                        const block_q8_0* q_rot_q8, const void* k_compressed,
                        uint32_t head_dim) noexcept {
    if (mode == MOKSHA_KV_FP16 || (head_dim % 32 != 0)) {
        const auto* kh = static_cast<const uint16_t*>(k_compressed);
#if defined(__x86_64__) || defined(_M_X64)
        if (detect_cpu_features().has_avx2 && detect_cpu_features().has_f16c) {
            return avx2_dot_fp16(q_rot_f32, kh, head_dim);
        }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(_MSC_VER)
        return neon_dot_fp16(q_rot_f32, kh, head_dim);
#endif
        float sum = 0.0f;
        for (uint32_t i = 0; i < head_dim; ++i) sum += q_rot_f32[i] * fp16_to_fp32(kh[i]);
        return sum;
    }

#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_features().has_avx2) {
        if (q_rot_q8 && mode == MOKSHA_KV_ROTO4) {
            return avx2_dot_roto4(q_rot_q8, static_cast<const BlockRoto4*>(k_compressed), head_dim / 32);
        }
        if (q_rot_q8 && mode == MOKSHA_KV_TURBO4) {
            return avx2_dot_turbo4(q_rot_q8, static_cast<const uint8_t*>(k_compressed), head_dim / 32);
        }
        if (q_rot_q8 && mode == MOKSHA_KV_ROTO3) {
            return avx2_dot_roto3(q_rot_q8, static_cast<const BlockRoto3*>(k_compressed), head_dim / 32);
        }
        if (mode == MOKSHA_KV_TURBO3) {
            return avx2_dot_turbo3(q_rot_f32, static_cast<const uint8_t*>(k_compressed), head_dim);
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (q_rot_q8 && mode == MOKSHA_KV_ROTO4) {
        return neon_dot_roto4(q_rot_q8, static_cast<const BlockRoto4*>(k_compressed), head_dim / 32);
    }
    if (q_rot_q8 && mode == MOKSHA_KV_TURBO4) {
        return neon_dot_turbo4(q_rot_q8, static_cast<const uint8_t*>(k_compressed), head_dim / 32);
    }
#endif

    if (mode == MOKSHA_KV_TURBO3) {
        const auto* bytes = static_cast<const uint8_t*>(k_compressed);
        float sigma = 0.0f;
        std::memcpy(&sigma, bytes, sizeof(float));
        const uint8_t* p3 = bytes + sizeof(float);
        uint16_t r_norm_h = 0;
        std::memcpy(&r_norm_h, p3 + (head_dim * 3) / 8, sizeof(uint16_t));
        const float r_norm = fp16_to_fp32(r_norm_h);
        const uint8_t* signs = p3 + (head_dim * 3) / 8 + sizeof(uint16_t);

        uint8_t idx[32];
        float mse_dot = 0.0f;
        float qjl_dot = 0.0f;
        for (uint32_t b = 0; b < head_dim / 32; ++b) {
            unpack_32x3bits(p3 + b * 12, idx);
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t gi = b * 32 + j;
                mse_dot += q_rot_f32[gi] * kLloydMax3_F32[idx[j]];
                const float sgn = ((signs[gi >> 3] >> (gi & 7u)) & 1u) ? +1.0f : -1.0f;
                qjl_dot += q_rot_f32[gi] * sgn;
            }
        }
        constexpr float kSqrtPiOver2 = 1.253314137f;
        const float qjl_term = (r_norm > 0.0f)
                                   ? (kSqrtPiOver2 * (r_norm / std::sqrt(static_cast<float>(head_dim))) * qjl_dot)
                                   : 0.0f;
        return sigma * mse_dot + qjl_term;
    }

    MOKSHA_ASSERT(head_dim <= 1024, "head_dim exceeds 1024 in dot_rotated_q_key");
    float tmp[1024];
    decode_rotated_kv(mode, k_compressed, head_dim, tmp);
    float sum = 0.0f;
    for (uint32_t i = 0; i < head_dim; ++i) sum += q_rot_f32[i] * tmp[i];
    return sum;
}

void madd_rotated_value(moksha_kv_mode_t mode, float weight, const void* v_compressed,
                        uint32_t head_dim, float* acc_rot) noexcept {
    if (mode == MOKSHA_KV_FP16 || (head_dim % 32 != 0)) {
        const auto* vh = static_cast<const uint16_t*>(v_compressed);
#if defined(__x86_64__) || defined(_M_X64)
        if (detect_cpu_features().has_avx2 && detect_cpu_features().has_f16c) {
            avx2_madd_fp16(weight, vh, head_dim, acc_rot);
            return;
        }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(_MSC_VER)
        neon_madd_fp16(weight, vh, head_dim, acc_rot);
        return;
#endif
        for (uint32_t i = 0; i < head_dim; ++i) acc_rot[i] += weight * fp16_to_fp32(vh[i]);
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_features().has_avx2) {
        if (mode == MOKSHA_KV_ROTO4) {
            avx2_madd_roto4(weight, static_cast<const BlockRoto4*>(v_compressed), head_dim / 32, acc_rot);
            return;
        }
        if (mode == MOKSHA_KV_TURBO4) {
            avx2_madd_turbo4(weight, static_cast<const uint8_t*>(v_compressed), head_dim / 32, acc_rot);
            return;
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (mode == MOKSHA_KV_ROTO4) {
        const auto* v_r4    = static_cast<const BlockRoto4*>(v_compressed);
        const int8x16_t lut = vld1q_s8(kLloydMax4_S8);
        for (uint32_t b = 0; b < head_dim / 32; ++b) {
            neon_madd_lloyd4_block32(weight * fp16_to_fp32(v_r4[b].sigma_fp16) * kLloydMax4_S8Scale,
                                     v_r4[b].nibbles, acc_rot + b * 32, lut);
        }
        return;
    }
    if (mode == MOKSHA_KV_TURBO4) {
        const auto* bytes = static_cast<const uint8_t*>(v_compressed);
        uint16_t sig_h = 0;
        std::memcpy(&sig_h, bytes, sizeof(uint16_t));
        const float ws_s8   = weight * fp16_to_fp32(sig_h) * kLloydMax4_S8Scale;
        const uint8_t* nib  = bytes + sizeof(uint16_t);
        const int8x16_t lut = vld1q_s8(kLloydMax4_S8);
        for (uint32_t b = 0; b < head_dim / 32; ++b) {
            neon_madd_lloyd4_block32(ws_s8, nib + b * 16, acc_rot + b * 32, lut);
        }
        return;
    }
#endif
    MOKSHA_ASSERT(head_dim <= 1024, "head_dim exceeds 1024 in madd_rotated_value");
    float tmp[1024];
    decode_rotated_kv(mode, v_compressed, head_dim, tmp);
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_features().has_avx2) {
        avx2_madd_f32(weight, tmp, head_dim, acc_rot);
        return;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    neon_madd_f32(weight, tmp, head_dim, acc_rot);
    return;
#endif
    for (uint32_t i = 0; i < head_dim; ++i) {
        acc_rot[i] += weight * tmp[i];
    }
}

} // namespace moksha
