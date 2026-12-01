#include "src/kv/turbo_roto_kv.h"
#include "src/core/topology.h"
#include <cmath>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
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

void fwht_pow2_inplace(float* buf, uint32_t c) noexcept {
    if (c <= 1) return;
    for (uint32_t len = 1; len < c; len <<= 1) {
        const uint32_t step = len << 1;
        for (uint32_t i = 0; i < c; i += step) {
            for (uint32_t j = 0; j < len; ++j) {
                const float u     = buf[i + j];
                const float v     = buf[i + len + j];
                buf[i + j]        = u + v;
                buf[i + len + j]  = u - v;
            }
        }
    }
    const float norm = 1.0f / std::sqrt(static_cast<float>(c));
    for (uint32_t i = 0; i < c; ++i) buf[i] *= norm;
}

void apply_seeded_signs(float* buf, uint32_t dim, uint64_t seed) noexcept {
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
#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_KV_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define MOKSHA_KV_AVX2
#endif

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
#endif

} // namespace

// Turbo3 layout per head_dim (multiple of 32):
//   [float sigma_head (4 B)] + [packed 3-bit centroids (head_dim * 3 / 8 B)]
//   + [uint16_t qjl_res_norm_fp16 (2 B)] + [1-bit QJL sign residual (head_dim / 8 B)]
//   At head_dim = 256: 4 + 96 + 2 + 32 = 134 B (or 100 B MSE-only; 134 B with QJL inner-product fix!)
size_t kv_vec_bytes(moksha_kv_mode_t mode, uint32_t head_dim) noexcept {
    switch (mode) {
        case MOKSHA_KV_FP16:   return static_cast<size_t>(head_dim) * sizeof(uint16_t);
        case MOKSHA_KV_ROTO4:  return (head_dim / 32) * sizeof(BlockRoto4);
        case MOKSHA_KV_ROTO3:  return (head_dim / 32) * sizeof(BlockRoto3);
        case MOKSHA_KV_TURBO3: return sizeof(float) + (head_dim * 3) / 8 + sizeof(uint16_t) + (head_dim / 8);
        default:               return static_cast<size_t>(head_dim) * sizeof(uint16_t);
    }
}

uint64_t make_kv_head_seed(uint32_t layer, uint32_t kv_head) noexcept {
    uint64_t x = 0x545552424F524F54ULL ^ (static_cast<uint64_t>(layer) << 24) ^ kv_head;
    SplitMix64 rng(x);
    return rng.next_u64();
}

void turbo_rotate(const float* x, float* out, uint32_t dim, uint64_t seed) noexcept {
    if (x != out) std::memcpy(out, x, dim * sizeof(float));
    // Step 1: S (seeded diagonal sign flips)
    apply_seeded_signs(out, dim, seed);
    // Step 2: Block-diagonal normalized FWHT (handles arbitrary dim safely!)
    uint32_t off = 0;
    while (off < dim) {
        const uint32_t c = largest_pow2_le(dim - off);
        fwht_pow2_inplace(out + off, c);
        off += c;
    }
}

void turbo_unrotate(const float* y, float* out, uint32_t dim, uint64_t seed) noexcept {
    if (y != out) std::memcpy(out, y, dim * sizeof(float));
    // Step 1: H / sqrt(c) FIRST (because R^-1 = S H^-1 = S (H / sqrt(c)) != H S!)
    uint32_t off = 0;
    while (off < dim) {
        const uint32_t c = largest_pow2_le(dim - off);
        fwht_pow2_inplace(out + off, c);
        off += c;
    }
    // Step 2: S (seeded diagonal sign flips) SECOND
    apply_seeded_signs(out, dim, seed);
}

void encode_rotated_kv(moksha_kv_mode_t mode, const float* r_vec, uint32_t head_dim,
                       void* dst, bool is_key_for_qjl) noexcept {
    if (mode == MOKSHA_KV_FP16 || (head_dim % 32 != 0)) {
        auto* out = static_cast<uint16_t*>(dst);
        for (uint32_t i = 0; i < head_dim; ++i) out[i] = fp32_to_fp16(r_vec[i]);
        return;
    }

    if (mode == MOKSHA_KV_ROTO4) {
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

    // MOKSHA_KV_TURBO3: per-head float sigma + 3-bit Lloyd-Max + 1-bit QJL residual
    auto* bytes = static_cast<uint8_t*>(dst);
    float sq = 0.0f;
    for (uint32_t i = 0; i < head_dim; ++i) sq += r_vec[i] * r_vec[i];
    const float sigma = std::sqrt(sq / static_cast<float>(head_dim));
    std::memcpy(bytes, &sigma, sizeof(float));
    uint8_t* p3 = bytes + sizeof(float);

    const float inv_s = (sigma > 1e-12f) ? (1.0f / sigma) : 0.0f;
    uint8_t idx[32];
    float res_sq = 0.0f;
    uint8_t* qjl_signs = p3 + (head_dim * 3) / 8 + sizeof(uint16_t);
    std::memset(qjl_signs, 0, head_dim / 8);

    for (uint32_t b = 0; b < head_dim / 32; ++b) {
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t gi = b * 32 + j;
            const uint8_t c   = quant_lloyd3(r_vec[gi] * inv_s);
            idx[j]            = c;
            if (is_key_for_qjl) {
                const float err = r_vec[gi] - sigma * kLloydMax3_F32[c];
                res_sq += err * err;
                if (err >= 0.0f) {
                    qjl_signs[gi >> 3] |= static_cast<uint8_t>(1u << (gi & 7u));
                }
            }
        }
        pack_32x3bits(idx, p3 + b * 12);
    }

    const uint16_t res_norm_h = is_key_for_qjl ? fp32_to_fp16(std::sqrt(res_sq)) : static_cast<uint16_t>(0);
    std::memcpy(p3 + (head_dim * 3) / 8, &res_norm_h, sizeof(uint16_t));
}

void decode_rotated_kv(moksha_kv_mode_t mode, const void* src, uint32_t head_dim,
                       float* r_out) noexcept {
    if (mode == MOKSHA_KV_FP16 || (head_dim % 32 != 0)) {
        const auto* in = static_cast<const uint16_t*>(src);
        for (uint32_t i = 0; i < head_dim; ++i) r_out[i] = fp16_to_fp32(in[i]);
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
        float sum = 0.0f;
        for (uint32_t i = 0; i < head_dim; ++i) sum += q_rot_f32[i] * fp16_to_fp32(kh[i]);
        return sum;
    }

#if defined(__x86_64__) || defined(_M_X64)
    if (q_rot_q8 && detect_cpu_features().has_avx2) {
        if (mode == MOKSHA_KV_ROTO4) {
            return avx2_dot_roto4(q_rot_q8, static_cast<const BlockRoto4*>(k_compressed), head_dim / 32);
        }
        if (mode == MOKSHA_KV_ROTO3) {
            return avx2_dot_roto3(q_rot_q8, static_cast<const BlockRoto3*>(k_compressed), head_dim / 32);
        }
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
        // Unbiased QJL inner-product residual correction: sqrt(pi / 2) / d * ||r||_2 * <q, sign(r)>
        constexpr float kSqrtPiOver2 = 1.253314137f;
        const float qjl_term = (r_norm > 0.0f)
                                   ? (kSqrtPiOver2 * (r_norm / static_cast<float>(head_dim)) * qjl_dot)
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
        for (uint32_t i = 0; i < head_dim; ++i) acc_rot[i] += weight * fp16_to_fp32(vh[i]);
        return;
    }
    MOKSHA_ASSERT(head_dim <= 1024, "head_dim exceeds 1024 in madd_rotated_value");
    float tmp[1024];
    decode_rotated_kv(mode, v_compressed, head_dim, tmp);
    for (uint32_t i = 0; i < head_dim; ++i) {
        acc_rot[i] += weight * tmp[i];
    }
}

} // namespace moksha
