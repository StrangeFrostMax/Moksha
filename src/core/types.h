#ifndef MOKSHA_CORE_TYPES_H
#define MOKSHA_CORE_TYPES_H

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER)
#define MOKSHA_ALIGN64 alignas(64)
#define MOKSHA_RESTRICT __restrict
#define MOKSHA_FORCE_INLINE __forceinline
#else
#define MOKSHA_ALIGN64 alignas(64)
#define MOKSHA_RESTRICT __restrict__
#define MOKSHA_FORCE_INLINE inline __attribute__((always_inline))
#endif

#define MOKSHA_ASSERT(cond, msg)                                                                   \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[MOKSHA FATAL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace moksha {

constexpr size_t kCacheLine  = 64;
constexpr size_t kSectorSize = 4096;
constexpr size_t QK4_0       = 32;
constexpr size_t QK8_0       = 32;
constexpr size_t QK4_NL      = 32;
constexpr size_t QK_K        = 256;

MOKSHA_FORCE_INLINE constexpr size_t align_up(size_t val, size_t alignment) noexcept {
    return (val + alignment - 1) & ~(alignment - 1);
}

MOKSHA_FORCE_INLINE constexpr uint64_t align_up_u64(uint64_t val, uint64_t alignment) noexcept {
    return (val + alignment - 1) & ~(alignment - 1);
}

// ============================================================================
// Exact GGUF Tensor Element Types (ggml_type binary ABI)
// ============================================================================
enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    IQ1_M   = 29,
    BF16    = 30,
    TQ1_0   = 34,
    TQ2_0   = 35,
    Q1_0    = 41,
    Q2_0    = 42,
    PQ2_0   = 142,
    PTQ1_0  = 143,
    PQ1_0   = 144,
    COUNT   = 145
};

// ============================================================================
// Bit-Exact IEEE-754 FP16 <-> FP32 & BF16 <-> FP32 Converters
// ============================================================================
MOKSHA_FORCE_INLINE float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t w = static_cast<uint32_t>(h) << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    constexpr uint32_t exp_offset = 0xE0u << 23;
    uint32_t exp_scale_bits = 0x7800000u;
    float exp_scale;
    std::memcpy(&exp_scale, &exp_scale_bits, sizeof(float));
    uint32_t norm_bits = (two_w >> 4) + exp_offset;
    float norm_val;
    std::memcpy(&norm_val, &norm_bits, sizeof(float));
    norm_val *= exp_scale;

    constexpr uint32_t magic_mask = 126u << 23;
    constexpr float magic_bias = 0.5f;
    uint32_t denorm_bits = (two_w >> 17) | magic_mask;
    float denorm_val;
    std::memcpy(&denorm_val, &denorm_bits, sizeof(float));
    denorm_val -= magic_bias;

    constexpr uint32_t denorm_cutoff = 1u << 27;
    uint32_t res_bits;
    if (two_w < denorm_cutoff) {
        std::memcpy(&res_bits, &denorm_val, sizeof(uint32_t));
    } else {
        std::memcpy(&res_bits, &norm_val, sizeof(uint32_t));
    }
    res_bits |= sign;
    float result;
    std::memcpy(&result, &res_bits, sizeof(float));
    return result;
}

MOKSHA_FORCE_INLINE uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(uint32_t));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax   = x & 0x7FFFFFFFu;
    if (ax >= 0x47800000u) {
        if (ax > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                        // Inf
    }
    if (ax < 0x38800000u) {
        if (ax < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp       = ax >> 23;
        const uint32_t mant      = 0x00800000u | (ax & 0x007FFFFFu);
        const uint32_t shift     = 126u - exp; // Strictly in [14, 24] (< 32)
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t half_m    = (mant + round_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | half_m);
    }
    const uint32_t round_bias = 0xC8000FFFu + ((ax >> 13) & 1u);
    return static_cast<uint16_t>(sign | ((ax + round_bias) >> 13));
}

MOKSHA_FORCE_INLINE float bf16_to_fp32(uint16_t b) noexcept {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

// ============================================================================
// Packed Binary Quantized Block Structs (Compile-Time Size Verified)
// ============================================================================
#pragma pack(push, 1)

struct block_q4_0 {
    uint16_t d;             // FP16 delta
    uint8_t  qs[QK4_0 / 2]; // 32 nibbles: low nibble -> [0..15], high -> [16..31]
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 ABI mismatch");

struct block_q4_1 {
    uint16_t d;             // FP16 delta
    uint16_t m;             // FP16 min
    uint8_t  qs[QK4_0 / 2]; // 32 unsigned 4-bit nibbles
};
static_assert(sizeof(block_q4_1) == 20, "block_q4_1 ABI mismatch");

struct block_q5_0 {
    uint16_t d;             // FP16 delta
    uint8_t  qh[4];         // 32 5th-bits packed in 4 bytes
    uint8_t  qs[QK4_0 / 2]; // 32 low 4-bit nibbles
};
static_assert(sizeof(block_q5_0) == 22, "block_q5_0 ABI mismatch");

struct block_q5_1 {
    uint16_t d;             // FP16 delta
    uint16_t m;             // FP16 min
    uint8_t  qh[4];         // 32 5th-bits packed in 4 bytes
    uint8_t  qs[QK4_0 / 2]; // 32 low 4-bit nibbles
};
static_assert(sizeof(block_q5_1) == 24, "block_q5_1 ABI mismatch");

struct block_q8_0 {
    uint16_t d;        // FP16 delta
    int8_t   qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 ABI mismatch");

// IQ (imatrix) quants - layouts match ggml-common.h (QK_K=256)
struct block_iq2_xxs {
    uint16_t d;
    uint16_t qs[QK_K/8];
};
static_assert(sizeof(block_iq2_xxs) == 2 + QK_K/8*2, "block_iq2_xxs ABI mismatch");

struct block_iq2_xs {
    uint16_t d;
    uint16_t qs[QK_K/8];
    uint8_t  scales[QK_K/32];
};
static_assert(sizeof(block_iq2_xs) == 2 + QK_K/8*2 + QK_K/32, "block_iq2_xs ABI mismatch");

struct block_iq2_s {
    uint16_t d;
    uint8_t  qs[QK_K/4];
    uint8_t  qh[QK_K/32];
    uint8_t  scales[QK_K/32];
};
static_assert(sizeof(block_iq2_s) == 2 + QK_K/4 + QK_K/32 + QK_K/32, "block_iq2_s ABI mismatch");

struct block_iq3_xxs {
    uint16_t d;
    uint8_t  qs[3*QK_K/8];
};
static_assert(sizeof(block_iq3_xxs) == 2 + 3*QK_K/8, "block_iq3_xxs ABI mismatch");

struct block_iq3_s {
    uint16_t d;
    uint8_t  qs[QK_K/4];
    uint8_t  qh[QK_K/32];
    uint8_t  signs[QK_K/8];
    uint8_t  scales[QK_K/64];
};
static_assert(sizeof(block_iq3_s) == 2 + QK_K/4 + QK_K/32 + QK_K/8 + QK_K/64, "block_iq3_s ABI mismatch");

struct block_iq1_s {
    uint16_t d;
    uint8_t  qs[QK_K/8];
    uint16_t qh[QK_K/32];
};
static_assert(sizeof(block_iq1_s) == 2 + QK_K/8 + QK_K/32*2, "block_iq1_s ABI mismatch");

struct block_iq1_m {
    uint8_t  qs[QK_K/8];
    uint8_t  qh[QK_K/16];
    uint8_t  scales[QK_K/32];
};
static_assert(sizeof(block_iq1_m) == QK_K/8 + QK_K/16 + QK_K/32, "block_iq1_m ABI mismatch");

struct block_iq4_nl {
    uint16_t d;              // FP16 scale
    uint8_t  qs[QK4_NL / 2]; // 4-bit indices into kvalues_iq4nl[16]
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl ABI mismatch");

struct block_iq4_xs {
    uint16_t d;                 // FP16 super-block scale
    uint16_t scales_h;          // High 2 bits of 8 6-bit sub-block scales
    uint8_t  scales_l[QK_K/64]; // Low 4 bits of 8 6-bit sub-block scales
    uint8_t  qs[QK_K / 2];      // 256 4-bit indices into kValuesIQ4NL[16]
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs ABI mismatch");

struct block_tq1_0 {
    uint8_t  qs[(QK_K - 4 * QK_K / 64) / 5]; // 48 bytes: 240 base-3 trits (5 per byte)
    uint8_t  qh[QK_K / 64];                  // 4 bytes: 16 base-3 trits (4 per byte)
    uint16_t d;                              // FP16 scale
};
static_assert(sizeof(block_tq1_0) == 54, "block_tq1_0 ABI mismatch");

struct block_tq2_0 {
    uint8_t  qs[QK_K / 4]; // 64 bytes: 256 2-bit trits ({0,1,2} -> {-1,0,+1})
    uint16_t d;            // FP16 scale
};
static_assert(sizeof(block_tq2_0) == 66, "block_tq2_0 ABI mismatch");

// PrismML Bonsai 1 / 2 / 2.5 & upstream 1-bit / 2-bit / group-128 ternary codecs
struct block_q1_0 {
    uint16_t d;      // FP16 scale (group 128)
    uint8_t  qs[16]; // 128 1-bit signs (LSB first: 0 -> -d, 1 -> +d)
};
static_assert(sizeof(block_q1_0) == 18, "block_q1_0 ABI mismatch");

struct block_pq1_0 {
    uint16_t d;     // FP16 scale (group 64)
    uint8_t  qs[8]; // 64 1-bit signs (LSB first: 0 -> -d, 1 -> +d)
};
static_assert(sizeof(block_pq1_0) == 10, "block_pq1_0 ABI mismatch");

struct block_q2_0 {
    uint16_t d;      // FP16 scale (group 64)
    uint8_t  qs[16]; // 64 2-bit codes (LSB-first 2b: {0,1,2,3} -> {-1,0,+1,+2} * d)
};
static_assert(sizeof(block_q2_0) == 18, "block_q2_0 ABI mismatch");

struct block_pq2_0 {
    uint16_t d;      // FP16 scale (group 128)
    uint8_t  qs[32]; // 128 2-bit codes (LSB-first 2b: {0,1,2,3} -> {-1,0,+1,+2} * d)
};
static_assert(sizeof(block_pq2_0) == 34, "block_pq2_0 ABI mismatch");

struct block_ptq1_0 {
    uint8_t  qs[24]; // 120 base-3 trits (stages 16x5 + 8x5)
    uint8_t  qh[2];  // 8 base-3 trits (2x4)
    uint16_t d;      // Trailing FP16 scale (group 128)
};
static_assert(sizeof(block_ptq1_0) == 28, "block_ptq1_0 ABI mismatch");

struct block_q2_K {
    uint8_t  scales[QK_K / 16]; // 16 bytes: scales & mins quantized to 4 bits
    uint8_t  qs[QK_K / 4];      // 64 bytes: 2-bit quants
    uint16_t d;                 // FP16 super-block scale
    uint16_t dmin;              // FP16 super-block min
};
static_assert(sizeof(block_q2_K) == 84, "block_q2_K ABI mismatch");

struct block_q3_K {
    uint8_t  hmask[QK_K / 8]; // 32 bytes: high bit of 3-bit quants
    uint8_t  qs[QK_K / 4];    // 64 bytes: low 2 bits
    uint8_t  scales[12];      // 12 bytes: 16 6-bit scales
    uint16_t d;               // FP16 super-block scale
};
static_assert(sizeof(block_q3_K) == 110, "block_q3_K ABI mismatch");

struct block_q4_K {
    uint16_t d;                // FP16 super-block scale
    uint16_t dmin;             // FP16 super-block min
    uint8_t  scales[12];       // 12 bytes: 8 scales + 8 mins packed in 6 bits
    uint8_t  qs[QK_K / 2];     // 128 bytes: 4-bit quants
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K ABI mismatch");

struct block_q5_K {
    uint16_t d;                // FP16 super-block scale
    uint16_t dmin;             // FP16 super-block min
    uint8_t  scales[12];       // 12 bytes: 6-bit scales & mins
    uint8_t  qh[QK_K / 8];     // 32 bytes: 5th bit
    uint8_t  qs[QK_K / 2];     // 128 bytes: low 4 bits
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K ABI mismatch");

struct block_q6_K {
    uint8_t  ql[QK_K / 2];     // 128 bytes: lower 4 bits
    uint8_t  qh[QK_K / 4];     // 64 bytes: upper 2 bits
    int8_t   scales[QK_K / 16];// 16 bytes: signed 8-bit scales
    uint16_t d;                // FP16 super-block scale
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K ABI mismatch");

struct block_q8_K {
    float   d;                 // FP32 delta
    int8_t  qs[QK_K];          // 256 signed INT8 quants
    int16_t bsums[QK_K / 16];  // Sum of quants in groups of 16 (zero-point cancellation!)
};
static_assert(sizeof(block_q8_K) == 292, "block_q8_K ABI mismatch");

#pragma pack(pop)

// Official IQ4_NL non-linear codebook (16 int8 centroids)
inline constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Block size & byte helpers for any GgmlType
inline constexpr size_t ggml_blck_size(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:   return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::IQ4_NL: return 32;
        case GgmlType::Q2_0:
        case GgmlType::PQ1_0:  return 64;
        case GgmlType::Q1_0:
        case GgmlType::PQ2_0:
        case GgmlType::PTQ1_0: return 128;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ1_S:
        case GgmlType::IQ1_M:
        case GgmlType::TQ1_0:
        case GgmlType::TQ2_0:  return 256;
        default:               return 0;
    }
}

inline constexpr size_t ggml_type_size(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:    return 4;
        case GgmlType::F16:
        case GgmlType::BF16:   return 2;
        case GgmlType::Q4_0:   return sizeof(block_q4_0);
        case GgmlType::Q4_1:   return sizeof(block_q4_1);
        case GgmlType::Q5_0:   return sizeof(block_q5_0);
        case GgmlType::Q5_1:   return sizeof(block_q5_1);
        case GgmlType::Q8_0:   return sizeof(block_q8_0);
        case GgmlType::IQ2_XXS: return sizeof(block_iq2_xxs);
        case GgmlType::IQ2_XS:  return sizeof(block_iq2_xs);
        case GgmlType::IQ2_S:   return sizeof(block_iq2_s);
        case GgmlType::IQ3_XXS: return sizeof(block_iq3_xxs);
        case GgmlType::IQ3_S:   return sizeof(block_iq3_s);
        case GgmlType::IQ1_S:   return sizeof(block_iq1_s);
        case GgmlType::IQ1_M:   return sizeof(block_iq1_m);
        case GgmlType::IQ4_NL:  return sizeof(block_iq4_nl);
        case GgmlType::IQ4_XS:  return sizeof(block_iq4_xs);
        case GgmlType::Q2_K:   return sizeof(block_q2_K);
        case GgmlType::Q3_K:   return sizeof(block_q3_K);
        case GgmlType::Q4_K:   return sizeof(block_q4_K);
        case GgmlType::Q5_K:   return sizeof(block_q5_K);
        case GgmlType::Q6_K:   return sizeof(block_q6_K);
        case GgmlType::Q8_K:   return sizeof(block_q8_K);
        case GgmlType::TQ1_0:  return sizeof(block_tq1_0);
        case GgmlType::TQ2_0:  return sizeof(block_tq2_0);
        case GgmlType::Q1_0:   return sizeof(block_q1_0);
        case GgmlType::Q2_0:   return sizeof(block_q2_0);
        case GgmlType::PQ2_0:  return sizeof(block_pq2_0);
        case GgmlType::PTQ1_0: return sizeof(block_ptq1_0);
        case GgmlType::PQ1_0:  return sizeof(block_pq1_0);
        default:               return 0;
    }
}

inline constexpr bool ggml_uses_q8_K(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ1_S:
        case GgmlType::IQ1_M:
        case GgmlType::TQ1_0:
        case GgmlType::TQ2_0:
            return true;
        default:
            return false;
    }
}

inline constexpr bool ggml_uses_q8_0(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::IQ4_NL:
        case GgmlType::Q1_0:
        case GgmlType::Q2_0:
        case GgmlType::PQ2_0:
        case GgmlType::PTQ1_0:
        case GgmlType::PQ1_0:
            return true;
        default:
            return false;
    }
}

inline constexpr size_t ggml_row_bytes(GgmlType t, size_t n_elems) noexcept {
    const size_t bs = ggml_blck_size(t);
    return bs ? (n_elems / bs) * ggml_type_size(t) : 0;
}

// ============================================================================
// Deterministic SplitMix64 PRNG & FNV-1a 64-bit Hash
// ============================================================================
struct SplitMix64 {
    uint64_t state;
    constexpr explicit SplitMix64(uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept : state(seed) {}

    MOKSHA_FORCE_INLINE uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    MOKSHA_FORCE_INLINE float next_f32_01() noexcept {
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
};

MOKSHA_FORCE_INLINE constexpr uint64_t fnv1a_64(const void* data, size_t len,
                                                uint64_t basis = 0xCBF29CE484222325ULL) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint64_t h = basis;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

MOKSHA_FORCE_INLINE uint64_t fnv1a_str(const char* s) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    while (*s) {
        h ^= static_cast<uint8_t>(*s++);
        h *= 0x100000001B3ULL;
    }
    return h;
}

} // namespace moksha

#endif // MOKSHA_CORE_TYPES_H
