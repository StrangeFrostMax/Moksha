#ifndef MOKSHA_KV_TURBO_ROTO_H
#define MOKSHA_KV_TURBO_ROTO_H

#include "include/moksha.h"
#include "src/core/types.h"

namespace moksha {

// ============================================================================
// SIMD-Vectorized TurboQuant (turbo3) + Roto4 (roto4 / roto3) KV Compression
//   - Seeded Sign-Flip S + Block-Diagonal Orthogonal FWHT H: R = (1/sqrt(c)) H S
//   - Non-commuting exact inverse: R^-1 = S (1/sqrt(c)) H
//   - Unit-variance Gaussian N(0,1) Lloyd-Max codebooks + block-RMS sigma
//   - Rotated-domain attention: <q, k> = <R q, R k>, accumulate sum_t p_t (R v_t),
//     and unrotate R^-1 ONCE per head output!
// ============================================================================

inline constexpr float kLloydMax3_F32[8] = {
    -2.15195f, -1.34391f, -0.75601f, -0.24509f,
    +0.24509f, +0.75601f, +1.34391f, +2.15195f
};
inline constexpr int8_t kLloydMax3_S8[16] = {
    -127, -79, -45, -14, +14, +45, +79, +127,
    0, 0, 0, 0, 0, 0, 0, 0
};
inline constexpr float kLloydMax3_S8Scale = 2.15195f / 127.0f;

inline constexpr float kLloydMax4_F32[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3881f, -0.1284f,
    +0.1284f, +0.3881f, +0.6568f, +0.9423f, +1.2562f, +1.6180f, +2.0690f, +2.7326f
};
inline constexpr int8_t kLloydMax4_S8[16] = {
    -127, -96, -75, -58, -44, -31, -18, -6,
    +6,   +18, +31, +44, +58, +75, +96, +127
};
inline constexpr float kLloydMax4_S8Scale = 2.7326f / 127.0f;

#pragma pack(push, 1)
struct BlockRoto4 {           // 18 bytes per 32 dims -> 3.56x vs FP16 (64 B)
    uint16_t sigma_fp16;
    uint8_t  nibbles[16];     // low nibble: [0..15], high nibble: [16..31]
};
static_assert(sizeof(BlockRoto4) == 18, "BlockRoto4 size mismatch");

struct BlockRoto3 {           // 14 bytes per 32 dims -> 4.57x vs FP16 (64 B)
    uint16_t sigma_fp16;
    uint8_t  packed3[12];     // 32 x 3-bit indices = 96 bits = 12 bytes
};
static_assert(sizeof(BlockRoto3) == 14, "BlockRoto3 size mismatch");
#pragma pack(pop)

// Byte stride per Key / Value head vector for a given mode (head_dim must be multiple of 32 for compressed modes)
size_t kv_vec_bytes(moksha_kv_mode_t mode, uint32_t head_dim) noexcept;
size_t kv_val_vec_bytes(moksha_kv_mode_t mode, uint32_t head_dim) noexcept;

uint64_t make_kv_head_seed(uint32_t layer, uint32_t kv_head) noexcept;

// Forward orthogonal transform: out = R * x = (1/sqrt(c)) * H * S * x
void turbo_rotate(const float* x, float* out, uint32_t dim, uint64_t seed) noexcept;

// Exact inverse orthogonal transform: out = R^-1 * y = S * (1/sqrt(c)) * H * y
void turbo_unrotate(const float* y, float* out, uint32_t dim, uint64_t seed) noexcept;

// Compress an ALREADY-ROTATED head vector r_vec[head_dim] into dst
void encode_rotated_kv(moksha_kv_mode_t mode, const float* r_vec, uint32_t head_dim,
                       void* dst, bool is_key_for_qjl = false) noexcept;

// Decompress a rotated head vector back into r_out[head_dim] (remain in rotated domain!)
void decode_rotated_kv(moksha_kv_mode_t mode, const void* src, uint32_t head_dim,
                       float* r_out) noexcept;

// Fast SIMD dot product <q_rot, k_rot_compressed> directly on compressed bytes!
float dot_rotated_q_key(moksha_kv_mode_t mode, const float* q_rot_f32,
                        const block_q8_0* q_rot_q8, const void* k_compressed,
                        uint32_t head_dim) noexcept;

// Fast SIMD weighted value accumulation: acc_rot[i] += weight * v_rot_compressed[i]
void madd_rotated_value(moksha_kv_mode_t mode, float weight, const void* v_compressed,
                        uint32_t head_dim, float* acc_rot) noexcept;

} // namespace moksha

#endif // MOKSHA_KV_TURBO_ROTO_H
