#if defined(__aarch64__) || defined(_M_ARM64)

#include "src/kernels/dispatch.h"
#include <arm_neon.h>
#include <cmath>

namespace moksha {

void neon_rmsnorm(float* dst, const float* x, const float* weight, size_t d, float eps) noexcept {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        s0 = vfmaq_f32(s0, v0, v0);
        s1 = vfmaq_f32(s1, v1, v1);
    }
    float ss = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < d; ++i) ss += x[i] * x[i];

    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
    const float32x4_t vsc = vdupq_n_f32(scale);
    size_t j = 0;
    if (weight) {
        for (; j + 4 <= d; j += 4) {
            vst1q_f32(dst + j, vmulq_f32(vmulq_f32(vld1q_f32(x + j), vsc), vld1q_f32(weight + j)));
        }
        for (; j < d; ++j) dst[j] = x[j] * scale * weight[j];
    } else {
        for (; j + 4 <= d; j += 4) {
            vst1q_f32(dst + j, vmulq_f32(vld1q_f32(x + j), vsc));
        }
        for (; j < d; ++j) dst[j] = x[j] * scale;
    }
}

void neon_rope_inplace(float* qk, uint32_t n_heads, uint32_t head_dim, uint32_t pos,
                       float freq_base, bool neox_style) noexcept {
    get_scalar_kernels().rope_inplace(qk, n_heads, head_dim, pos, freq_base, neox_style);
}

} // namespace moksha

#endif // __aarch64__ || _M_ARM64
