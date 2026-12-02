#if defined(__aarch64__) || defined(_M_ARM64)

#include "src/kernels/dispatch.h"
#include <arm_neon.h>
#include <cmath>

namespace moksha {

void neon_rmsnorm(float* dst, const float* x, const float* weight, size_t d, float eps) noexcept {
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        sum0 = vfmaq_f32(sum0, v0, v0);
        sum1 = vfmaq_f32(sum1, v1, v1);
    }
    float ss = vaddvq_f32(vaddq_f32(sum0, sum1));
    for (; i < d; ++i) ss += x[i] * x[i];

    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
    const float32x4_t vs = vdupq_n_f32(scale);
    size_t j = 0;
    if (weight) {
        for (; j + 4 <= d; j += 4) {
            vst1q_f32(dst + j, vmulq_f32(vmulq_f32(vld1q_f32(x + j), vs), vld1q_f32(weight + j)));
        }
        for (; j < d; ++j) dst[j] = x[j] * scale * weight[j];
    } else {
        for (; j + 4 <= d; j += 4) {
            vst1q_f32(dst + j, vmulq_f32(vld1q_f32(x + j), vs));
        }
        for (; j < d; ++j) dst[j] = x[j] * scale;
    }
}

void neon_rope_inplace(float* qk, uint32_t n_heads, uint32_t head_dim, uint32_t rope_dim,
                       uint32_t pos, float freq_base, bool neox_style) noexcept {
    const uint32_t rdim = (rope_dim == 0 || rope_dim > head_dim) ? head_dim : (rope_dim & ~1u);
    if (rdim == 0) return;
    const uint32_t half = rdim / 2;
    if (half > 512) {
        get_scalar_kernels().rope_inplace(qk, n_heads, head_dim, rdim, pos, freq_base, neox_style);
        return;
    }
    alignas(16) float cos_tbl[512];
    alignas(16) float sin_tbl[512];
    const double step = std::pow(static_cast<double>(freq_base), -2.0 / static_cast<double>(rdim));
    double cur_freq   = 1.0;
    for (uint32_t i = 0; i < half; ++i) {
        const float angle = static_cast<float>(pos) * static_cast<float>(cur_freq);
        cur_freq *= step;
        cos_tbl[i] = std::cos(angle);
        sin_tbl[i] = std::sin(angle);
    }

    if (neox_style) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* v = qk + static_cast<size_t>(h) * head_dim;
            uint32_t i = 0;
            for (; i + 4 <= half; i += 4) {
                const float32x4_t v0 = vld1q_f32(v + i);
                const float32x4_t v1 = vld1q_f32(v + half + i);
                const float32x4_t c  = vld1q_f32(cos_tbl + i);
                const float32x4_t s  = vld1q_f32(sin_tbl + i);
                vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(v0, c), v1, s));
                vst1q_f32(v + half + i, vfmaq_f32(vmulq_f32(v1, c), v0, s));
            }
            for (; i < half; ++i) {
                const float v0 = v[i], v1 = v[half + i];
                v[i]        = v0 * cos_tbl[i] - v1 * sin_tbl[i];
                v[half + i] = v0 * sin_tbl[i] + v1 * cos_tbl[i];
            }
        }
    } else {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* v = qk + static_cast<size_t>(h) * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                const float v0 = v[2 * i], v1 = v[2 * i + 1];
                v[2 * i]     = v0 * cos_tbl[i] - v1 * sin_tbl[i];
                v[2 * i + 1] = v0 * sin_tbl[i] + v1 * cos_tbl[i];
            }
        }
    }
}

void neon_act_fused(ActKind kind, const float* gate, const float* up, float* out, size_t n,
                    float swiglu_limit) noexcept {
    if (kind == ActKind::RELU2) {
        const float* src = up ? up : gate;
        const float32x4_t z = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const float32x4_t r = vmaxq_f32(vld1q_f32(src + i), z);
            vst1q_f32(out + i, vmulq_f32(r, r));
        }
        for (; i < n; ++i) {
            const float r = (src[i] > 0.0f) ? src[i] : 0.0f;
            out[i] = r * r;
        }
        return;
    }
    if (kind == ActKind::SWIGLU || kind == ActKind::SWIGLU_OAI) {
        const bool is_oai       = (kind == ActKind::SWIGLU_OAI);
        const float lim         = (swiglu_limit > 0.0f) ? swiglu_limit : 7.0f;
        const float32x4_t v_hi  = vdupq_n_f32(lim);
        const float32x4_t v_lo  = vdupq_n_f32(-lim);
        const float32x4_t nbeta = vdupq_n_f32(is_oai ? -1.702f : -1.0f);
        const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
        const float32x4_t ln2   = vdupq_n_f32(0.6931471805599453f);
        const float32x4_t one   = vdupq_n_f32(1.0f);
        const float32x4_t lo    = vdupq_n_f32(-87.336544f);
        const float32x4_t hi    = vdupq_n_f32(88.722839f);
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            float32x4_t g = vld1q_f32(gate + i);
            float32x4_t u = vld1q_f32(up + i);
            if (is_oai) {
                g = vminq_f32(g, v_hi);
                u = vaddq_f32(vminq_f32(vmaxq_f32(u, v_lo), v_hi), one);
            }
            float32x4_t x        = vminq_f32(vmaxq_f32(vmulq_f32(g, nbeta), lo), hi);
            const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
            const float32x4_t r  = vfmsq_f32(x, fx, ln2);
            float32x4_t p        = vdupq_n_f32(1.3888889e-3f);
            p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
            p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
            p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
            p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
            p = vfmaq_f32(one, p, r);
            p = vfmaq_f32(one, p, r);
            const int32x4_t emm       = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(fx), vdupq_n_s32(127)), 23);
            const float32x4_t exp_neg = vmulq_f32(p, vreinterpretq_f32_s32(emm));
            const float32x4_t silu    = vdivq_f32(g, vaddq_f32(one, exp_neg));
            vst1q_f32(out + i, vmulq_f32(silu, u));
        }
        for (; i < n; ++i) {
            if (is_oai) {
                const float g = (gate[i] > lim) ? lim : gate[i];
                const float u = (up[i] > lim) ? lim : ((up[i] < -lim) ? -lim : up[i]);
                out[i] = (g / (1.0f + std::exp(-1.702f * g))) * (u + 1.0f);
            } else {
                const float g = gate[i];
                out[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
        }
        return;
    }
    get_scalar_kernels().act_fused(kind, gate, up, out, n, swiglu_limit);
}

void neon_fused_gate_up(const KernelTable& kt, GgmlType gate_t, const void* w_gate,
                        GgmlType up_t, const void* w_up,
                        const float* x_f32, const block_q8_K* x_q8k, const block_q8_0* x_q80,
                        ActKind act, float* hidden_out, size_t ffn_dim, size_t n_embd,
                        uint64_t x_zero_mask, bool is_cold_stream) noexcept {
    const size_t gate_rb = w_gate ? ggml_row_bytes(gate_t, n_embd) : 0;
    const size_t up_rb   = ggml_row_bytes(up_t, n_embd);
    const auto* g_ptr    = static_cast<const uint8_t*>(w_gate);
    const auto* u_ptr    = static_cast<const uint8_t*>(w_up);

    constexpr size_t kTile = 16;
    alignas(64) float g_tile[kTile];
    alignas(64) float u_tile[kTile];
    for (size_t r = 0; r < ffn_dim; r += kTile) {
        const size_t chunk = (r + kTile <= ffn_dim) ? kTile : (ffn_dim - r);
        kt.gemv_rows(up_t, u_ptr + r * up_rb, x_f32, x_q8k, x_q80,
                     u_tile, chunk, n_embd, x_zero_mask, is_cold_stream);
        if (g_ptr && act != ActKind::RELU2) {
            kt.gemv_rows(gate_t, g_ptr + r * gate_rb, x_f32, x_q8k, x_q80,
                         g_tile, chunk, n_embd, x_zero_mask, is_cold_stream);
            neon_act_fused(act, g_tile, u_tile, hidden_out + r, chunk, kt.swiglu_limit);
        } else {
            neon_act_fused(ActKind::RELU2, u_tile, u_tile, hidden_out + r, chunk, kt.swiglu_limit);
        }
    }
}

void fill_arm_neon_base_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name  = "arm64_neon_base";
    tbl->rmsnorm       = &neon_rmsnorm;
    tbl->rope_inplace  = &neon_rope_inplace;
    tbl->act_fused     = &neon_act_fused;
    tbl->fused_gate_up = &neon_fused_gate_up;
}

} // namespace moksha

#endif // __aarch64__ || _M_ARM64
