#if defined(__aarch64__) || defined(_M_ARM64)

#include "src/kernels/dispatch.h"
#include <arm_neon.h>
#include <cmath>
#include <cstring>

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

// Zero-centered variant: gain is (1 + w).
void neon_rmsnorm_zc(float* dst, const float* x, const float* weight, size_t d, float eps) noexcept {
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
    const float32x4_t vs   = vdupq_n_f32(scale);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    size_t j = 0;
    if (weight) {
        for (; j + 4 <= d; j += 4) {
            const float32x4_t wv = vaddq_f32(vone, vld1q_f32(weight + j));
            vst1q_f32(dst + j, vmulq_f32(vmulq_f32(vld1q_f32(x + j), vs), wv));
        }
        for (; j < d; ++j) dst[j] = x[j] * scale * (1.0f + weight[j]);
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
        } else if (act == ActKind::GELU) {
            neon_act_fused(ActKind::GELU, u_tile, nullptr, hidden_out + r, chunk, kt.swiglu_limit);
        } else {
            neon_act_fused(ActKind::RELU2, u_tile, u_tile, hidden_out + r, chunk, kt.swiglu_limit);
        }
    }
}

void neon_quantize_row_q8_K(const float* x, block_q8_K* out_q8,
                            size_t k, uint64_t* out_exact_zero_mask, float* out_l2_norm) noexcept {
    const size_t nb    = k / QK_K;
    uint64_t zero_mask = 0;
    float32x4_t l2_acc = vdupq_n_f32(0.0f);

    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * QK_K;
        float32x4_t max_abs = vdupq_n_f32(0.0f);
        float32x4_t min_v   = vdupq_n_f32(0.0f);
        float32x4_t max_v   = vdupq_n_f32(0.0f);

        for (size_t i = 0; i < QK_K; i += 4) {
            const float32x4_t v = vld1q_f32(xb + i);
            if (out_l2_norm) l2_acc = vfmaq_f32(l2_acc, v, v);
            max_abs = vmaxq_f32(max_abs, vabsq_f32(v));
            min_v   = vminq_f32(min_v, v);
            max_v   = vmaxq_f32(max_v, v);
        }

        const float amax = vmaxvq_f32(max_abs);
        if (amax == 0.0f) {
            out_q8[b].d = 0.0f;
            std::memset(out_q8[b].qs, 0, sizeof(out_q8[b].qs));
            std::memset(out_q8[b].bsums, 0, sizeof(out_q8[b].bsums));
            if (b < 64) zero_mask |= (uint64_t(1) << b);
            continue;
        }

        const float fmin  = vminvq_f32(min_v);
        const float fmax  = vmaxvq_f32(max_v);
        const float max_s = (-fmin > fmax) ? fmin : fmax;
        const float iscale = -127.0f / max_s;
        out_q8[b].d        = 1.0f / iscale;
        const float32x4_t vis = vdupq_n_f32(iscale);

        for (int g = 0; g < 16; ++g) {
            const float* xg      = xb + g * 16;
            const int32x4_t i0   = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 0),  vis));
            const int32x4_t i1   = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 4),  vis));
            const int32x4_t i2   = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 8),  vis));
            const int32x4_t i3   = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 12), vis));
            const int16x8_t s01  = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            const int16x8_t s23  = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            const int8x16_t q8   = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
            vst1q_s8(out_q8[b].qs + g * 16, q8);
            out_q8[b].bsums[g]   = vaddlvq_s8(q8);
        }
    }

    if (out_exact_zero_mask) *out_exact_zero_mask = zero_mask;
    if (out_l2_norm) *out_l2_norm = std::sqrt(vaddvq_f32(l2_acc));
}

void neon_quantize_row_q8_0(const float* x, block_q8_0* out_q8,
                            size_t k, uint64_t* out_exact_zero_mask) noexcept {
    const size_t nb     = k / QK8_0;
    uint64_t sb_nonzero = 0;

    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * QK8_0;
        float32x4_t max_abs = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            max_abs = vmaxq_f32(max_abs, vabsq_f32(vld1q_f32(xb + i)));
        }
        const float amax = vmaxvq_f32(max_abs);
        if (amax == 0.0f) {
            out_q8[b].d = 0;
            std::memset(out_q8[b].qs, 0, sizeof(out_q8[b].qs));
            continue;
        }
        if ((b >> 3) < 64) sb_nonzero |= (uint64_t(1) << (b >> 3));
        const float d   = amax / 127.0f;
        const float id  = 1.0f / d;
        out_q8[b].d     = fp32_to_fp16(d);
        const float32x4_t vid = vdupq_n_f32(id);
        for (int h = 0; h < 2; ++h) {
            const float* xh     = xb + h * 16;
            const int32x4_t i0  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xh + 0),  vid));
            const int32x4_t i1  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xh + 4),  vid));
            const int32x4_t i2  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xh + 8),  vid));
            const int32x4_t i3  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xh + 12), vid));
            const int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            const int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(out_q8[b].qs + h * 16, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
    }

    if (out_exact_zero_mask) {
        const size_t n_sb    = k / 256;
        const uint64_t valid = (n_sb >= 64) ? ~uint64_t(0) : ((uint64_t(1) << n_sb) - 1u);
        *out_exact_zero_mask = (~sb_nonzero) & valid;
    }
}

void neon_base_gemv_rows(GgmlType w_type, const void* w_rows, const float* x_f32,
                         const block_q8_K* x_q8k, const block_q8_0* x_q80,
                         float* y_out, size_t n_rows, size_t k,
                         uint64_t exact_zero_mask, bool is_cold_stream) noexcept {
    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto*  w_base    = static_cast<const uint8_t*>(w_rows);

    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* wr = w_base + r * row_bytes;

        if (w_type == GgmlType::F32 && x_f32) {
            const auto* wf = reinterpret_cast<const float*>(wr);
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            size_t i = 0;
            for (; i + 8 <= k; i += 8) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) {
                    i = ((i >> 8) + 1) * 256 - 8;
                    continue;
                }
                acc0 = vfmaq_f32(acc0, vld1q_f32(wf + i),     vld1q_f32(x_f32 + i));
                acc1 = vfmaq_f32(acc1, vld1q_f32(wf + i + 4), vld1q_f32(x_f32 + i + 4));
            }
            float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            for (; i < k; ++i) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) continue;
                sum += wf[i] * x_f32[i];
            }
            y_out[r] = sum;
            continue;
        }

#if !defined(_MSC_VER)
        if (w_type == GgmlType::F16 && x_f32) {
            const auto* wh = reinterpret_cast<const uint16_t*>(wr);
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            size_t i = 0;
            for (; i + 8 <= k; i += 8) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) {
                    i = ((i >> 8) + 1) * 256 - 8;
                    continue;
                }
                const uint16x8_t h8 = vld1q_u16(wh + i);
                acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h8))),  vld1q_f32(x_f32 + i));
                acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h8))), vld1q_f32(x_f32 + i + 4));
            }
            float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            for (; i < k; ++i) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) continue;
                sum += fp16_to_fp32(wh[i]) * x_f32[i];
            }
            y_out[r] = sum;
            continue;
        }
#endif

        if (w_type == GgmlType::BF16 && x_f32) {
            const auto* wb = reinterpret_cast<const uint16_t*>(wr);
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            size_t i = 0;
            for (; i + 8 <= k; i += 8) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) {
                    i = ((i >> 8) + 1) * 256 - 8;
                    continue;
                }
                const uint16x8_t b8 = vld1q_u16(wb + i);
                acc0 = vfmaq_f32(acc0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b8), 16)),  vld1q_f32(x_f32 + i));
                acc1 = vfmaq_f32(acc1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b8), 16)), vld1q_f32(x_f32 + i + 4));
            }
            float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            for (; i < k; ++i) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) continue;
                sum += bf16_to_fp32(wb[i]) * x_f32[i];
            }
            y_out[r] = sum;
            continue;
        }

        get_scalar_kernels().gemv_rows(w_type, wr, x_f32, x_q8k, x_q80, &y_out[r], 1, k,
                                       exact_zero_mask, is_cold_stream);
    }
}

void fill_arm_neon_base_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name   = "arm64_neon_base";
    tbl->quantize_q8_K  = &neon_quantize_row_q8_K;
    tbl->quantize_q8_0  = &neon_quantize_row_q8_0;
    tbl->gemv_rows      = &neon_base_gemv_rows;
    tbl->rmsnorm        = &neon_rmsnorm;
    tbl->rmsnorm_zc     = &neon_rmsnorm_zc;
    tbl->rope_inplace   = &neon_rope_inplace;
    tbl->act_fused      = &neon_act_fused;
    tbl->fused_gate_up  = &neon_fused_gate_up;
}

} // namespace moksha

#endif // __aarch64__ || _M_ARM64
