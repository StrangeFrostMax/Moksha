#if defined(__x86_64__) || defined(_M_X64)

#include "src/kernels/dispatch.h"
#include <cmath>
#include <immintrin.h>

namespace moksha {

#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_TARGET_AVX2 __attribute__((target("avx2,fma,f16c,bmi2")))
#else
#define MOKSHA_TARGET_AVX2
#endif

namespace {

// Fast high-accuracy AVX2 + FMA3 expf(x) (~1 ULP across [-87, +87])
MOKSHA_TARGET_AVX2 inline __m256 fast_exp256_ps(__m256 x) noexcept {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.336544f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.722839f));

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2   = _mm256_set1_ps(0.6931471805599453f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fx, ln2, x);

    // 5th-degree minimax Taylor polynomial on [-ln2/2, +ln2/2]
    __m256 p = _mm256_set1_ps(1.3888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0         = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0         = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

} // namespace

MOKSHA_TARGET_AVX2 void avx2_act_fused(ActKind kind, const float* gate, const float* up,
                                       float* out, size_t n, float swiglu_limit) noexcept {
    if (kind == ActKind::RELU2) {
        const float* src = up ? up : gate;
        const __m256 zero = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_max_ps(_mm256_loadu_ps(src + i), zero);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(v, v));
        }
        for (; i < n; ++i) {
            const float r = (src[i] > 0.0f) ? src[i] : 0.0f;
            out[i] = r * r;
        }
        return;
    }

    if (kind == ActKind::SWIGLU) {
        const __m256 one  = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 g   = _mm256_loadu_ps(gate + i);
            const __m256 u   = _mm256_loadu_ps(up + i);
            const __m256 neg = _mm256_sub_ps(zero, g);
            const __m256 den = _mm256_add_ps(one, fast_exp256_ps(neg));
            const __m256 sil = _mm256_div_ps(g, den);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(sil, u));
        }
        for (; i < n; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
        return;
    }

    if (kind == ActKind::SWIGLU_OAI) {
        const float  lim   = (swiglu_limit > 0.0f) ? swiglu_limit : 7.0f;
        const __m256 v_hi  = _mm256_set1_ps(lim);
        const __m256 v_lo  = _mm256_set1_ps(-lim);
        const __m256 one   = _mm256_set1_ps(1.0f);
        const __m256 n1702 = _mm256_set1_ps(-1.702f);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 g   = _mm256_min_ps(_mm256_loadu_ps(gate + i), v_hi);
            const __m256 u   = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(up + i), v_lo), v_hi);
            const __m256 den = _mm256_add_ps(one, fast_exp256_ps(_mm256_mul_ps(g, n1702)));
            const __m256 sil = _mm256_div_ps(g, den);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(sil, _mm256_add_ps(u, one)));
        }
        for (; i < n; ++i) {
            const float g = (gate[i] > lim) ? lim : gate[i];
            const float u = (up[i] > lim) ? lim : ((up[i] < -lim) ? -lim : up[i]);
            out[i] = (g / (1.0f + std::exp(-1.702f * g))) * (u + 1.0f);
        }
        return;
    }

    get_scalar_kernels().act_fused(kind, gate, up, out, n, swiglu_limit);
}

MOKSHA_TARGET_AVX2 void avx2_fused_gate_up(const KernelTable& kt, GgmlType gate_t, const void* w_gate,
                                           GgmlType up_t, const void* w_up,
                                           const float* x_f32, const block_q8_K* x_q8k, const block_q8_0* x_q80,
                                           ActKind act, float* hidden_out, size_t ffn_dim, size_t n_embd,
                                           uint64_t x_zero_mask, bool is_cold_stream) noexcept {
    const size_t gate_rb = w_gate ? ggml_row_bytes(gate_t, n_embd) : 0;
    const size_t up_rb   = ggml_row_bytes(up_t, n_embd);
    const auto* g_ptr    = static_cast<const uint8_t*>(w_gate);
    const auto* u_ptr    = static_cast<const uint8_t*>(w_up);

    // 16-row L1D-resident micro-tile: computes Gate + Up + SwiGLU in L1 registers/cache
    // with ZERO intermediate DRAM allocation for gate_buf or up_buf!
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
            avx2_act_fused(act, g_tile, u_tile, hidden_out + r, chunk, kt.swiglu_limit);
        } else if (act == ActKind::GELU) {
            avx2_act_fused(ActKind::GELU, u_tile, nullptr, hidden_out + r, chunk, kt.swiglu_limit);
        } else {
            avx2_act_fused(ActKind::RELU2, u_tile, u_tile, hidden_out + r, chunk, kt.swiglu_limit);
        }
    }
}

} // namespace moksha

#endif // __x86_64__ || _M_X64
