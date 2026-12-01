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
                                       float* out, size_t n) noexcept {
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

    // GELU fallback
    get_scalar_kernels().act_fused(kind, gate, up, out, n);
}

} // namespace moksha

#endif // __x86_64__ || _M_X64
