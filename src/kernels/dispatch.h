#ifndef MOKSHA_KERNELS_DISPATCH_H
#define MOKSHA_KERNELS_DISPATCH_H

#include "src/core/types.h"
#include "src/gguf/arch_registry.h"

namespace moksha {

// ============================================================================
// Unified Hardware-Dispatched Microkernel Function Table
// Zero branches inside inner loops; bound once at engine startup from CPUID /
// AT_HWCAP2. Supports Track-A exact_zero_mask superblock skipping and cold-
// expert non-temporal cache-bypass streaming (is_cold_stream).
// ============================================================================

using QuantizeQ8KFn = void (*)(const float* MOKSHA_RESTRICT x, block_q8_K* MOKSHA_RESTRICT out_q8,
                               size_t k, uint64_t* out_exact_zero_mask, float* out_l2_norm) noexcept;

using QuantizeQ80Fn = void (*)(const float* MOKSHA_RESTRICT x, block_q8_0* MOKSHA_RESTRICT out_q8,
                               size_t k, uint64_t* out_exact_zero_mask) noexcept;

// Computes y[r] = dot(W_row[r], x) for r in [0 .. n_rows).
// For quantized W, x_quant points to block_q8_K[] (for K-quants) or block_q8_0[] (for _0 / IQ4_NL);
// for F32/F16/BF16 W, x_f32 is used directly.
// exact_zero_mask: bit b == 1 means 256-element superblock b of x is mathematically 0.0f (Track A!).
using GemvRowsFn = void (*)(GgmlType w_type, const void* MOKSHA_RESTRICT w_rows,
                            const float* MOKSHA_RESTRICT x_f32,
                            const block_q8_K* MOKSHA_RESTRICT x_q8k,
                            const block_q8_0* MOKSHA_RESTRICT x_q80,
                            float* MOKSHA_RESTRICT y_out,
                            size_t n_rows, size_t k,
                            uint64_t exact_zero_mask, bool is_cold_stream) noexcept;

using DequantRowFn = void (*)(GgmlType w_type, const void* MOKSHA_RESTRICT src_row,
                              float* MOKSHA_RESTRICT dst_f32, size_t k) noexcept;

using RmsNormFn = void (*)(float* MOKSHA_RESTRICT dst, const float* MOKSHA_RESTRICT x,
                           const float* MOKSHA_RESTRICT weight, size_t d, float eps) noexcept;

using RopeInplaceFn = void (*)(float* MOKSHA_RESTRICT qk, uint32_t n_heads, uint32_t head_dim,
                               uint32_t pos, float freq_base, bool neox_style) noexcept;

using ActFusedFn = void (*)(ActKind kind, const float* MOKSHA_RESTRICT gate,
                            const float* MOKSHA_RESTRICT up, float* MOKSHA_RESTRICT out,
                            size_t n) noexcept;

struct KernelTable {
    const char*   backend_name;
    QuantizeQ8KFn quantize_q8_K;
    QuantizeQ80Fn quantize_q8_0;
    GemvRowsFn    gemv_rows;
    DequantRowFn  dequant_row;
    RmsNormFn     rmsnorm;
    RopeInplaceFn rope_inplace;
    ActFusedFn    act_fused;
};

const KernelTable& get_scalar_kernels() noexcept;
const KernelTable& get_optimal_kernels() noexcept;

// Internal per-ISA builders
#if defined(__x86_64__) || defined(_M_X64)
void fill_avx2_kernels(KernelTable* tbl) noexcept;
void fill_avx_vnni_kernels(KernelTable* tbl) noexcept;
// LUT kernels (IQ4_NL, Q2_K, Q3_K) in gemv_lut_pshufb.cpp
bool avx2_lut_gemv_rows(GgmlType w_type, const void* w_rows, const block_q8_K* x_q8k,
                        const block_q8_0* x_q80, float* y_out, size_t n_rows, size_t k,
                        uint64_t exact_zero_mask) noexcept;
void avx2_rmsnorm(float* dst, const float* x, const float* weight, size_t d, float eps) noexcept;
void avx2_rope_inplace(float* qk, uint32_t n_heads, uint32_t head_dim, uint32_t pos,
                       float freq_base, bool neox_style) noexcept;
void avx2_act_fused(ActKind kind, const float* gate, const float* up, float* out, size_t n) noexcept;
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
void fill_arm_dotprod_kernels(KernelTable* tbl) noexcept;
void fill_arm_i8mm_kernels(KernelTable* tbl) noexcept;
#endif

// Test/packing quantizers from FP32 -> GGUF block formats (used by synthetic_gguf & tools)
void quantize_f32_to_ggml_row(GgmlType dst_type, const float* src, void* dst, size_t k) noexcept;

} // namespace moksha

#endif // MOKSHA_KERNELS_DISPATCH_H
