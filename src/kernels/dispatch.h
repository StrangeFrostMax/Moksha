#ifndef MOKSHA_KERNELS_DISPATCH_H
#define MOKSHA_KERNELS_DISPATCH_H

#include "src/core/types.h"
#include "src/gguf/arch_registry.h"

namespace moksha {

// ============================================================================
// Unified Hardware-Dispatched Microkernel Function Table
// Zero branches inside inner loops; bound once at engine startup from CPUID /
// AT_HWCAP2. Supports Track-A exact_zero_mask superblock skipping, partial RoPE,
// L1D-resident fused Gate+Up+Activation tiles, and cold NTA streaming.
// ============================================================================

using QuantizeQ8KFn = void (*)(const float* MOKSHA_RESTRICT x, block_q8_K* MOKSHA_RESTRICT out_q8,
                               size_t k, uint64_t* out_exact_zero_mask, float* out_l2_norm) noexcept;

using QuantizeQ80Fn = void (*)(const float* MOKSHA_RESTRICT x, block_q8_0* MOKSHA_RESTRICT out_q8,
                               size_t k, uint64_t* out_exact_zero_mask) noexcept;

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

// rope_dim == 0 applies RoPE to all head_dim channels; 0 < rope_dim <= head_dim applies partial RoPE
// to the leading rope_dim channels of each head (Qwen 3.8 Flash, GLM-4.5/5, DeepSeek MLA).
using RopeInplaceFn = void (*)(float* MOKSHA_RESTRICT qk, uint32_t n_heads, uint32_t head_dim,
                               uint32_t rope_dim, uint32_t pos, float freq_base,
                               bool neox_style) noexcept;

using ActFusedFn = void (*)(ActKind kind, const float* MOKSHA_RESTRICT gate,
                            const float* MOKSHA_RESTRICT up, float* MOKSHA_RESTRICT out,
                            size_t n, float swiglu_limit) noexcept;

struct KernelTable;

// Single-pass L1D-resident 16-row tile fusion: Gate GEMV + Up GEMV + SwiGLU/ReLU2/GeGLU
// Eliminates intermediate full-expert gate_buf / up_buf DRAM round-trips!
using FusedGateUpFn = void (*)(const KernelTable& kt, GgmlType gate_t, const void* w_gate,
                               GgmlType up_t, const void* w_up,
                               const float* x_f32, const block_q8_K* x_q8k, const block_q8_0* x_q80,
                               ActKind act, float* hidden_out, size_t ffn_dim, size_t n_embd,
                               uint64_t x_zero_mask, bool is_cold_stream) noexcept;

struct KernelTable {
    const char*   backend_name;
    QuantizeQ8KFn quantize_q8_K;
    QuantizeQ80Fn quantize_q8_0;
    GemvRowsFn    gemv_rows;
    DequantRowFn  dequant_row;
    RmsNormFn     rmsnorm;
    RopeInplaceFn rope_inplace;
    ActFusedFn    act_fused;
    FusedGateUpFn fused_gate_up;
    float         swiglu_limit = 7.0f;
};

const KernelTable& get_scalar_kernels() noexcept;
const KernelTable& get_optimal_kernels() noexcept;

#if defined(__x86_64__) || defined(_M_X64)
void fill_avx2_kernels(KernelTable* tbl) noexcept;
void fill_avx_vnni_kernels(KernelTable* tbl) noexcept;
void avx2_quantize_row_q8_K(const float* x, block_q8_K* out_q8,
                            size_t k, uint64_t* out_exact_zero_mask, float* out_l2_norm) noexcept;
void avx2_quantize_row_q8_0(const float* x, block_q8_0* out_q8,
                            size_t k, uint64_t* out_exact_zero_mask) noexcept;
bool avx2_lut_gemv_rows(GgmlType w_type, const void* w_rows, const block_q8_K* x_q8k,
                        const block_q8_0* x_q80, float* y_out, size_t n_rows, size_t k,
                        uint64_t exact_zero_mask) noexcept;
void avx2_rmsnorm(float* dst, const float* x, const float* weight, size_t d, float eps) noexcept;
void avx2_rope_inplace(float* qk, uint32_t n_heads, uint32_t head_dim, uint32_t rope_dim,
                       uint32_t pos, float freq_base, bool neox_style) noexcept;
void avx2_rope_inplace_scaled(float* qk, uint32_t n_heads, uint32_t head_dim, uint32_t rope_dim,
                              uint32_t pos, float freq_base, float freq_scale, bool neox_style) noexcept;
void avx2_act_fused(ActKind kind, const float* gate, const float* up, float* out, size_t n,
                    float swiglu_limit = 7.0f) noexcept;
void avx2_fused_gate_up(const KernelTable& kt, GgmlType gate_t, const void* w_gate,
                        GgmlType up_t, const void* w_up,
                        const float* x_f32, const block_q8_K* x_q8k, const block_q8_0* x_q80,
                        ActKind act, float* hidden_out, size_t ffn_dim, size_t n_embd,
                        uint64_t x_zero_mask, bool is_cold_stream) noexcept;
void avx2_gemm_batch_rows(const KernelTable& kt, GgmlType w_type, const void* w_rows,
                          const float* x_f32_batch, size_t x_f32_stride,
                          const block_q8_K* x_q8k_batch, const block_q8_0* x_q80_batch,
                          float* y_batch, size_t y_stride, size_t batch_m,
                          size_t n_rows, size_t k, const uint64_t* zero_masks) noexcept;
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
void fill_arm_neon_base_kernels(KernelTable* tbl) noexcept;
void fill_arm_dotprod_kernels(KernelTable* tbl) noexcept;
void fill_arm_i8mm_kernels(KernelTable* tbl) noexcept;
#endif

void rope_inplace_scaled(const KernelTable& kt, float* qk, uint32_t n_heads, uint32_t head_dim,
                         uint32_t rope_dim, uint32_t pos, float freq_base, float freq_scale,
                         bool neox_style) noexcept;

void gemm_batch_rows(const KernelTable& kt, GgmlType w_type, const void* w_rows,
                     const float* x_f32_batch, size_t x_f32_stride,
                     const block_q8_K* x_q8k_batch, const block_q8_0* x_q80_batch,
                     float* y_batch, size_t y_stride, size_t batch_m,
                     size_t n_rows, size_t k, const uint64_t* zero_masks) noexcept;

// PrismML Bonsai normalized Sylvester Walsh-Hadamard online rotations
void prism_fwht_forward(const float* src, float* dst, uint32_t k, uint32_t block_size,
                        const int32_t* signs, uint32_t perm_nk = 0, uint32_t perm_nv = 0) noexcept;
void prism_fwht_inverse_inplace(float* vec, uint32_t k, uint32_t block_size,
                                const int32_t* signs) noexcept;

void quantize_f32_to_ggml_row(GgmlType dst_type, const float* src, void* dst, size_t k) noexcept;

} // namespace moksha

#endif // MOKSHA_KERNELS_DISPATCH_H
