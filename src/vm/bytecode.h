#ifndef MOKSHA_VM_BYTECODE_H
#define MOKSHA_VM_BYTECODE_H

#include "include/moksha.h"
#include "src/ard/ard_sketch.h"
#include "src/core/arena.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "src/moe/embed_stream.h"

namespace moksha {

enum class OpCode : uint16_t {
    EMBED_LOOKUP = 0,
    LAYER_ATTN_BLOCK,
    LAYER_DENSE_FFN,
    LAYER_MOE_FFN,
    FINAL_LOGITS,
    HALT
};

struct TensorBinding {
    const void* ptr           = nullptr;
    GgmlType    type          = GgmlType::F32;
    uint32_t    rows          = 0;
    uint32_t    cols          = 0;
    bool        hadamard_fwd  = false;
    bool        gdn_v_grouped = false;
};

struct LayerBindings {
    uint32_t            layer_idx               = 0;
    bool                is_moe                  = false;
    bool                is_gdn                  = false;
    bool                is_mla                  = false;
    bool                use_rope                = true;
    bool                wq_has_interleaved_gate = false;
    bool                ssm_in_is_qkv_only      = false;
    // Qwen v1 (`arch = qwen`): ONE attention projection, [q | k | v] stacked on rows,
    // with one bias vector for the same three bands. Bound as three row views of one
    // buffer plus a braided bias, so the forward pass keeps the three-argument GEMV it
    // already has and nothing about it becomes a special case downstream.
    bool                wq_is_fused_qkv         = false;
    // attn_qkvz: the z half is INSIDE ssm_in, so an absent attn_gate is correct rather
    // than a missing tensor -- the engine slices z from ssm_in's output and must not
    // also run a gate GEMV (which would overwrite it with zero).
    bool                ssm_in_has_z_inside     = false;
    bool                gdn_a_is_neg_exp        = false;
    bool                ffn_exps_in_hadamard    = false;
    bool                ffn_exps_down_hadamard  = false;

    const float*        attn_norm_f32    = nullptr;
    const float*        q_norm_f32       = nullptr; // Per-head Q RMSNorm (Qwen3 / Qwen 3.8 Flash / GLM-5 / FLINT)
    const float*        k_norm_f32       = nullptr; // Per-head K RMSNorm

    // Standard Attention / GDN QKV projections (+ optional Qwen2/Phi linear biases)
    TensorBinding       wq;
    TensorBinding       wk;
    TensorBinding       wv;
    TensorBinding       wo;
    const float*        q_bias_f32       = nullptr;
    const float*        k_bias_f32       = nullptr;
    const float*        v_bias_f32       = nullptr;
    const float*        o_bias_f32       = nullptr;

    // DeepSeek V2/V3/V4/V4.1 & Kimi-K2 Multi-Head Latent Attention (MLA)
    TensorBinding       wq_a;                       // [q_lora_rank, d_model]
    const float*        q_a_norm_f32     = nullptr; // [q_lora_rank]
    TensorBinding       wq_b;                       // [n_heads * head_dim, q_lora_rank]
    TensorBinding       wkv_a_mqa;                  // [kv_lora_rank + qk_rope_head_dim, d_model]
    const float*        kv_a_norm_f32    = nullptr; // [kv_lora_rank]
    TensorBinding       wkv_b;                      // [n_kv_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank]

    // Qwen 3.8 Flash / Qwen3-Next Gated DeltaNet (GDN) tensors
    TensorBinding       ssm_in;                     // Optional fused [q+k+v+z, d_model]
    TensorBinding       attn_gate;                  // Output SiLU gate z_t [n_heads * v_head_dim, d_model]
    TensorBinding       ssm_alpha;                  // Input-projected decay [n_kv_heads, d_model]
    TensorBinding       ssm_beta;                   // Input-projected write rate [n_kv_heads, d_model]
    const float*        ssm_conv1d_w_f32 = nullptr; // [conv_channels * gdn_conv_kernel]
    const float*        ssm_conv1d_b_f32 = nullptr; // [conv_channels]
    const float*        ssm_a_f32        = nullptr; // [n_kv_heads] A_log or -exp(A_log)
    const float*        ssm_dt_bias_f32  = nullptr; // [n_kv_heads]
    const float*        ssm_norm_f32     = nullptr; // [v_head_dim]

    // Mamba-2 selective scan (Falcon-H1 parallel hybrid). Bound IN ADDITION to the
    // attention weights above on the same layer, which is what ATTN_AND_MAMBA2 means.
    bool                has_mamba2       = false;
    TensorBinding       ssm_in_m2;                  // [d_inner + 2*n_group*d_state + n_head, d_model]
    const float*        ssm_conv1d_m2    = nullptr; // [d_conv, conv_dim]
    const float*        ssm_conv1d_b_m2  = nullptr; // [conv_dim]
    const float*        ssm_dt_bias_m2   = nullptr; // [n_head]
    const float*        ssm_a_m2         = nullptr; // [n_head]  (scalar decay per head)
    const float*        ssm_d_m2         = nullptr; // [n_head]
    const float*        ssm_norm_m2      = nullptr; // [d_inner/n_group, n_group], optional
    TensorBinding       ssm_out_m2;                 // [d_model, d_inner]

    const float*        ffn_norm_f32     = nullptr;
    TensorBinding       w_gate;                     // Dense FFN or Shared Expert gate
    TensorBinding       w_up;                       // Dense FFN or Shared Expert up
    TensorBinding       w_down;                     // Dense FFN or Shared Expert down
    TensorBinding       w_shexp_gate_inp;           // Optional scalar sigmoid gate [1, d_model] on shared expert
    ArdLayerWeightsMeta ard_meta;

    TensorBinding       w_router;                   // MoE router [n_experts (+ n_null_experts), d_model]
    const float*        router_bias_f32  = nullptr; // Aux-Loss-Free bias (DeepSeek V3/V4 exp_probs_b.bias!)
};

struct MOKSHA_ALIGN64 BytecodeInst {
    OpCode   op        = OpCode::HALT;
    uint16_t flags     = 0;   // bit0 = GDN, bit1 = MLA, bit2 = final loop pass, bit3 = middle loop pass
    uint32_t layer_idx = 0;   // Physical layer whose weights this instruction executes
    uint16_t loop_idx  = 0;   // Logical pass index [0..loop_count-1] (positional modifier selection)
    uint16_t reserved  = 0;
};

// BytecodeInst::flags bits
static constexpr uint16_t kInstFlagGdn        = 1u;
static constexpr uint16_t kInstFlagMla        = 2u;
static constexpr uint16_t kInstFlagFinalLoop  = 4u; // loop_idx == loop_count - 1 (and loop_count > 1)
static constexpr uint16_t kInstFlagMidLoop    = 8u; // loop_idx <  loop_count - 1 (and loop_count > 1)
// This instruction is the last pass over the window's final layer, i.e. the recurrence
// is about to hand off to the trailing layers (or to FINAL_LOGITS). In a mid-band window
// the loop boundary is NOT the end of the model, so a boundary action keyed on "last
// layer of the model" would fire in the wrong place.
static constexpr uint16_t kInstFlagLoopBoundary = 16u;

struct NextNBindings {
    bool           enabled              = false;
    uint32_t       layer_idx            = 0;
    const float*   enorm_f32            = nullptr;
    const float*   hnorm_f32            = nullptr;
    TensorBinding  eh_proj;
    TensorBinding  embed_tokens;
    bool           embed_hadamard_inv   = false;
    const float*   shared_head_norm_f32 = nullptr;
    TensorBinding  shared_head_head;
    LayerBindings  block;
};

struct ModelBindings {
    TensorBinding  tok_embd;
    bool           tok_embd_hadamard_inv = false;
    // R1: when set, tok_embd.ptr is null on purpose and rows come from emb_stream.
    // Any code that reads tok_embd.ptr directly must check this first.
    bool           emb_streamed = false;
    size_t         emb_stream_bytes = 0;   // resident copy avoided
    EmbedRowStream emb_stream;
    const float*   output_norm_f32       = nullptr;
    TensorBinding  output_lm_head;
    TensorBinding  mtp_proj;
    const float*   mtp_norm_f32          = nullptr;
    NextNBindings  nextn;
    LayerBindings* layers                = nullptr;
    BytecodeInst*  program               = nullptr;
    uint32_t       n_insts               = 0;

    // Looped-Transformer execution metadata (depth recurrence over shared weights)
    uint32_t       loop_count       = 1;
    uint32_t       loop_span        = 0;     // Physical layers re-executed per pass
    uint32_t       loop_first       = 0;     // inclusive window bounds (block/layer mode)
    uint32_t       loop_last        = 0;     // inclusive
    uint32_t       loop_layer_mode  = 0;     // 0 = block, 1 = per-layer
    // Explicit execution order: `n_layers` prefix + `loop_count` passes over the window
    // + suffix. Both the decode walk and the batched prefills consume this list, so the
    // looped geometry is defined in exactly one place.
    uint16_t*      layer_order      = nullptr;
    uint16_t*      layer_pass       = nullptr;
    uint16_t*      layer_flags      = nullptr;   // kInstFlag* for each entry of layer_order
    uint32_t       n_layer_order    = 0;
    bool           loop_renorm      = false; // output_norm between passes
    const float*   loop_mid_w_f32   = nullptr; // [d_model] mid-loop scale or NULL
    const float*   loop_final_w_f32 = nullptr; // [d_model] final-loop scale or NULL
};

// Looped-Transformer compile options (all-zero/1 == standard non-looped execution)
struct LoopConfig {
    uint32_t    loop_count      = 1;       // Number of passes over the spanned stack
    uint32_t    loop_mid_layers = 0;       // 0 = whole stack; >0 = loop only the first N layers
    uint32_t    loop_start      = 0;       // inclusive first layer of the recurrence window
    uint32_t    loop_end        = 0;       // inclusive last layer; 0 = through the last layer
    uint32_t    loop_layer_mode = 0;       // 0 = block (whole window per pass), 1 = per layer
    bool        loop_renorm     = false;   // Re-apply output_norm between passes
    const char* loop_last_weight_name = nullptr; // Optional GGUF 1-D F32 [d_model] scale
    const char* loop_mid_weight_name  = nullptr; // Optional GGUF 1-D F32 [d_model] scale
};

// `warn_buf` collects declarations that were TOLERATED rather than required: a
// GDN layer without its decay projections, a shared expert gate the checkpoint
// omits. These open successfully and run to completion, which is exactly why they
// were invisible before -- the only way to see one was to read the binder. Pass
// nullptr to discard them; MokshaEngine passes a buffer and surfaces it through
// moksha_open_warnings().
bool compile_model_bytecode(const GgufReader& gguf, const ModelHParams& hp,
                            const KernelTable& kernels, moksha_ard_mode_t ard_mode,
                            StaticArena& arena, ModelBindings* out_bindings,
                            char* err_buf, size_t err_cap,
                            const bool* stream_dense_ffn = nullptr,
                            const LoopConfig* loop_cfg = nullptr,
                            char* warn_buf = nullptr, size_t warn_cap = 0) noexcept;

} // namespace moksha

#endif // MOKSHA_VM_BYTECODE_H
