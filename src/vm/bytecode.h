#ifndef MOKSHA_VM_BYTECODE_H
#define MOKSHA_VM_BYTECODE_H

#include "src/ard/ard_sketch.h"
#include "src/core/arena.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"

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
    const void* ptr  = nullptr;
    GgmlType    type = GgmlType::F32;
    uint32_t    rows = 0;
    uint32_t    cols = 0;
};

struct LayerBindings {
    uint32_t            layer_idx      = 0;
    bool                is_moe         = false;
    bool                is_gdn         = false;

    const float*        attn_norm_f32  = nullptr; // Dequantized / direct FP32 RMSNorm weights
    TensorBinding       wq;
    TensorBinding       wk;
    TensorBinding       wv;
    TensorBinding       wo;

    const float*        ffn_norm_f32   = nullptr; // Dequantized / direct FP32 RMSNorm weights
    TensorBinding       w_gate;                   // Dense FFN or Shared Expert gate
    TensorBinding       w_up;                     // Dense FFN or Shared Expert up
    TensorBinding       w_down;                   // Dense FFN or Shared Expert down
    ArdLayerWeightsMeta ard_meta;

    TensorBinding       w_router;                 // MoE router [n_experts, d_model]
};

struct MOKSHA_ALIGN64 BytecodeInst {
    OpCode   op        = OpCode::HALT;
    uint16_t flags     = 0;
    uint32_t layer_idx = 0;
};

struct ModelBindings {
    TensorBinding  tok_embd;
    const float*   output_norm_f32 = nullptr;
    TensorBinding  output_lm_head;
    TensorBinding  mtp_proj;
    const float*   mtp_norm_f32    = nullptr;
    LayerBindings* layers          = nullptr;
    BytecodeInst*  program         = nullptr;
    uint32_t       n_insts         = 0;
};

bool compile_model_bytecode(const GgufReader& gguf, const ModelHParams& hp,
                            const KernelTable& kernels, bool build_ard_track_c,
                            StaticArena& arena, ModelBindings* out_bindings,
                            char* err_buf, size_t err_cap) noexcept;

} // namespace moksha

#endif // MOKSHA_VM_BYTECODE_H
