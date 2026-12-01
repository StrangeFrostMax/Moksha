#ifndef MOKSHA_GGUF_ARCH_REGISTRY_H
#define MOKSHA_GGUF_ARCH_REGISTRY_H

#include "src/gguf/gguf_reader.h"

namespace moksha {

enum class ActKind : uint8_t {
    SWIGLU     = 0, // silu(gate) * up
    RELU2      = 1, // max(0, up)^2 (Nemotron-H / FLINT MoE — exact-zero Track A friendly!)
    GELU       = 2, // gelu(gate) * up (Gemma 2 / 3 / 4)
    SWIGLU_OAI = 3  // clamped SwiGLU (GPT-OSS)
};

enum class RouterFunc : uint8_t {
    SOFTMAX = 0,
    SIGMOID = 1
};

enum class ArchFamily : uint8_t {
    UNKNOWN         = 0,
    LLAMA_DENSE     = 1,
    MIXTRAL         = 2,
    QWEN2_MOE       = 3,
    QWEN3_MOE       = 4,
    QWEN3_NEXT      = 5,  // Qwen3-Next / Qwen3.5-MoE hybrid Gated DeltaNet + MoE
    QWEN3_8_FLASH   = 6,  // Qwen 3.8 Flash: 3:1 Gated DeltaNet + causal conv1d + QK-Norm/Partial-RoPE + MoE
    DEEPSEEK_V2_3   = 7,  // DeepSeek-V2 / V3 / R1 (MLA + Aux-Loss-Free Bias MoE)
    DEEPSEEK_V4     = 8,  // DeepSeek-V4 / V4.1 (Enhanced MLA + Group-Limited Bias MoE + Native MTP)
    FLINT_MOE       = 9,  // FLINT MoE (Null-Expert / Confidence-Threshold / Top-P Adaptive-K + ReLU2/SwiGLU)
    LLAMA4_MOE      = 10, // Llama-4 Scout / Maverick (iRoPE NoPE stride + Sigmoid MoE)
    KIMI_K2         = 11, // Moonshot Kimi-K2 (MLA + Ultra-Sparse Bias MoE)
    GLM_MOE         = 12, // GLM-4.5 / GLM-5 MoE (Partial RoPE + QK-Norm + Sigmoid Bias MoE + MTP)
    MINIMAX_MOE     = 13, // MiniMax-M1 / M2 (7:1 Hybrid Linear GDN + Full Attention MoE)
    GPT_OSS         = 14, // GPT-OSS 20B / 120B (SWA + Clamped SwiGLU MoE)
    NEMOTRON_H      = 15, // Nemotron-H Hybrid SSM/GDN + ReLU2 MoE
    GEMMA3_4        = 16, // Gemma 2 / 3 / 4 (Interleaved SWA + Global RoPE + GeGLU)
    INTELLIGENT_MOE = 17  // Step-3.5-Flash, Dots.llm1, Hunyuan-MoE, Ernie-4.5-MoE, MiMo-MoE, OLMoE, Granite-MoE
};

enum class LayerAttnKind : uint8_t {
    FULL_ATTENTION = 0,
    SLIDING_WINDOW = 1,
    GATED_DELTANET = 2, // Qwen 3.8 Flash / Qwen3-Next / MiniMax / Nemotron linear delta-rule state
    MLA_ATTENTION  = 3  // DeepSeek V2/V3/V4/V4.1 & Kimi-K2 Multi-Head Latent Attention
};

struct LayerSpec {
    LayerAttnKind attn_kind      = LayerAttnKind::FULL_ATTENTION;
    bool          is_moe         = false;
    bool          use_rope       = true; // False on GDN layers and Llama-4 iRoPE global NoPE layers
    uint32_t      sliding_window = 0;    // 0 = full causal attention
};

struct ModelHParams {
    static constexpr uint32_t kMaxLayers = 256;

    ArchFamily family              = ArchFamily::UNKNOWN;
    char       arch[48]            = {0};
    uint32_t   n_vocab             = 0;
    uint32_t   n_ctx_train         = 4096;
    uint32_t   n_layers            = 0;
    uint32_t   d_model             = 0;
    uint32_t   n_heads             = 0;
    uint32_t   n_kv_heads          = 0;
    uint32_t   head_dim            = 0; // Q/K head dim (or qk_nope_head_dim + qk_rope_head_dim for MLA)
    uint32_t   v_head_dim          = 0; // V head dim (defaults to head_dim; e.g. 128 vs 192 in DeepSeek V4 MLA!)
    uint32_t   rope_dim            = 0; // Partial RoPE dims <= head_dim (e.g. 64 on Qwen 3.8 Flash / GLM-4.5)
    uint32_t   n_ff                = 0; // Dense / shared-expert FFN intermediate width
    uint32_t   n_ff_exp            = 0; // Per-routed-expert FFN intermediate width

    // Multi-Head Latent Attention (MLA: DeepSeek V2/V3/V4/V4.1, Kimi-K2)
    bool       use_mla             = false;
    uint32_t   q_lora_rank         = 0; // 0 = direct Q projection
    uint32_t   kv_lora_rank        = 0; // e.g. 512 on DeepSeek V3/V4
    uint32_t   qk_nope_head_dim    = 0; // e.g. 128
    uint32_t   qk_rope_head_dim    = 0; // e.g. 64

    // Gated DeltaNet (Qwen 3.8 Flash / Qwen3-Next / Qwen3.5-MoE / MiniMax)
    uint32_t   gdn_layer_stride    = 0; // e.g. 4 => 3 GDN layers + 1 Full Attention layer (0 = none)
    uint32_t   gdn_conv_kernel     = 4; // Causal short conv1d width (default 4)

    // MoE geometry & next-gen intelligent routing
    uint32_t   n_experts           = 0; // Real routed experts per MoE layer (0 for dense)
    uint32_t   n_experts_used      = 0; // Max top_k routed experts per token
    uint32_t   n_shared_experts    = 0; // Always-on shared experts
    uint32_t   n_dense_lead_layers = 0; // Leading dense MLP layers before MoE starts (DeepSeek V3/V4, GLM-5)
    uint32_t   n_expert_groups     = 1; // DeepSeek V3/V4 group/node-limited top-K routing
    uint32_t   topk_group          = 1; // Number of active expert groups per token

    // FLINT MoE & adaptive variable-K routing
    uint32_t   n_null_experts        = 0;    // Zero-compute sink experts (FLINT MoE)
    float      router_prob_threshold = 0.0f; // Minimum expert probability to execute (adaptive K <= top_k)
    float      router_top_p          = 1.0f; // Nucleus top-p expert routing cutoff (< 1.0 => adaptive K)

    // Attention & activation controls
    uint32_t   swa_window          = 0; // 0 = full causal attention; >0 = Sliding Window Attention
    uint32_t   no_rope_stride      = 0; // Llama-4 iRoPE: every Nth layer skips RoPE (NoPE)
    float      rms_eps             = 1e-5f;
    float      rope_freq_base      = 10000.0f;
    float      router_weight_scale = 1.0f;
    float      swiglu_limit        = 7.0f;
    bool       router_norm_topk    = true;
    bool       rope_neox           = false;
    bool       has_qk_norm         = false;
    bool       shared_expert_gated = false; // Qwen 3.8 Flash / Qwen3-Next sigmoid gate on shared expert
    bool       tie_word_embeddings = false;
    bool       has_mtp_head        = false;
    ActKind    act_kind            = ActKind::SWIGLU;
    RouterFunc router_func         = RouterFunc::SOFTMAX;

    LayerSpec  layers[kMaxLayers]{};

    bool is_moe() const noexcept { return n_experts > 1 && n_experts_used > 0; }
    bool layer_is_moe(uint32_t l) const noexcept {
        return (l < n_layers) ? layers[l].is_moe : (is_moe() && (l >= n_dense_lead_layers));
    }
    bool layer_is_gdn(uint32_t l) const noexcept {
        return (l < n_layers) && (layers[l].attn_kind == LayerAttnKind::GATED_DELTANET);
    }
    bool layer_is_mla(uint32_t l) const noexcept {
        return (l < n_layers) && (layers[l].attn_kind == LayerAttnKind::MLA_ATTENTION);
    }
    uint32_t eff_v_head_dim() const noexcept { return v_head_dim ? v_head_dim : head_dim; }
};

bool parse_model_hparams(const GgufReader& gguf, ModelHParams* out_hp) noexcept;

} // namespace moksha

#endif // MOKSHA_GGUF_ARCH_REGISTRY_H
